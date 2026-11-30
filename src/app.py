"""Hardened synchronous FastAPI inference service for EdgeVision-Bench."""

from __future__ import annotations

import contextvars
import hmac
import json
import logging
import os
import re
import struct
import threading
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, ClassVar, Protocol, runtime_checkable

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from src.vision_core import (
    postprocess_batch_per_class_nms,
    postprocess_per_class_nms,
    preprocess,
    preprocess_batch,
)

MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024
MAX_IMAGE_PIXELS: int = 33_554_432
MAX_BATCH_IMAGE_PIXELS: int = 67_108_864
MAX_BATCH_SIZE: int = 8
MAX_SINGLE_CONTENT_LENGTH: int = MAX_UPLOAD_BYTES + 1024 * 1024
MAX_BATCH_CONTENT_LENGTH: int = MAX_BATCH_SIZE * MAX_UPLOAD_BYTES + 2 * 1024 * 1024
RATE_LIMIT_REQUESTS: int = 60
RATE_LIMIT_WINDOW_SECONDS: float = 60.0
DEFAULT_RATE_LIMIT_MAX_KEYS: int = 10_000
DEFAULT_INTRA_THREADS: int = 4
DEFAULT_MAX_CONCURRENT_INFERENCES: int = 2
MIN_CONF_THRES: float = 0.05

API_KEY_ENV_VAR: str = "EDGEVISION_API_KEY"
ALLOW_UNAUTHENTICATED_ENV_VAR: str = "EDGEVISION_ALLOW_UNAUTHENTICATED"
MODEL_PATH_ENV_VAR: str = "EDGEVISION_MODEL_PATH"
INTRA_THREADS_ENV_VAR: str = "EDGEVISION_INTRA_THREADS"
DISABLE_DOCS_ENV_VAR: str = "EDGEVISION_DISABLE_DOCS"
MAX_CONCURRENT_INFERENCES_ENV_VAR: str = "EDGEVISION_MAX_CONCURRENT_INFERENCES"

ALLOWED_METRIC_PATHS: frozenset[str] = frozenset({
    "/health",
    "/livez",
    "/readyz",
    "/demo",
    "/detect",
    "/detect/batch",
    "/metrics",
    "/docs",
    "/redoc",
    "/openapi.json",
})

DEFAULT_MODEL_CANDIDATES: tuple[Path, ...] = (
    Path("models/yolov8n_int8_static.onnx"),
    Path("models/yolov8n_fp32.onnx"),
)
_DEMO_HTML_PATH: Path = Path(__file__).resolve().parent / "static" / "demo.html"

_REQUEST_ID_CTX: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "edgevision_request_id", default=None
)
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_BASE_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"cache-control", b"no-store"),
)
_API_CSP_HEADER: tuple[bytes, bytes] = (b"content-security-policy", b"default-src 'none'")
_DEMO_CSP_HEADER: tuple[bytes, bytes] = (
    b"content-security-policy",
    b"default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' blob: data:",
)
_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    *_BASE_SECURITY_HEADERS,
    _API_CSP_HEADER,
)


class _JsonLogFormatter(logging.Formatter):
    """Emit structured single-line JSON log records with correlation request_id."""

    _RESERVED: frozenset[str] = frozenset({
        "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
        "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
        "created", "msecs", "relativeCreated", "thread", "threadName",
        "processName", "process", "message", "taskName",
    })

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        req_id = _REQUEST_ID_CTX.get()
        if req_id is not None:
            payload["request_id"] = req_id
        for key, value in record.__dict__.items():
            if key not in self._RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def _configure_logger() -> logging.Logger:
    log = logging.getLogger("edgevision.api")
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonLogFormatter())
        log.addHandler(handler)
    log.setLevel(os.environ.get("EDGEVISION_LOG_LEVEL", "INFO").upper())
    log.propagate = False
    return log


logger = _configure_logger()


class DetectionOut(BaseModel):
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    confidence: float
    class_id: int
    class_name: str


class DetectResponse(BaseModel):
    model: str
    image_shape: list[int]
    count: int
    detections: list[DetectionOut]
    preprocess_ms: float
    queue_wait_ms: float = 0.0
    inference_ms: float
    postprocess_ms: float
    total_ms: float


class BatchItemResult(DetectResponse):
    filename: str


class BatchDetectResponse(BaseModel):
    model: str
    batch_size: int
    batched_execution: bool
    results: list[BatchItemResult]
    preprocess_ms: float
    queue_wait_ms: float = 0.0
    inference_ms: float
    postprocess_ms: float
    total_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model: str | None
    providers: list[str]
    dynamic_batch: bool = False


class LivezResponse(BaseModel):
    status: str


@runtime_checkable
class RateLimiter(Protocol):
    """Protocol for pluggable per-IP rate limiters (in-memory or Redis-backed)."""

    def allow(self, client_ip: str) -> tuple[bool, float]: ...


class InMemoryRateLimiter:
    """Thread-safe LRU-bounded sliding-window per-IP rate limiter.

    shortcut: in-memory deque state is per-process; swap with a Redis RateLimiter for multi-worker deployments.
    """

    def __init__(
        self,
        max_requests: int = RATE_LIMIT_REQUESTS,
        window_seconds: float = RATE_LIMIT_WINDOW_SECONDS,
        max_keys: int = DEFAULT_RATE_LIMIT_MAX_KEYS,
    ) -> None:
        if max_requests < 1 or window_seconds <= 0.0 or max_keys < 1:
            raise ValueError("max_requests >= 1, window_seconds > 0, and max_keys >= 1 are required")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_keys = max_keys
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    def allow(self, client_ip: str) -> tuple[bool, float]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            if client_ip in self._buckets:
                self._buckets.move_to_end(client_ip)
                bucket = self._buckets[client_ip]
            else:
                while len(self._buckets) >= self.max_keys:
                    self._buckets.popitem(last=False)
                bucket = deque()
                self._buckets[client_ip] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(0.0, bucket[0] + self.window_seconds - now)
                return False, retry_after
            bucket.append(now)
            return True, 0.0


class PrometheusMetrics:
    """Zero-dependency thread-safe Prometheus text exposition collector."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, int], int] = defaultdict(int)
        self._rejected: dict[str, int] = defaultdict(int)
        self._inference_ms: dict[str, float] = defaultdict(float)
        self._queue_wait_ms: dict[str, float] = defaultdict(float)

    def record_request(self, path: str, status_code: int) -> None:
        normalized = path if path in ALLOWED_METRIC_PATHS else "__unmatched__"
        with self._lock:
            self._requests[(normalized, status_code)] += 1

    def record_rejected(self, reason: str) -> None:
        with self._lock:
            self._rejected[reason] += 1

    def record_inference_ms(self, model: str, duration_ms: float) -> None:
        with self._lock:
            self._inference_ms[model] += max(0.0, float(duration_ms))

    def record_queue_wait_ms(self, model: str, duration_ms: float) -> None:
        with self._lock:
            self._queue_wait_ms[model] += max(0.0, float(duration_ms))

    @staticmethod
    def _esc(val: str) -> str:
        return val.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "")

    def render_prometheus(self) -> str:
        with self._lock:
            reqs = sorted(self._requests.items())
            rejs = sorted(self._rejected.items())
            infs = sorted(self._inference_ms.items())
            waits = sorted(self._queue_wait_ms.items())

        lines: list[str] = [
            "# HELP edgevision_requests_total Total HTTP requests handled by path and status.",
            "# TYPE edgevision_requests_total counter",
        ]
        for (path, code), count in reqs:
            lines.append(f'edgevision_requests_total{{path="{self._esc(path)}",status="{code}"}} {count}')

        lines.extend([
            "# HELP edgevision_rejected_total Total requests rejected by security or validation checks.",
            "# TYPE edgevision_rejected_total counter",
        ])
        for reason, count in rejs:
            lines.append(f'edgevision_rejected_total{{reason="{self._esc(reason)}"}} {count}')

        lines.extend([
            "# HELP edgevision_inference_ms_total Cumulative ONNX Runtime session.run() time in milliseconds.",
            "# TYPE edgevision_inference_ms_total counter",
        ])
        for model, total_ms in infs:
            lines.append(f'edgevision_inference_ms_total{{model="{self._esc(model)}"}} {total_ms:.3f}')

        lines.extend([
            "# HELP edgevision_queue_wait_ms_total Cumulative semaphore queue wait time in milliseconds.",
            "# TYPE edgevision_queue_wait_ms_total counter",
        ])
        for model, wait_ms in waits:
            lines.append(f'edgevision_queue_wait_ms_total{{model="{self._esc(model)}"}} {wait_ms:.3f}')

        return "\n".join(lines) + "\n"


def build_ort_session_options(intra_threads: int | None = None) -> ort.SessionOptions:
    """Create tuned CPU SessionOptions with thread pinning, sequential execution, and arena reuse."""
    if intra_threads is None:
        raw = os.environ.get(INTRA_THREADS_ENV_VAR, str(DEFAULT_INTRA_THREADS)).strip()
        try:
            threads = max(1, int(raw))
        except ValueError:
            threads = DEFAULT_INTRA_THREADS
    else:
        if intra_threads < 1:
            raise ValueError(f"intra_threads must be >= 1, got {intra_threads}")
        threads = intra_threads

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = threads
    sess_opts.inter_op_num_threads = 1
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_opts.enable_mem_pattern = True
    sess_opts.enable_cpu_mem_arena = True
    return sess_opts


def _resolve_max_concurrent_inferences(override: int | None = None) -> int:
    if override is not None:
        if override < 1:
            raise ValueError(f"max_concurrent_inferences must be >= 1, got {override}")
        return override
    raw = os.environ.get(
        MAX_CONCURRENT_INFERENCES_ENV_VAR, str(DEFAULT_MAX_CONCURRENT_INFERENCES)
    ).strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_MAX_CONCURRENT_INFERENCES


_ORT_SHAPE_ERRORS: tuple[type[BaseException], ...] = (
    ort.capi.onnxruntime_pybind11_state.InvalidArgument,
    ValueError,
)


class ONNXVisionEngine:
    """CPU ONNX Runtime wrapper supporting true dynamic batching and static-batch=1 fallback."""

    def __init__(
        self,
        model_path: str | Path,
        intra_threads: int | None = None,
        max_concurrent_inferences: int | None = None,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {path}")

        sess_opts = build_ort_session_options(intra_threads=intra_threads)
        self.model_path = path
        self.model_name = path.name
        self.max_concurrent_inferences = _resolve_max_concurrent_inferences(
            max_concurrent_inferences
        )
        self._infer_semaphore = threading.Semaphore(self.max_concurrent_inferences)
        self.session = ort.InferenceSession(
            str(path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        input_meta = self.session.get_inputs()[0]
        shape = input_meta.shape
        if len(shape) == 4 and isinstance(shape[0], int) and shape[0] > 1:
            raise ValueError(
                f"Static batch dimension {shape[0]} > 1 is not supported; "
                "export with batch=1 or a dynamic batch axis."
            )
        self.input_name = input_meta.name
        self.imgsz = self._infer_input_hw(shape)
        self.supports_dynamic_batch = self._supports_dynamic_batch(shape)
        self.providers = list(self.session.get_providers())
        self.is_warmed: bool = False
        logger.info(
            "Loaded ONNX Runtime session",
            extra={
                "event": "model_loaded",
                "model": self.model_name,
                "imgsz": list(self.imgsz),
                "dynamic_batch": self.supports_dynamic_batch,
                "intra_threads": sess_opts.intra_op_num_threads,
                "max_concurrent_inferences": self.max_concurrent_inferences,
                "providers": self.providers,
            },
        )

    def warmup(self, runs: int = 3) -> None:
        """Run dummy inference passes to warm ORT CPU arenas and JIT kernels at startup."""
        if runs < 1:
            return
        dummy = np.zeros((1, 3, self.imgsz[0], self.imgsz[1]), dtype=np.float32)
        t0 = time.perf_counter()
        with self._infer_semaphore:
            for _ in range(runs):
                _ = self.session.run(None, {self.input_name: dummy})
        self.is_warmed = True
        warmup_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        logger.info(
            "Warmed up ONNX Runtime session",
            extra={
                "event": "model_warmed_up",
                "model": self.model_name,
                "runs": runs,
                "warmup_ms": warmup_ms,
            },
        )

    @staticmethod
    def _infer_input_hw(shape: list[Any]) -> tuple[int, int]:
        if (
            len(shape) == 4
            and isinstance(shape[2], int)
            and isinstance(shape[3], int)
            and shape[2] > 0
            and shape[3] > 0
        ):
            return (shape[2], shape[3])
        return (640, 640)

    @staticmethod
    def _supports_dynamic_batch(shape: list[Any]) -> bool:
        if len(shape) != 4:
            return False
        batch_dim = shape[0]
        return isinstance(batch_dim, str) or batch_dim is None

    def predict_bgr(
        self,
        image_bgr: np.ndarray,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
    ) -> dict[str, Any]:
        t_total = time.perf_counter()

        t_pre = time.perf_counter()
        tensor, meta = preprocess(image_bgr, imgsz=self.imgsz)
        preprocess_ms = (time.perf_counter() - t_pre) * 1000.0

        t_wait = time.perf_counter()
        with self._infer_semaphore:
            queue_wait_ms = (time.perf_counter() - t_wait) * 1000.0
            t_inf = time.perf_counter()
            raw_outputs = self.session.run(None, {self.input_name: tensor})
            inference_ms = (time.perf_counter() - t_inf) * 1000.0

        t_post = time.perf_counter()
        detections = postprocess_per_class_nms(
            raw_outputs,
            meta=meta,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
        )
        postprocess_ms = (time.perf_counter() - t_post) * 1000.0

        total_ms = (time.perf_counter() - t_total) * 1000.0
        return {
            "model": self.model_name,
            "image_shape": [int(image_bgr.shape[0]), int(image_bgr.shape[1])],
            "count": len(detections),
            "detections": [det.to_dict() for det in detections],
            "preprocess_ms": round(preprocess_ms, 3),
            "queue_wait_ms": round(queue_wait_ms, 3),
            "inference_ms": round(inference_ms, 3),
            "postprocess_ms": round(postprocess_ms, 3),
            "total_ms": round(total_ms, 3),
        }

    def predict_batch_bgr(
        self,
        images_bgr: Sequence[np.ndarray],
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
    ) -> dict[str, Any]:
        """Run single-call batched (B, 3, H, W) inference, falling back cleanly for static-batch models."""
        if not images_bgr:
            raise ValueError("images_bgr must contain at least one image")
        t_total = time.perf_counter()

        t_pre = time.perf_counter()
        batch_tensor, metas = preprocess_batch(images_bgr, imgsz=self.imgsz)
        preprocess_ms = (time.perf_counter() - t_pre) * 1000.0

        batch_size = len(images_bgr)
        batched_execution = self.supports_dynamic_batch or batch_size == 1

        t_wait = time.perf_counter()
        with self._infer_semaphore:
            queue_wait_ms = (time.perf_counter() - t_wait) * 1000.0
            t_inf = time.perf_counter()
            if batched_execution:
                try:
                    raw_batch = self.session.run(None, {self.input_name: batch_tensor})[0]
                except _ORT_SHAPE_ERRORS as exc:
                    logger.info("Static-batch fallback triggered (%s)", exc)
                    batched_execution = False
                    slices = [
                        np.asarray(
                            self.session.run(None, {self.input_name: batch_tensor[i : i + 1]})[0]
                        )
                        for i in range(batch_size)
                    ]
                    raw_batch = np.concatenate(slices, axis=0)
            else:
                slices = [
                    np.asarray(
                        self.session.run(None, {self.input_name: batch_tensor[i : i + 1]})[0]
                    )
                    for i in range(batch_size)
                ]
                raw_batch = np.concatenate(slices, axis=0)
            inference_ms = (time.perf_counter() - t_inf) * 1000.0

        t_post = time.perf_counter()
        batch_detections = postprocess_batch_per_class_nms(
            raw_batch,
            metas=metas,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
        )
        postprocess_ms = (time.perf_counter() - t_post) * 1000.0
        total_ms = (time.perf_counter() - t_total) * 1000.0

        per_item_pre = round(preprocess_ms / batch_size, 3)
        per_item_wait = round(queue_wait_ms / batch_size, 3)
        per_item_inf = round(inference_ms / batch_size, 3)
        per_item_post = round(postprocess_ms / batch_size, 3)
        per_item_total = round(total_ms / batch_size, 3)

        items: list[dict[str, Any]] = []
        for image_bgr, dets in zip(images_bgr, batch_detections, strict=True):
            items.append({
                "model": self.model_name,
                "image_shape": [int(image_bgr.shape[0]), int(image_bgr.shape[1])],
                "count": len(dets),
                "detections": [d.to_dict() for d in dets],
                "preprocess_ms": per_item_pre,
                "queue_wait_ms": per_item_wait,
                "inference_ms": per_item_inf,
                "postprocess_ms": per_item_post,
                "total_ms": per_item_total,
            })

        return {
            "model": self.model_name,
            "batch_size": batch_size,
            "batched_execution": batched_execution,
            "items": items,
            "preprocess_ms": round(preprocess_ms, 3),
            "queue_wait_ms": round(queue_wait_ms, 3),
            "inference_ms": round(inference_ms, 3),
            "postprocess_ms": round(postprocess_ms, 3),
            "total_ms": round(total_ms, 3),
        }


def sanitize_filename(filename: str | None, fallback: str = "upload.bin") -> str:
    """Strip path traversal components and unsafe/non-printable characters from upload names."""
    if not filename:
        return fallback
    parts = [p for p in re.split(r"[/\\]+", filename.strip()) if p]
    base = Path(parts[-1]).name if parts else ""
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned[:128]


def _validate_image_magic_bytes(raw_bytes: bytes) -> str:
    """Verify supported image signatures (JPEG, PNG, WEBP, BMP) before OpenCV decoding."""
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "webp"
    if len(raw_bytes) >= 14 and raw_bytes.startswith(b"BM"):
        return "bmp"
    raise HTTPException(
        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        detail="Unsupported media type; expected JPEG, PNG, WEBP, or BMP image magic bytes.",
    )


def _normalize_request_id(header_val: str | None) -> str:
    if header_val:
        candidate = header_val.strip()
        try:
            parsed = uuid.UUID(candidate, version=4)
            if str(parsed) == candidate.lower():
                return str(parsed)
        except ValueError:
            pass
    return str(uuid.uuid4())


def _resolve_default_model_path() -> Path | None:
    env_path = os.environ.get(MODEL_PATH_ENV_VAR, "").strip()
    if env_path:
        return Path(env_path)
    for candidate in DEFAULT_MODEL_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


def _check_content_length_header(raw_header: str | None, max_bytes: int) -> None:
    if raw_header is None or not raw_header.strip():
        return
    try:
        length = int(raw_header.strip())
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid Content-Length header.",
        ) from exc
    if length < 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid negative Content-Length header.",
        )
    if length > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Content-Length {length} exceeds maximum allowed {max_bytes} bytes.",
        )


class _StreamBodyTooLargeError(Exception):
    """Raised internally when a streamed request body exceeds the configured byte limit."""


def _is_truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}


class _EarlyContentLengthGuardMiddleware:
    """Enforce pre-body rate limit, fail-closed auth, and upload byte caps at the ASGI layer."""

    _PATH_LIMITS: ClassVar[dict[str, int]] = {
        "/detect": MAX_SINGLE_CONTENT_LENGTH,
        "/detect/batch": MAX_BATCH_CONTENT_LENGTH,
    }
    _PROTECTED_PATHS: ClassVar[frozenset[str]] = frozenset({"/detect", "/detect/batch", "/metrics"})

    def __init__(
        self,
        app_inner: Any,
        metrics: PrometheusMetrics | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self.app = app_inner
        self.metrics = metrics
        self.rate_limiter = rate_limiter

    async def _send_rejection(
        self,
        send: Any,
        status_code: int,
        detail: str,
        *,
        reason: str | None = None,
        extra_headers: Sequence[tuple[bytes, bytes]] = (),
    ) -> None:
        if self.metrics is not None:
            metric_reason = reason or (
                "payload_too_large"
                if status_code == status.HTTP_413_CONTENT_TOO_LARGE
                else "bad_request"
            )
            self.metrics.record_rejected(metric_reason)
        body = json.dumps({"detail": detail}).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            *extra_headers,
        ]
        await send({
            "type": "http.response.start",
            "status": status_code,
            "headers": headers,
        })
        await send({"type": "http.response.body", "body": body})

    def _check_auth(self, scope: dict[str, Any], path: str) -> tuple[int, str, str] | None:
        client = scope.get("client")
        client_ip = client[0] if client else "unknown"
        expected_key = os.environ.get(API_KEY_ENV_VAR, "")
        if expected_key:
            provided_key: str | None = None
            for k, v in scope.get("headers", ()):
                if k.lower() == b"x-api-key":
                    provided_key = v.decode("latin-1")
                    break
            if not provided_key or not hmac.compare_digest(
                provided_key.encode("utf-8"),
                expected_key.encode("utf-8"),
            ):
                logger.warning(
                    "Unauthorized request rejected pre-body",
                    extra={"event": "auth_failed", "client_ip": client_ip, "path": path},
                )
                return (
                    status.HTTP_401_UNAUTHORIZED,
                    "Invalid or missing X-API-Key header.",
                    "auth_failed",
                )
            return None

        if _is_truthy_env(ALLOW_UNAUTHENTICATED_ENV_VAR):
            return None

        logger.warning(
            "Rejected request because API authentication is not configured",
            extra={"event": "auth_unconfigured", "client_ip": client_ip, "path": path},
        )
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Authentication is not configured. Set EDGEVISION_API_KEY or opt in with EDGEVISION_ALLOW_UNAUTHENTICATED=1.",
            "auth_unconfigured",
        )

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            path = scope.get("path", "").rstrip("/") or "/"
            if path in self._PROTECTED_PATHS:
                client = scope.get("client")
                client_ip = client[0] if client else "unknown"
                if self.rate_limiter is not None:
                    allowed, retry_after = self.rate_limiter.allow(client_ip)
                    if not allowed:
                        logger.warning(
                            "Rate limit exceeded pre-body",
                            extra={"event": "rate_limited", "client_ip": client_ip, "path": path},
                        )
                        retry_header = (
                            b"retry-after",
                            str(max(1, int(retry_after) + 1)).encode("ascii"),
                        )
                        await self._send_rejection(
                            send,
                            status.HTTP_429_TOO_MANY_REQUESTS,
                            "Rate limit exceeded (60 requests per minute).",
                            reason="rate_limited",
                            extra_headers=(retry_header,),
                        )
                        return

                auth_failure = self._check_auth(scope, path)
                if auth_failure is not None:
                    code, detail, reason = auth_failure
                    await self._send_rejection(send, code, detail, reason=reason)
                    return

            if scope.get("method") == "POST":
                max_len = self._PATH_LIMITS.get(path)
                if max_len is not None:
                    raw_cl: str | None = None
                    for k, v in scope.get("headers", ()):
                        if k.lower() == b"content-length":
                            raw_cl = v.decode("latin-1")
                            break
                    try:
                        _check_content_length_header(raw_cl, max_len)
                    except HTTPException as exc:
                        await self._send_rejection(send, exc.status_code, str(exc.detail))
                        return

                    received = 0
                    exceeded = False
                    override_sent = False
                    limit_detail = f"Streamed request body exceeds maximum allowed {max_len} bytes."

                    async def guarded_receive() -> dict[str, Any]:
                        nonlocal received, exceeded
                        message = await receive()
                        if message.get("type") == "http.request":
                            received += len(message.get("body", b""))
                            if received > max_len:
                                exceeded = True
                                raise _StreamBodyTooLargeError()
                        return message

                    async def guarded_send(message: dict[str, Any]) -> None:
                        nonlocal override_sent
                        if exceeded:
                            if not override_sent and message.get("type") == "http.response.start":
                                override_sent = True
                                await self._send_rejection(
                                    send,
                                    status.HTTP_413_CONTENT_TOO_LARGE,
                                    limit_detail,
                                )
                            return
                        await send(message)

                    try:
                        await self.app(scope, guarded_receive, guarded_send)
                    except _StreamBodyTooLargeError:
                        if not override_sent:
                            override_sent = True
                            await self._send_rejection(
                                send,
                                status.HTTP_413_CONTENT_TOO_LARGE,
                                limit_detail,
                            )
                    return
        await self.app(scope, receive, send)


class _SecurityAndCorrelationMiddleware:
    """Inject security headers, UUIDv4 X-Request-ID correlation, 500 safety net, and metrics."""

    def __init__(self, app_inner: Any, metrics: PrometheusMetrics) -> None:
        self.app = app_inner
        self.metrics = metrics

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        incoming_id: str | None = None
        for k, v in scope.get("headers", ()):
            if k.lower() == b"x-request-id":
                incoming_id = v.decode("latin-1")
                break
        request_id = _normalize_request_id(incoming_id)
        path = scope.get("path", "/")
        normalized_path = path.rstrip("/") or "/"
        token = _REQUEST_ID_CTX.set(request_id)
        response_started = False

        async def send_with_headers(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
                status_code = int(message.get("status", 500))
                self.metrics.record_request(path, status_code)
                headers = [
                    (k, v)
                    for k, v in message.get("headers", [])
                    if k.lower()
                    not in {
                        b"x-content-type-options",
                        b"x-frame-options",
                        b"cache-control",
                        b"content-security-policy",
                        b"x-request-id",
                    }
                ]
                csp_header = (
                    _DEMO_CSP_HEADER
                    if normalized_path == "/demo" and status_code == status.HTTP_200_OK
                    else _API_CSP_HEADER
                )
                headers.extend(_BASE_SECURITY_HEADERS)
                headers.append(csp_header)
                headers.append((b"x-request-id", request_id.encode("ascii")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_headers)
        except Exception:
            logger.exception(
                "Unhandled exception during request handling",
                extra={"event": "unhandled_exception", "path": path},
            )
            if not response_started:
                body = json.dumps({"detail": "Internal server error."}).encode("utf-8")
                await send_with_headers({
                    "type": "http.response.start",
                    "status": status.HTTP_500_INTERNAL_SERVER_ERROR,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode("ascii")),
                    ],
                })
                await send_with_headers({"type": "http.response.body", "body": body})
        finally:
            _REQUEST_ID_CTX.reset(token)


def _read_bounded_upload(
    upload: UploadFile,
    max_bytes: int = MAX_UPLOAD_BYTES,
    metrics: PrometheusMetrics | None = None,
) -> bytes:
    """Read upload synchronously in chunks and enforce MAX_UPLOAD_BYTES (HTTP 413)."""
    chunks: list[bytes] = []
    total = 0
    upload.file.seek(0)
    while True:
        chunk = upload.file.read(64 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            if metrics is not None:
                metrics.record_rejected("payload_too_large")
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Upload exceeds maximum allowed size of {max_bytes} bytes.",
            )
        chunks.append(chunk)
    if total == 0:
        if metrics is not None:
            metrics.record_rejected("bad_request")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    return b"".join(chunks)


def _inspect_image_dimensions(raw_bytes: bytes, fmt: str) -> tuple[int, int] | None:
    """Extract (width, height) from raw image headers via stdlib struct before decoding pixels."""
    n = len(raw_bytes)
    if fmt == "png":
        if n >= 24 and raw_bytes[12:16] == b"IHDR":
            w, h = struct.unpack(">II", raw_bytes[16:24])
            return (w, h)
        return None
    if fmt == "bmp":
        if n >= 26:
            dib_size = struct.unpack("<I", raw_bytes[14:18])[0]
            if dib_size == 12 and n >= 22:
                w, h = struct.unpack("<HH", raw_bytes[18:22])
                return (w, h)
            if dib_size >= 40:
                w, h = struct.unpack("<ii", raw_bytes[18:26])
                return (w, abs(h))
        return None
    if fmt == "webp":
        if n < 30:
            return None
        chunk = raw_bytes[12:16]
        if chunk == b"VP8 " and raw_bytes[23:26] == b"\x9d\x01\x2a":
            w_raw, h_raw = struct.unpack("<HH", raw_bytes[26:30])
            return (w_raw & 0x3FFF, h_raw & 0x3FFF)
        if chunk == b"VP8L" and raw_bytes[20] == 0x2F:
            bits = struct.unpack("<I", raw_bytes[21:25])[0]
            return ((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
        if chunk == b"VP8X":
            w = int.from_bytes(raw_bytes[24:27], "little") + 1
            h = int.from_bytes(raw_bytes[27:30], "little") + 1
            return (w, h)
        return None
    if fmt == "jpeg":
        pos = 2
        sof_markers = {
            0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
            0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
        }
        while pos + 1 < n:
            if raw_bytes[pos] != 0xFF:
                pos += 1
                continue
            while pos < n and raw_bytes[pos] == 0xFF:
                pos += 1
            if pos >= n:
                break
            marker = raw_bytes[pos]
            pos += 1
            if marker in {0xD8, 0xD9, 0xDA, 0x00}:
                if marker in {0xD9, 0xDA}:
                    break
                continue
            if (0xD0 <= marker <= 0xD7) or marker == 0x01:
                continue
            if pos + 2 > n:
                break
            seg_len = struct.unpack(">H", raw_bytes[pos : pos + 2])[0]
            if seg_len < 2 or pos + seg_len > n:
                break
            if marker in sof_markers and pos + 7 <= n:
                h, w = struct.unpack(">HH", raw_bytes[pos + 3 : pos + 7])
                return (w, h)
            pos += seg_len
        return None
    return None


def _validate_and_measure_image_header(
    raw_bytes: bytes,
    metrics: PrometheusMetrics | None = None,
) -> tuple[int, int]:
    """Validate image magic bytes + header dims and enforce single-frame pixel limit pre-decode."""
    try:
        fmt = _validate_image_magic_bytes(raw_bytes)
    except HTTPException:
        if metrics is not None:
            metrics.record_rejected("unsupported_media_type")
        raise

    dims = _inspect_image_dimensions(raw_bytes, fmt)
    if dims is None:
        if metrics is not None:
            metrics.record_rejected("bad_request")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unable to parse valid {fmt.upper()} header dimensions.",
        )

    hdr_w, hdr_h = dims
    if hdr_w <= 0 or hdr_h <= 0:
        if metrics is not None:
            metrics.record_rejected("bad_request")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Image header declares non-positive dimensions.",
        )
    if hdr_w * hdr_h > MAX_IMAGE_PIXELS:
        if metrics is not None:
            metrics.record_rejected("payload_too_large")
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Image header dimensions {hdr_w}x{hdr_h} exceed maximum allowed "
                f"{MAX_IMAGE_PIXELS} pixels."
            ),
        )
    return hdr_w, hdr_h


def _decode_image_bgr(
    raw_bytes: bytes,
    metrics: PrometheusMetrics | None = None,
    *,
    skip_header_validation: bool = False,
) -> np.ndarray:
    if not skip_header_validation:
        _validate_and_measure_image_header(raw_bytes, metrics=metrics)

    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if image_bgr is None:
        if metrics is not None:
            metrics.record_rejected("bad_request")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid image.",
        )
    h, w = image_bgr.shape[:2]
    if h * w > MAX_IMAGE_PIXELS:
        if metrics is not None:
            metrics.record_rejected("payload_too_large")
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Image dimensions {w}x{h} exceed maximum allowed {MAX_IMAGE_PIXELS} pixels.",
        )
    return image_bgr


def create_app(
    model_path: str | Path | None = None,
    rate_limiter: RateLimiter | None = None,
) -> FastAPI:
    """Create a configured, thread-safe FastAPI EdgeVision inference application."""
    disable_docs = os.environ.get(DISABLE_DOCS_ENV_VAR, "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    limiter: RateLimiter = rate_limiter or InMemoryRateLimiter()
    metrics = PrometheusMetrics()
    engine_lock = threading.Lock()
    state: dict[str, ONNXVisionEngine | None] = {"engine": None}

    if model_path is not None:
        state["engine"] = ONNXVisionEngine(Path(model_path))

    def _try_autoload() -> ONNXVisionEngine | None:
        if state["engine"] is not None:
            return state["engine"]
        with engine_lock:
            if state["engine"] is None:
                candidate = _resolve_default_model_path()
                if candidate is not None and candidate.is_file():
                    state["engine"] = ONNXVisionEngine(candidate)
            return state["engine"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        engine = _try_autoload()
        if engine is not None:
            engine.warmup(runs=3)
        yield

    application = FastAPI(
        title="EdgeVision-Bench Inference API",
        version="1.2.0",
        description="Hardened synchronous CPU ONNX Runtime object detection service.",
        docs_url=None if disable_docs else "/docs",
        redoc_url=None if disable_docs else "/redoc",
        openapi_url=None if disable_docs else "/openapi.json",
        lifespan=lifespan,
    )

    def _get_engine() -> ONNXVisionEngine:
        engine = _try_autoload()
        if engine is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No ONNX model is loaded. Export a model or set EDGEVISION_MODEL_PATH.",
            )
        return engine

    @application.get("/livez", response_model=LivezResponse)
    def livez() -> LivezResponse:
        return LivezResponse(status="alive")

    @application.get("/readyz", response_model=HealthResponse)
    def readyz() -> HealthResponse:
        engine = _try_autoload()
        if engine is None or not engine.is_warmed:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Inference engine is not loaded and warmed up.",
            )
        return HealthResponse(
            status="ready",
            model_loaded=True,
            model=engine.model_name,
            providers=engine.providers,
            dynamic_batch=engine.supports_dynamic_batch,
        )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        engine = _try_autoload()
        return HealthResponse(
            status="ok",
            model_loaded=engine is not None,
            model=engine.model_name if engine is not None else None,
            providers=engine.providers if engine is not None else [],
            dynamic_batch=engine.supports_dynamic_batch if engine is not None else False,
        )

    if not disable_docs:

        @application.get("/demo", response_class=HTMLResponse, include_in_schema=False)
        def interactive_demo() -> HTMLResponse:
            if not _DEMO_HTML_PATH.is_file():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Interactive demo asset is unavailable.",
                )
            return HTMLResponse(content=_DEMO_HTML_PATH.read_text(encoding="utf-8"))

    @application.get(
        "/metrics",
        include_in_schema=not disable_docs,
    )
    def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(
            metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @application.post(
        "/detect",
        response_model=DetectResponse,
    )
    def detect(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        conf_thres: Annotated[float, Query(ge=MIN_CONF_THRES, le=1.0)] = 0.25,
        iou_thres: Annotated[float, Query(ge=0.0, le=1.0)] = 0.45,
    ) -> DetectResponse:
        engine = _get_engine()
        t_req = time.perf_counter()
        safe_name = sanitize_filename(file.filename, fallback="image.bin")
        raw_bytes = _read_bounded_upload(file, metrics=metrics)
        image_bgr = _decode_image_bgr(raw_bytes, metrics=metrics)
        result = engine.predict_bgr(image_bgr, conf_thres=conf_thres, iou_thres=iou_thres)
        result["total_ms"] = round((time.perf_counter() - t_req) * 1000.0, 3)
        metrics.record_inference_ms(engine.model_name, result["inference_ms"])
        metrics.record_queue_wait_ms(engine.model_name, result["queue_wait_ms"])

        client_ip = request.client.host if request.client else "unknown"
        logger.info(
            "Single-image detection completed",
            extra={
                "event": "detect",
                "client_ip": client_ip,
                "upload_filename": safe_name,
                "model": result["model"],
                "detections": result["count"],
                "preprocess_ms": result["preprocess_ms"],
                "queue_wait_ms": result["queue_wait_ms"],
                "inference_ms": result["inference_ms"],
                "postprocess_ms": result["postprocess_ms"],
                "total_ms": result["total_ms"],
            },
        )
        return DetectResponse(**result)

    @application.post(
        "/detect/batch",
        response_model=BatchDetectResponse,
    )
    def detect_batch(
        request: Request,
        files: Annotated[list[UploadFile], File(...)],
        conf_thres: Annotated[float, Query(ge=MIN_CONF_THRES, le=1.0)] = 0.25,
        iou_thres: Annotated[float, Query(ge=0.0, le=1.0)] = 0.45,
    ) -> BatchDetectResponse:
        if not files:
            metrics.record_rejected("bad_request")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="At least one image file is required.",
            )
        if len(files) > MAX_BATCH_SIZE:
            metrics.record_rejected("bad_request")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Batch size {len(files)} exceeds maximum allowed limit of {MAX_BATCH_SIZE}.",
            )

        engine = _get_engine()
        t_batch = time.perf_counter()
        raw_payloads: list[bytes] = []
        safe_names: list[str] = []
        total_pixels = 0

        # Pass 1: Read uploads, validate headers, and enforce cumulative pixel cap BEFORE decoding.
        for idx, upload in enumerate(files):
            safe_names.append(sanitize_filename(upload.filename, fallback=f"image_{idx}.bin"))
            raw_bytes = _read_bounded_upload(upload, metrics=metrics)
            hdr_w, hdr_h = _validate_and_measure_image_header(raw_bytes, metrics=metrics)
            total_pixels += hdr_w * hdr_h
            if total_pixels > MAX_BATCH_IMAGE_PIXELS:
                metrics.record_rejected("payload_too_large")
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=(
                        f"Aggregate batch pixel count {total_pixels} exceeds maximum allowed "
                        f"{MAX_BATCH_IMAGE_PIXELS} pixels."
                    ),
                )
            raw_payloads.append(raw_bytes)

        # Pass 2: Decode only after entire batch passes budget checks.
        images_bgr = [
            _decode_image_bgr(raw_bytes, metrics=metrics, skip_header_validation=True)
            for raw_bytes in raw_payloads
        ]

        batch_pred = engine.predict_batch_bgr(
            images_bgr, conf_thres=conf_thres, iou_thres=iou_thres
        )
        results = [
            BatchItemResult(filename=name, **item)
            for name, item in zip(safe_names, batch_pred["items"], strict=True)
        ]
        total_ms = round((time.perf_counter() - t_batch) * 1000.0, 3)
        metrics.record_inference_ms(engine.model_name, batch_pred["inference_ms"])
        metrics.record_queue_wait_ms(engine.model_name, batch_pred["queue_wait_ms"])

        client_ip = request.client.host if request.client else "unknown"
        logger.info(
            "Batch detection completed",
            extra={
                "event": "detect_batch",
                "client_ip": client_ip,
                "model": engine.model_name,
                "batch_size": len(results),
                "batched_execution": batch_pred["batched_execution"],
                "upload_filenames": safe_names,
                "preprocess_ms": batch_pred["preprocess_ms"],
                "queue_wait_ms": batch_pred["queue_wait_ms"],
                "inference_ms": batch_pred["inference_ms"],
                "postprocess_ms": batch_pred["postprocess_ms"],
                "total_ms": total_ms,
            },
        )
        return BatchDetectResponse(
            model=engine.model_name,
            batch_size=len(results),
            batched_execution=batch_pred["batched_execution"],
            results=results,
            preprocess_ms=batch_pred["preprocess_ms"],
            queue_wait_ms=batch_pred["queue_wait_ms"],
            inference_ms=batch_pred["inference_ms"],
            postprocess_ms=batch_pred["postprocess_ms"],
            total_ms=total_ms,
        )

    # Stack middleware: SecurityAndCorrelation is outermost so even 401/413/429/500/503 carry headers + X-Request-ID.
    application.add_middleware(
        _EarlyContentLengthGuardMiddleware,
        metrics=metrics,
        rate_limiter=limiter,
    )
    application.add_middleware(_SecurityAndCorrelationMiddleware, metrics=metrics)
    application.state.rate_limiter = limiter
    application.state.metrics = metrics
    application.state.engine_state = state
    return application


app = create_app()

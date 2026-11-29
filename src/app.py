"""Hardened synchronous FastAPI inference service for EdgeVision-Bench."""

from __future__ import annotations

import hmac
import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, ClassVar

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import (
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from pydantic import BaseModel, Field

from src.vision_core import postprocess_per_class_nms, preprocess

MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024
MAX_IMAGE_PIXELS: int = 33_554_432
MAX_BATCH_SIZE: int = 8
MAX_SINGLE_CONTENT_LENGTH: int = MAX_UPLOAD_BYTES + 1024 * 1024
MAX_BATCH_CONTENT_LENGTH: int = MAX_BATCH_SIZE * MAX_UPLOAD_BYTES + 2 * 1024 * 1024
RATE_LIMIT_REQUESTS: int = 60
RATE_LIMIT_WINDOW_SECONDS: float = 60.0
API_KEY_ENV_VAR: str = "EDGEVISION_API_KEY"
MODEL_PATH_ENV_VAR: str = "EDGEVISION_MODEL_PATH"
DEFAULT_MODEL_CANDIDATES: tuple[Path, ...] = (
    Path("models/yolov8n_int8_static.onnx"),
    Path("models/yolov8n_fp32.onnx"),
)


class _JsonLogFormatter(logging.Formatter):
    """Emit structured single-line JSON log records."""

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
    inference_ms: float
    postprocess_ms: float
    total_ms: float


class BatchItemResult(DetectResponse):
    filename: str


class BatchDetectResponse(BaseModel):
    model: str
    batch_size: int
    results: list[BatchItemResult]
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model: str | None
    providers: list[str]


class InMemoryRateLimiter:
    """Thread-safe sliding-window per-IP rate limiter.

    shortcut: in-memory deque state is per-process; replace with Redis when running multiple workers.
    """

    def __init__(
        self,
        max_requests: int = RATE_LIMIT_REQUESTS,
        window_seconds: float = RATE_LIMIT_WINDOW_SECONDS,
    ) -> None:
        if max_requests < 1 or window_seconds <= 0.0:
            raise ValueError("max_requests must be >= 1 and window_seconds > 0")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client_ip: str) -> tuple[bool, float]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets[client_ip]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(0.0, bucket[0] + self.window_seconds - now)
                return False, retry_after
            bucket.append(now)
            if len(self._buckets) > 10_000:
                stale = [ip for ip, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
                for ip in stale:
                    del self._buckets[ip]
            return True, 0.0


class ONNXVisionEngine:
    """CPU ONNX Runtime wrapper sharing vision_core preprocessing and per-class NMS."""

    def __init__(self, model_path: str | Path) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {path}")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.model_path = path
        self.model_name = path.name
        self.session = ort.InferenceSession(
            str(path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        self.imgsz = self._infer_input_hw(input_meta.shape)
        self.providers = list(self.session.get_providers())
        logger.info(
            "Loaded ONNX Runtime session",
            extra={
                "event": "model_loaded",
                "model": self.model_name,
                "imgsz": list(self.imgsz),
                "providers": self.providers,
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
            "inference_ms": round(inference_ms, 3),
            "postprocess_ms": round(postprocess_ms, 3),
            "total_ms": round(total_ms, 3),
        }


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


class _EarlyContentLengthGuardMiddleware:
    """Reject oversized Content-Length headers at the ASGI layer before multipart spooling."""

    _PATH_LIMITS: ClassVar[dict[str, int]] = {
        "/detect": MAX_SINGLE_CONTENT_LENGTH,
        "/detect/batch": MAX_BATCH_CONTENT_LENGTH,
    }

    def __init__(self, app_inner: Any) -> None:
        self.app = app_inner

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http" and scope.get("method") == "POST":
            path = scope.get("path", "").rstrip("/") or "/"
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
                    body = json.dumps({"detail": exc.detail}).encode("utf-8")
                    await send({
                        "type": "http.response.start",
                        "status": exc.status_code,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode("ascii")),
                        ],
                    })
                    await send({"type": "http.response.body", "body": body})
                    return
        await self.app(scope, receive, send)


def _read_bounded_upload(upload: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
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
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Upload exceeds maximum allowed size of {max_bytes} bytes.",
            )
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    return b"".join(chunks)


def _decode_image_bgr(raw_bytes: bytes) -> np.ndarray:
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid image.",
        )
    h, w = image_bgr.shape[:2]
    if h * w > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Image dimensions {w}x{h} exceed maximum allowed {MAX_IMAGE_PIXELS} pixels.",
        )
    return image_bgr


def create_app(
    model_path: str | Path | None = None,
    rate_limiter: InMemoryRateLimiter | None = None,
) -> FastAPI:
    """Create a configured, thread-safe FastAPI EdgeVision inference application."""
    application = FastAPI(
        title="EdgeVision-Bench Inference API",
        version="1.0.0",
        description="Hardened synchronous CPU ONNX Runtime object detection service.",
    )
    limiter = rate_limiter or InMemoryRateLimiter()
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

    def _get_engine() -> ONNXVisionEngine:
        engine = _try_autoload()
        if engine is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No ONNX model is loaded. Export a model or set EDGEVISION_MODEL_PATH.",
            )
        return engine

    def verify_api_key(
        request: Request,
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    ) -> None:
        expected_key = os.environ.get(API_KEY_ENV_VAR, "")
        if not expected_key:
            return
        if not x_api_key or not hmac.compare_digest(
            x_api_key.encode("utf-8"),
            expected_key.encode("utf-8"),
        ):
            client_ip = request.client.host if request.client else "unknown"
            logger.warning(
                "Unauthorized inference request rejected",
                extra={"event": "auth_failed", "client_ip": client_ip, "path": request.url.path},
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key header.",
            )

    def enforce_rate_limit(request: Request) -> None:
        # Use direct peer socket IP rather than spoofable X-Forwarded-For headers
        client_ip = request.client.host if request.client else "unknown"
        allowed, retry_after = limiter.allow(client_ip)
        if not allowed:
            logger.warning(
                "Rate limit exceeded",
                extra={"event": "rate_limited", "client_ip": client_ip, "path": request.url.path},
            )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded (60 requests per minute).",
                headers={"Retry-After": f"{max(1, int(retry_after) + 1)}"},
            )

    def enforce_single_content_length(request: Request) -> None:
        _check_content_length_header(
            request.headers.get("content-length"),
            MAX_SINGLE_CONTENT_LENGTH,
        )

    def enforce_batch_content_length(request: Request) -> None:
        _check_content_length_header(
            request.headers.get("content-length"),
            MAX_BATCH_CONTENT_LENGTH,
        )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        engine = _try_autoload()
        return HealthResponse(
            status="ok",
            model_loaded=engine is not None,
            model=engine.model_name if engine is not None else None,
            providers=engine.providers if engine is not None else [],
        )

    @application.post(
        "/detect",
        response_model=DetectResponse,
        dependencies=[
            Depends(enforce_single_content_length),
            Depends(verify_api_key),
            Depends(enforce_rate_limit),
        ],
    )
    def detect(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        conf_thres: Annotated[float, Query(ge=0.0, le=1.0)] = 0.25,
        iou_thres: Annotated[float, Query(ge=0.0, le=1.0)] = 0.45,
    ) -> DetectResponse:
        engine = _get_engine()
        t_req = time.perf_counter()
        raw_bytes = _read_bounded_upload(file)
        image_bgr = _decode_image_bgr(raw_bytes)
        result = engine.predict_bgr(image_bgr, conf_thres=conf_thres, iou_thres=iou_thres)
        result["total_ms"] = round((time.perf_counter() - t_req) * 1000.0, 3)

        client_ip = request.client.host if request.client else "unknown"
        logger.info(
            "Single-image detection completed",
            extra={
                "event": "detect",
                "client_ip": client_ip,
                "model": result["model"],
                "detections": result["count"],
                "preprocess_ms": result["preprocess_ms"],
                "inference_ms": result["inference_ms"],
                "postprocess_ms": result["postprocess_ms"],
                "total_ms": result["total_ms"],
            },
        )
        return DetectResponse(**result)

    @application.post(
        "/detect/batch",
        response_model=BatchDetectResponse,
        dependencies=[
            Depends(enforce_batch_content_length),
            Depends(verify_api_key),
            Depends(enforce_rate_limit),
        ],
    )
    def detect_batch(
        request: Request,
        files: Annotated[list[UploadFile], File(...)],
        conf_thres: Annotated[float, Query(ge=0.0, le=1.0)] = 0.25,
        iou_thres: Annotated[float, Query(ge=0.0, le=1.0)] = 0.45,
    ) -> BatchDetectResponse:
        if not files:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="At least one image file is required.",
            )
        if len(files) > MAX_BATCH_SIZE:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Batch size {len(files)} exceeds maximum allowed limit of {MAX_BATCH_SIZE}.",
            )

        engine = _get_engine()
        t_batch = time.perf_counter()
        results: list[BatchItemResult] = []
        pre_sum = 0.0
        inf_sum = 0.0
        post_sum = 0.0

        for idx, upload in enumerate(files):
            t_item = time.perf_counter()
            raw_bytes = _read_bounded_upload(upload)
            image_bgr = _decode_image_bgr(raw_bytes)
            pred = engine.predict_bgr(image_bgr, conf_thres=conf_thres, iou_thres=iou_thres)
            pred["total_ms"] = round((time.perf_counter() - t_item) * 1000.0, 3)
            pre_sum += pred["preprocess_ms"]
            inf_sum += pred["inference_ms"]
            post_sum += pred["postprocess_ms"]
            results.append(
                BatchItemResult(
                    filename=upload.filename or f"image_{idx}",
                    **pred,
                )
            )

        total_ms = round((time.perf_counter() - t_batch) * 1000.0, 3)
        client_ip = request.client.host if request.client else "unknown"
        logger.info(
            "Batch detection completed",
            extra={
                "event": "detect_batch",
                "client_ip": client_ip,
                "model": engine.model_name,
                "batch_size": len(results),
                "preprocess_ms": round(pre_sum, 3),
                "inference_ms": round(inf_sum, 3),
                "postprocess_ms": round(post_sum, 3),
                "total_ms": total_ms,
            },
        )
        return BatchDetectResponse(
            model=engine.model_name,
            batch_size=len(results),
            results=results,
            preprocess_ms=round(pre_sum, 3),
            inference_ms=round(inf_sum, 3),
            postprocess_ms=round(post_sum, 3),
            total_ms=total_ms,
        )

    application.add_middleware(_EarlyContentLengthGuardMiddleware)
    application.state.rate_limiter = limiter
    application.state.engine_state = state
    return application


app = create_app()

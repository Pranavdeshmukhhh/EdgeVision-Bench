"""Live HTTP concurrency load benchmark for EdgeVision-Bench inference serving."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import multiprocessing
import os
import socket
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import uvicorn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def get_pid_peak_rss_mb(pid: int) -> float:
    """Query peak resident set size (MiB) of a running child process using stdlib only."""
    if pid <= 0:
        return 0.0
    if sys.platform == "win32":

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int
        k32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.c_ulong,
        ]
        k32.K32GetProcessMemoryInfo.restype = ctypes.c_int

        process_query_limited_info = 0x1000
        handle = k32.OpenProcess(process_query_limited_info, 0, pid)
        if not handle:
            return 0.0
        try:
            if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
        finally:
            k32.CloseHandle(handle)
        return 0.0

    status_file = Path(f"/proc/{pid}/status")
    if status_file.is_file():
        vm_rss_kb = 0.0
        for line in status_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
            if line.startswith("VmRSS:"):
                vm_rss_kb = float(line.split()[1])
        return vm_rss_kb / 1024.0
    return 0.0


def find_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral loopback socket briefly to allocate a free TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def summarize_latencies(
    concurrency: int,
    latencies_ms: Sequence[float],
    elapsed_s: float,
    errors: int,
    peak_rss_mb: float,
) -> dict[str, Any]:
    """Compute throughput (RPS) and P50/P95/P99 latencies from completed request timings."""
    succeeded = len(latencies_ms)
    total_requests = succeeded + errors
    safe_elapsed = max(float(elapsed_s), 1e-9)
    rps = succeeded / safe_elapsed

    if succeeded > 0:
        arr = np.asarray(latencies_ms, dtype=np.float64)
        p50, p95, p99 = (float(x) for x in np.percentile(arr, [50.0, 95.0, 99.0]))
    else:
        p50 = p95 = p99 = 0.0

    return {
        "concurrency": int(concurrency),
        "requests": int(total_requests),
        "succeeded": int(succeeded),
        "errors": int(errors),
        "elapsed_s": round(safe_elapsed, 3),
        "rps": round(rps, 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "p99_ms": round(p99, 2),
        "peak_rss_mb": round(float(peak_rss_mb), 2),
    }


def render_load_test_markdown(
    rows: Sequence[dict[str, Any]],
    *,
    model_name: str,
    microbatch: bool,
) -> str:
    """Format concurrency sweep results as a concise Markdown table."""
    mode = "EDGEVISION_MICROBATCH=1" if microbatch else "EDGEVISION_MICROBATCH=0 (sync)"
    lines = [
        f"## HTTP Concurrency Load Test (`{model_name}`, `{mode}`)",
        "",
        "| Concurrency | Requests | Errors | RPS | P50 (ms) | P95 (ms) | P99 (ms) | Server Peak RSS (MB) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['concurrency']} | {r['requests']} | {r['errors']} | "
            f"{r['rps']:.2f} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | "
            f"{r['p99_ms']:.2f} | {r['peak_rss_mb']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def _run_uvicorn_server(host: str, port: int, env_overrides: dict[str, str]) -> None:
    os.environ.update(env_overrides)
    os.chdir(str(REPO_ROOT))
    uvicorn.run(
        "src.app:app",
        host=host,
        port=port,
        log_level="error",
        access_log=False,
    )


def _load_probe_image_bytes(image_arg: str | None) -> tuple[bytes, str]:
    if image_arg:
        img_path = Path(image_arg)
        if not img_path.is_file():
            raise FileNotFoundError(f"Probe image not found: {img_path}")
        return img_path.read_bytes(), img_path.name

    coco_dir = REPO_ROOT / "datasets" / "coco128" / "images" / "train2017"
    if coco_dir.is_dir():
        candidates = sorted(coco_dir.glob("*.jpg"))
        if candidates:
            target = candidates[-1]
            return target.read_bytes(), target.name

    rng = np.random.default_rng(42)
    synthetic = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", synthetic)
    if not ok:
        raise RuntimeError("Failed to encode fallback synthetic JPEG image.")
    return buf.tobytes(), "synthetic_640x480.jpg"


async def wait_for_readyz(
    base_url: str,
    proc: multiprocessing.process.BaseProcess,
    timeout_s: float = 30.0,
) -> None:
    """Poll GET /readyz until the live Uvicorn worker returns HTTP 200 or times out."""
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(base_url=base_url, timeout=2.0) as client:
        while time.monotonic() < deadline:
            if not proc.is_alive():
                raise RuntimeError(f"Uvicorn server exited early with code {proc.exitcode}.")
            try:
                resp = await client.get("/readyz")
                if resp.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.1)
    raise TimeoutError(f"Uvicorn server did not become ready at {base_url}/readyz within {timeout_s}s")


async def run_concurrency_level(
    base_url: str,
    image_bytes: bytes,
    filename: str,
    *,
    concurrency: int,
    num_requests: int,
    server_pid: int,
) -> dict[str, Any]:
    """Run num_requests POST /detect calls at fixed httpx pool/semaphore concurrency."""
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    errors = 0

    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=60.0) as client:
        # One untimed request ensures connection pool and caches are warm before timing this tier.
        warm = await client.post("/detect", files={"file": (filename, image_bytes, "image/jpeg")})
        if warm.status_code != 200:
            raise RuntimeError(f"Warmup /detect failed with HTTP {warm.status_code}: {warm.text}")

        async def _one_request() -> None:
            nonlocal errors
            async with sem:
                t0 = time.perf_counter()
                try:
                    resp = await client.post(
                        "/detect",
                        files={"file": (filename, image_bytes, "image/jpeg")},
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status_code == 200:
                        latencies_ms.append(dt_ms)
                    else:
                        errors += 1
                except httpx.HTTPError:
                    errors += 1

        t_all = time.perf_counter()
        await asyncio.gather(*(_one_request() for _ in range(num_requests)))
        elapsed_s = time.perf_counter() - t_all

    peak_rss_mb = get_pid_peak_rss_mb(server_pid)
    return summarize_latencies(concurrency, latencies_ms, elapsed_s, errors, peak_rss_mb)


async def run_load_sweep(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Launch an isolated live Uvicorn server and sweep requested concurrency levels."""
    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    image_bytes, filename = _load_probe_image_bytes(args.image)

    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    env_overrides = {
        "EDGEVISION_MODEL_PATH": str(model_path.resolve()),
        "EDGEVISION_ALLOW_UNAUTHENTICATED": "1",
        "EDGEVISION_DISABLE_DOCS": "1",
        "EDGEVISION_RATE_LIMIT_REQUESTS": "100000",
        "EDGEVISION_MICROBATCH": "1" if args.microbatch else "0",
        "EDGEVISION_INTRA_THREADS": str(args.intra_threads),
    }

    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=_run_uvicorn_server,
        args=("127.0.0.1", port, env_overrides),
        daemon=True,
    )
    proc.start()
    results: list[dict[str, Any]] = []
    try:
        await wait_for_readyz(base_url, proc)
        server_pid = int(proc.pid or 0)
        for c in args.concurrency:
            row = await run_concurrency_level(
                base_url,
                image_bytes,
                filename,
                concurrency=c,
                num_requests=args.requests_per_level,
                server_pid=server_pid,
            )
            results.append(row)
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=2.0)

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Live HTTP concurrency load test against EdgeVision-Bench Uvicorn server."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/yolov8n_int8_static.onnx",
        help="Path to the ONNX model loaded by Uvicorn (default: models/yolov8n_int8_static.onnx).",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Optional probe image path (defaults to held-out coco128 image or synthetic JPEG).",
    )
    parser.add_argument(
        "--concurrency",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8, 16],
        help="Concurrency levels to sweep (default: 1 2 4 8 16).",
    )
    parser.add_argument(
        "--requests-per-level",
        type=int,
        default=32,
        help="Total POST /detect requests per concurrency tier (default: 32).",
    )
    parser.add_argument(
        "--intra-threads",
        type=int,
        default=4,
        help="EDGEVISION_INTRA_THREADS for ORT session (default: 4).",
    )
    parser.add_argument(
        "--microbatch",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable EDGEVISION_MICROBATCH=1 dynamic request batching (default: disabled).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional output path to save structured JSON results.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if any(c < 1 for c in args.concurrency) or args.requests_per_level < 1:
        parser.error("--concurrency values and --requests-per-level must all be >= 1")

    rows = asyncio.run(run_load_sweep(args))
    model_name = Path(args.model).name
    markdown = render_load_test_markdown(rows, model_name=model_name, microbatch=args.microbatch)
    print(markdown)

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "model": model_name,
                    "microbatch": bool(args.microbatch),
                    "intra_threads": int(args.intra_threads),
                    "requests_per_level": int(args.requests_per_level),
                    "levels": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

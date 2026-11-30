# EdgeVision-Bench — Repository Bug & Security Audit

This document records the defects, root causes, and verified fixes uncovered during the adversarial engineering audit of **EdgeVision-Bench**. Every finding below was reproduced prior to patching and is locked down by deterministic regression tests in [`tests/test_engine.py`](tests/test_engine.py).

---

## 1. Detected Bugs

1. **Bug #1 (`src/vision_core.py:preprocess` & `src/app.py:/detect`) — Extreme Aspect-Ratio Resize Crash (`HTTP 500`):**
   Valid 1-pixel-thin banner/strip images (e.g., `1 x 2000` PNG) scaled to `640` produced `round(orig_h * scale) == 0`, raising an unhandled OpenCV `cv2.error: (-215:Assertion failed) inv_scale_x > 0 in function 'resize'` and crashing FastAPI `/detect` with `HTTP 500 Internal Server Error`.
2. **Bug #2 (`src/vision_core.py:_normalize_imgsz`) — Boolean `imgsz` Subtype Bypass:**
   Passing `imgsz=True` or `imgsz=(True, 640)` bypassed `isinstance(imgsz, int)` validation because `bool` is a subclass of `int` in Python, silently resizing frames to `1 x 1` instead of raising `ValueError`.
3. **Bug #3 (`src/vision_core.py:postprocess_per_class_nms`) — `NaN` / `Inf` Prediction Leak (`HTTP 500`):**
   `NaN` or `Inf` coordinates in raw model outputs bypassed `(w > 0) & (h > 0)`, survived `np.clip(np.nan, ...)` and `bx2 <= bx1` (`nan <= nan` is `False` under IEEE-754), and leaked `NaN` floats into `Detection` objects — causing strict JSON serialization failures (`Out of range float values are not JSON compliant: nan`).
4. **Bug #4 (`src/export_onnx.py:derive_export_paths` & `ensure_coco128_calib_dir`) — Invalid Stems & Non-Directory Calibration Path:**
   `derive_export_paths("..")` and `derive_export_paths(".pt")` accepted traversal/dotfile stems (`models/.._fp32.onnx`), while passing a regular file path to `ensure_coco128_calib_dir()` crashed with an unhandled `NotADirectoryError` on `target.iterdir()` or returned directories with fewer than `32` images.
5. **Bug #5 (`src/app.py`, `Dockerfile` & Multipart Handling) — Decompression Bombs, Pre-Spool Multipart Buffering, Eager Import Load & Debian Package Rename:**
   * Compressed uploads under `10 MiB` could still encode massive pixel dimensions (`> 33.5 MP`), risking uncompressed BGR memory exhaustion.
   * Oversized `Content-Length` payloads on `/detect` and `/detect/batch` risked multipart temporary spooling unless rejected at the HTTP header boundary before `request.form()`.
   * Module-level `app = create_app()` eagerly allocated an `ort.InferenceSession` (~35 MB RAM) at `import src.app` time.
   * `Dockerfile` referenced legacy `libglib2.0-0` instead of Debian Trixie `libglib2.0-0t64`.
6. **Bug #6 (`src/export_onnx.py` & `benchmarks/run_edge_bench.py`) — QDQ Kernel Fusion, Calibration/Eval Split Leakage & Win32 `HANDLE` Truncation:**
   * Unscoped `s8s8` QDQ quantized `SiLU` `Sigmoid` elementwise ops and mixed `[0, 640]` box coordinates with `[0, 1]` class probabilities in `/model.22/`, causing a 2.3x x86 latency regression or confidence collapse.
   * Evaluating `mAP` over all 128 `coco128` images overlapped with the first 64 calibration images unless explicitly separated via a disjoint `[:64]` vs `[64:]` holdout split.
   * Calling Win32 `GetCurrentProcess()` in `ctypes` without `restype = ctypes.c_void_p` truncated the 64-bit pseudo-handle (`0xFFFFFFFFFFFFFFFF`), causing `GetProcessMemoryInfo` to return `0.00 MB` RSS on 64-bit Windows.

---

## 2. Root Causes

* **Bugs #1–#3:** Missing lower-bound clamping (`max(1, ...)`), Python `bool <: int` subtype semantics, and IEEE-754 `NaN` propagation (`NaN <= x` is always `False`; `np.clip(NaN, ...)` returns `NaN`).
* **Bug #4:** `pathlib.Path("..").stem` evaluates to `".."`, and `Path.exists()` returns `True` for files as well as directories.
* **Bug #5:** Compressed file byte length does not bound decoded `H * W * 3` memory; FastAPI parses `File(...)` multipart streams prior to route `Depends(...)` execution unless guarded at the ASGI layer.
* **Bug #6:** x86 AVX-VNNI `vpdpbusd` natively accelerates unsigned `u8` activations × signed `s8` per-channel weights (`QUInt8`/`QInt8`), whereas `SiLU` lacks quantized CPU kernels in ONNX Runtime; calibration range estimation on evaluation images introduces optimistic PTQ bias if splits are not disjoint.

---

## 3. Fixes Applied

* **Core Vision Guards (`src/vision_core.py`):** Clamped resized dimensions with `max(1, round(...))`, explicitly rejected `bool` `imgsz` values, and added `np.isfinite(...)` pre-NMS plus `math.isfinite(...)` post-clipping filters.
* **Export & Per-Channel QDQ (`src/export_onnx.py`):** Hardened `derive_export_paths()` against `.` / `..` / dotfile stems, enforced `target.is_dir()` and `>= 32` image validation, added `ImportError` fallback when `sympy` is absent in lean CI environments, and enabled per-channel `QInt8` weight quantization (`--per-channel` default `True`) paired with `QUInt8` activations and `/dfl/` + `/model.22/` non-Conv head exclusions.
* **Hardened Serving & Container (`src/app.py`, `Dockerfile`, `.dockerignore`):** Added early `Content-Length` `HTTP 413` pre-checks (`MAX_UPLOAD_BYTES + 1 MiB` on `/detect`, `MAX_BATCH_SIZE * MAX_UPLOAD_BYTES + 2 MiB` on `/detect/batch`) before multipart spooling while keeping `_read_bounded_upload()`, enforced `MAX_IMAGE_PIXELS = 33_554_432`, switched default `create_app()` to thread-safe lazy model loading, and updated `Dockerfile` for Debian Trixie (`libglib2.0-0t64`).
* **Leak-Free Evaluation (`benchmarks/run_edge_bench.py`):** Added `--disjoint-split` (default `True`) enforcing strict `[:64]` calibration vs `[64:]` calibration-disjoint evaluation on the COCO128 `train2017` smoke subset with runtime set-disjointness verification, dynamic model path reporting, zero-dependency SVG Pareto chart generation, and 64-bit Win32 `K32GetProcessMemoryInfo` `ctypes` signatures.

---

## 4. Security & Latency Hardening (Round 2)

| # | Vulnerability / Bottleneck | Root Cause | Hardening Fix Applied |
| :--- | :--- | :--- | :--- |
| **7** | **`Transfer-Encoding: chunked` Upload Limit Bypass (`src/app.py`)** | Checking only `Content-Length` allowed chunked HTTP streams without a `Content-Length` header (or short declared headers) to buffer beyond `max_len` inside `request.form()`. | Wrapped ASGI `receive` and `send` in `_EarlyContentLengthGuardMiddleware` to count streamed `http.request` bytes and immediately abort with `HTTP 413` (overriding FastAPI's `400` form-parse wrapper). |
| **8** | **Post-Decode Pixel Decompression Bomb Allocation (`src/app.py`)** | Checking `image_bgr.shape` *after* `cv2.imdecode()` allowed a `<100`-byte crafted PNG/JPEG/WEBP/BMP declaring e.g. `50000 x 50000` to allocate gigabytes of pixel RAM before rejection. | Added `_inspect_image_dimensions()` via stdlib `struct` (PNG `IHDR`, BMP `DIB`, JPEG `SOF0`–`SOF15`, WEBP `VP8`/`VP8L`/`VP8X`) rejecting `width * height > MAX_IMAGE_PIXELS` with `HTTP 413` **before** calling `cv2.imdecode()`. |
| **9** | **Unbounded Prometheus Cardinality & Unauthenticated `/metrics` (`src/app.py`)** | Recording arbitrary 404 scanner paths directly in `edgevision_requests_total{path=...}` enabled memory exhaustion, and `/metrics` lacked `X-API-Key` gating. | Normalized non-allowlisted paths to `"__unmatched__"` in `PrometheusMetrics.record_request()`, enforced `X-API-Key` gating on `/metrics`, and added Uvicorn `--no-server-header --limit-concurrency 32 --timeout-keep-alive 5` in `Dockerfile`. |
| **10** | **Python 4-Step Tensor Copy Overhead (`src/vision_core.py`)** | Separate `cv2.cvtColor` + `np.transpose` + `astype/scale` + `np.ascontiguousarray` steps allocated intermediate arrays on every frame. | Replaced with fused C++ SIMD `cv2.dnn.blobFromImage(padded, scalefactor=1.0 / 255.0, swapRB=True, crop=False)` (`0.0` max diff, `1.52x` faster on `640x640`). |
| **11** | **Cold-Start Spike & CPU Cache Thrashing (`src/app.py`)** | First live inference paid ORT arena/kernel warmup, and unconstrained concurrent threadpool requests could oversubscribe P/E cores. | Added FastAPI `lifespan` hook preloading and warming 3 dummy frames at startup, plus `threading.Semaphore` around `session.run()` (`EDGEVISION_MAX_CONCURRENT_INFERENCES`, default `2`). |
| **12** | **Q/DQ Node Overhead Exploration (`src/export_onnx.py`)** | `QuantFormat.QDQ` leaves explicit `QuantizeLinear`/`DequantizeLinear` boundary ops around FP32 nodes (~27.5% profiler share). | Added `--quant-format {qdq,qoperator}` (default `qdq`) supporting fused `QuantFormat.QOperator` INT8 export alongside QDQ. |

---

## 5. Production Security, Probe, Timing & Provenance Fixes (Round 3)

| # | Defect | Root Cause | Hardening Fix Applied |
| :--- | :--- | :--- | :--- |
| **13** | **Fail-Open Default Auth & Post-Spool Dependency Order (`src/app.py`)** | When `EDGEVISION_API_KEY` was unset, `verify_api_key` allowed all traffic; route-level `Depends()` ran auth/rate-limit after Starlette buffered multipart uploads, and auth ran before rate limiting. | Moved rate-limiting and fail-closed auth into `_EarlyContentLengthGuardMiddleware` pre-body: `RateLimiter` (`429`) executes first, then `EDGEVISION_API_KEY` (`401`) or explicit `EDGEVISION_ALLOW_UNAUTHENTICATED=1` opt-in (`503` fail-closed otherwise), before `receive()` reads any body bytes. |
| **14** | **Semaphore Queue Time Polluting `inference_ms` (`src/app.py`)** | `t_inf = time.perf_counter()` surrounded `with self._infer_semaphore:`, attributing concurrency wait latency to model execution. | Moved `t_inf` strictly around `self.session.run()` inside the semaphore and exposed `queue_wait_ms` separately in responses, JSON logs, and `edgevision_queue_wait_ms_total`. |
| **15** | **Combined Probe Endpoint, 500 Telemetry Gap & Weak Input Bounds (`src/app.py`, `src/vision_core.py`, `Dockerfile`)** | `/health` returned `200` without a model or warmup; unhandled 500s skipped correlation headers/metrics; `_inspect_image_dimensions() is None` fell through to `cv2.imdecode()`; `_supports_dynamic_batch` treated static `batch > 1` as dynamic; tuple `imgsz` coerced floats; `/detect` allowed `conf_thres=0.0`. | Added separate `/livez` (`200`) and `/readyz` (`503` until warmed `200`, wired to `Dockerfile` `HEALTHCHECK`), outer-middleware 500 handler emitting headers + `X-Request-ID` + counter, fail-closed `400` on unparseable image headers, strict `isinstance(x, int)` tuple `imgsz`, `isinstance(batch_dim, str) or batch_dim is None`, `conf_thres >= 0.05`, and monotonic `requestGen` guard in `demo.html`. |
| **16** | **Thread Mismatch, Unverified Calib Reuse & Partial Cache Recovery (`src/export_onnx.py`, `benchmarks/run_edge_bench.py`)** | PyTorch ran with default threads while ORT pinned `4`; benchmarks could reuse stale INT8 ONNX without checking calibration params; incomplete default `datasets/coco128` cache blocked fresh download recovery; operating-point NMS IoU (`0.70`) differed from API default (`0.45`). | Added `.manifest.json` provenance + SHA-256 verification before benchmarking, `torch.set_num_threads(ort_intra_threads)` parity, complete cleanup/re-download in `ensure_coco128_calib_dir()`, `IoU=0.45` operating-point alignment, and documented licensing in `THIRD_PARTY_NOTICES.md`. |

---

## 6. Hardening, Strict Validation & Measurement Rigor (Round 4 / Stages 1–3)

| # | Defect / Gap | Root Cause | Hardening & Rigor Fix Applied |
| :--- | :--- | :--- | :--- |
| **17** | **Aggregate Batch Pixel Exhaustion, Unbounded Rate-Limiter & Static Batch > 1 (`src/app.py`)** | Individual frames were checked against single-frame limits without an aggregate `/detect/batch` cap; `defaultdict(deque)` rate limiter grew unboundedly across unique IPs; fixed-batch `> 1` ONNX models failed only at runtime. | Added `MAX_IMAGE_PIXELS=16_777_216` single-frame and `MAX_BATCH_IMAGE_PIXELS=33_554_432` cumulative pre-decode batch pixel caps (`413`), `OrderedDict` LRU eviction (`max_keys=10_000`) on `InMemoryRateLimiter`, startup `ValueError` on static batch `> 1`, and narrowed batch fallback exception handling to `_ORT_SHAPE_ERRORS`. |
| **18** | **Lazy Autoload Warmup Bypass, Weak Demo CSP & Container Concurrency DoS (`src/app.py`, `demo.html`, `Dockerfile`)** | `_try_autoload()` loaded a session without `warmup()`, leaving `/readyz` permanently `503`; `/demo` used `'unsafe-inline'`; `--limit-concurrency 32` allowed idle TCP socket starvation; `/app/src` was writable. | Warmed lazy-loaded engines under `engine_lock`, switched `/demo` CSP to dynamically computed SHA-256 script/style hashes (`_compute_demo_csp_header()`), removed `--limit-concurrency 32`, guarded `/demo` `img.onload` with `previewGen`, set `chmod -R a-w /app/src`, and defaulted `EDGEVISION_DISABLE_DOCS=1`. |
| **19** | **Tensor Layout Assumptions, Overflow Coords & Label Hygiene (`src/vision_core.py`, `src/app.py`)** | Postprocessor assumed `(1, 84, N)` without rejecting transposed `(1, 8400, 84)` rows; non-finite class scores affected single-label `argmax`; invalid `LetterboxMeta` or float/bool `max_det` bypassed checks; Prometheus escaping missed control chars and trailing slashes. | Enforced `pred.shape[0] == 4 + len(class_names)`, `LetterboxMeta.__post_init__()` (`scale > 0`, finite dims), `isinstance(max_det, int) and not bool`, `np.where(np.isfinite(...), ..., -np.inf)` before single-label `argmax`, raw `ndarray` rejection in `preprocess_batch()`, `multi_label=False` in serving, Prometheus control-char sanitization, and pre-body `500` re-raise safety. |
| **20** | **Memory Attribution, Profiler Cold Skew, SVG Overlap & Provenance Gaps (`src/export_onnx.py`, `benchmarks/run_edge_bench.py`)** | Sequential in-process RSS deltas conflated allocator pools and `Queue.empty()` raced child processes; PyTorch reported FP16 disk size (`6.25 MB`) beside FP32 ONNX (`12.24 MB`); ORT profiler divided by `len(frames)+1`; manifests lacked `weights_sha256`/`imgsz`/calib hashes; `.git` worktree files failed SHA resolution. | Added spawned single-backend isolated Peak RSS workers using blocking `Queue.get(timeout=120)`, computed true PyTorch FP32 parameter MB (`12.02 MB`), excluded cold warmup run `0` in ORT profiler, enforced fail-closed `weights_sha256` + `imgsz` + `calib_method` + `calib_sha256` in `.manifest.json` + `.git` worktree `commondir` support, enforced `max_abs_diff <= 0.05` FP32 parity, fixed `pareto_chart.svg`, and added SQNR, 4-way ablation, stratified `val2017`, and bootstrap 95% percentile CIs. |
| **21** | **Post-Spool Admission, Slow-Loris Uploads & Excess Multipart Parts (`src/app.py`)** | Admission control ran inside route handlers after Starlette spooled multipart bodies; stalled upload chunks could pin admission slots; >8 multipart parts streamed to disk before route count validation. | Moved `asyncio.Semaphore(DEFAULT_MAX_IN_FLIGHT_REQUESTS=8)` admission into `_PreBodySecurityGuardMiddleware` prior to ASGI `receive()`, added per-request `EDGEVISION_BODY_READ_TIMEOUT_SECONDS=15.0` deadline returning `408`, and added streaming boundary/`Content-Disposition:` part counting rejecting `>1` (`/detect`) or `>8` (`/detect/batch`) parts pre-spool with `400`. |

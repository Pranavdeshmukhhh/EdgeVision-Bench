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
* **Leak-Free Evaluation (`benchmarks/run_edge_bench.py`):** Added `--disjoint-split` (default `True`) enforcing strict `[:64]` calibration vs `[64:]` held-out evaluation with runtime set-disjointness verification, dynamic model path reporting, zero-dependency SVG Pareto chart generation, and 64-bit Win32 `K32GetProcessMemoryInfo` `ctypes` signatures.

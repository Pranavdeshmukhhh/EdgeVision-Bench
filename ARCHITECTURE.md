# EdgeVision-Bench Architecture

**EdgeVision-Bench** combines a unified OpenCV pre/post-processing core (`src/vision_core.py`), an Opset-17 FP32 + Static INT8 quantization and SQNR sensitivity pipeline (`src/export_onnx.py`), a fail-closed FastAPI inference server (`src/app.py`), and a reproducible multi-backend benchmark suite (`benchmarks/run_edge_bench.py`, `benchmarks/load_test.py`).

---

## 1. System Topology

```mermaid
flowchart LR
    subgraph Offline["Offline Export, SQNR & Ablation (requirements-bench.txt)"]
        PT["YOLOv8 PyTorch Weights (.pt)"] --> EXP["src/export_onnx.py (Opset 17, Dynamic Batch)"]
        EXP --> FP32["models/<stem>_fp32.onnx"]
        FP32 --> QPP["quant_pre_process (Shape Inference)"]
        CAL["COCO128 [:64] Real Images (>=32 Calib Frames)"] --> CDR["LetterboxCalibrationDataReader"]
        QPP --> QDQ["quantize_static (Per-Channel QDQ / QOperator)"]
        CDR --> QDQ
        QDQ --> INT8["models/<stem>_int8_static.onnx + .manifest.json"]
        INT8 --> SQNR["analyze_layer_sqnr_sensitivity (qdq_loss_debug)"]
    end

    subgraph Core["Shared Vision Core (src/vision_core.py)"]
        PRE["preprocess() / preprocess_batch() — Fused SIMD blobFromImage Letterbox"]
        NMS["postprocess_per_class_nms() — cv2.dnn.NMSBoxesBatched + Layout/NaN Guards"]
    end

    subgraph Serving["Hardened FastAPI Service (requirements.txt)"]
        REQ["HTTP Client"] --> CORR["Security Headers + X-Request-ID + Request/Inference Histograms"]
        CORR --> GUARD["Pre-Body ASGI Guard: LRU RateLimit (429) -> Auth (401/503) -> Byte Cap (413)"]
        GUARD --> ADM["Admission Semaphore + Pre-Decode Pixel Caps (16.8 MP / 33.6 MP)"]
        ADM --> MODE{"EDGEVISION_MICROBATCH=1?"}
        MODE -- "0 (default)" --> SYNC["Sync /detect & /detect/batch"]
        MODE -- "1" --> BATCH["DynamicBatcher (Queue=64, B<=8, 10 ms)"]
        SYNC --> PRE
        BATCH --> PRE
        PRE --> ORT["Warmed ORT CPU Session (4 Intra Threads, Semaphore)"]
        ORT --> NMS
    end

    subgraph Eval["Reproducible Benchmarks (benchmarks/)"]
        DS["COCO128 [64:] or Stratified COCO val2017"] --> BENCH["Shuffled Multi-Backend Trials + Isolated Peak RSS + Bootstrap CI"]
        PT -. "Verified torch.float32" .-> BENCH
        FP32 -.-> BENCH
        INT8 -.-> BENCH
        BENCH --> OUT["results.md + results.json + pareto_chart.svg"]
        SERVE_LIVE["Live Uvicorn Server"] --> LOAD["benchmarks/load_test.py (C=1..16)"]
    end
```

---

## 2. Dependency Isolation

| File | Scope | Packages |
| :--- | :--- | :--- |
| `requirements.txt` | **Serving Runtime** (`Dockerfile`) | `fastapi>=0.115.6`, `uvicorn[standard]`, `onnxruntime`, `opencv-python-headless`, `numpy`, `python-multipart` |
| `requirements-dev.txt` | **CI, Type Checking, SAST & Tests** | `-r requirements.txt`, `pytest`, `pytest-cov`, `httpx`, `ruff`, `onnx`, `bandit`, `pip-audit`, `mypy` |
| `requirements-bench.txt` | **Export, Quantization & Evaluation** | `-r requirements-dev.txt`, `ultralytics`, `torch`, `torchvision`, `pyyaml` |

---

## 3. Core Architectural Invariants

### 3.1 Unified Preprocessing & Per-Class NMS (`src/vision_core.py`)
* **Single Source of Truth:** Serving and all evaluation backends invoke `preprocess()`, `preprocess_batch()`, `postprocess_per_class_nms()`, and `postprocess_batch_per_class_nms()`.
* **Input & Output Invariants:** Enforces `LetterboxMeta.__post_init__()` (`scale > 0`, finite positive integer shapes, finite pad), rejects raw NumPy arrays passed to `preprocess_batch()`, validates `isinstance(max_det, int) and not isinstance(max_det, bool)`, sanitizes non-finite class scores (`np.where(np.isfinite(...), ..., -np.inf)`) before single-label `argmax`, clamps resized dimensions via `max(1, round(...))`, executes contiguous C++ `cv2.dnn.blobFromImage(padded, scalefactor=1.0 / 255.0, swapRB=True, crop=False)`, rejects transposed prediction rows (`pred.shape[0] != 4 + len(class_names)`), filters non-finite `float32` arithmetic overflows prior to `cv2.dnn.NMSBoxesBatched()`, and defaults to `multi_label=False` in live API serving (`multi_label=True` retained for COCO `DetMetrics` recall sweeps).

### 3.2 Export, SQNR Diagnostics & Provenance (`src/export_onnx.py`)
* **Opset-17 Dynamic Batch & Per-Channel INT8:** Exports `["batch", 3, H, W]` FP32 ONNX, runs `quant_pre_process`, calibrates `QInt8` weights + `QUInt8` activations across real calibration images, excludes post-neck `/dfl/` and `/model.22/` fusion nodes, and supports both `QDQ` and `QOperator`.
* **Per-Layer SQNR Analyzer:** `analyze_layer_sqnr_sensitivity()` instruments FP32 and INT8 QDQ intermediate tensors via `onnxruntime.quantization.qdq_loss_debug`, ranking the lowest-SQNR activations (`dB`) to verify sensitive layers remain unquantized.
* **Calibration Provenance:** `<stem>_int8_static.manifest.json` fails closed if the source weights file is missing and records `model_sha256`, `fp32_sha256`, `weights`, `weights_sha256`, `imgsz`, `num_calib`, `calib_method`, `calib_sha256` (hash of sorted filenames and image bytes), `calib_files`, `per_channel`, `quant_format`, `ultralytics_version`, and `git_commit` (supporting `.git` worktree files).

### 3.3 Hardened Inference Service (`src/app.py`, `src/static/demo.html`, `Dockerfile`)
* **Pre-Body ASGI Middleware Stack:**
  1. Outer `_SecurityAndCorrelationMiddleware`: injects security headers, UUIDv4 `X-Request-ID`, normalized Prometheus request counters + `edgevision_in_flight_requests` gauge + cumulative `edgevision_request_duration_seconds` / `edgevision_inference_duration_seconds` histograms, catches pre-header unhandled exceptions as `500` (re-raising if `response_started=True`), and computes strict SHA-256 CSP hashes dynamically for `/demo`.
  2. Inner `_PreBodySecurityGuardMiddleware`: enforces LRU-bounded `InMemoryRateLimiter` (`max_keys=10_000`, dynamic `429`), constant-time `EDGEVISION_API_KEY` fail-closed auth (`401` / `503` without `EDGEVISION_ALLOW_UNAUTHENTICATED=1`), pre-multipart `asyncio.Semaphore` admission (`EDGEVISION_MAX_IN_FLIGHT_REQUESTS=8`, `503` on saturation), slow-body upload deadline (`EDGEVISION_BODY_READ_TIMEOUT_SECONDS=15.0`, `408`), pre-spool multipart part-count caps (`1` on `/detect`, `8` on `/detect/batch`, `400`), and dual `Content-Length` + chunked stream body caps (`413`) before Starlette spools multipart uploads.
* **Admission vs. ORT Execution Concurrency & Modes:** Request-level HTTP admission (`asyncio.Semaphore(8)`) gates upload parsing/decoding at the ASGI boundary before Starlette spools files, while `ONNXVisionEngine._infer_semaphore` (`threading.Semaphore`, `EDGEVISION_MAX_CONCURRENT_INFERENCES=2`) separately bounds simultaneous ORT `session.run()` execution so CPU cores are never oversubscribed. Pre-decode header inspection enforces `MAX_IMAGE_PIXELS=16_777_216` single-frame and `MAX_BATCH_IMAGE_PIXELS=33_554_432` batch pixel limits before `cv2.imdecode()`. By default (`EDGEVISION_MICROBATCH=0`), `/detect` and `/detect/batch` run as plain sync routes in Starlette's threadpool; setting `EDGEVISION_MICROBATCH=1` switches `/detect` to async `DynamicBatcher` (`asyncio.Queue(maxsize=64)`, `max_batch_size=8`, `max_wait_ms=10.0`, per-item thresholds, `503` on queue full).
* **Container Hardening:** `Dockerfile` runs non-root (`edgevision`), copies `/app/src` and sets `chmod -R a-w /app/src` (read-only), defaults `EDGEVISION_DISABLE_DOCS=1`, and probes `/readyz` (`200` only after warmup lock completes, else `503`).

### 3.4 Research Benchmark & Load Testing (`benchmarks/`)
* **`benchmarks/run_edge_bench.py`:** Validates `.manifest.json` fail-closed (`weights_sha256`, `imgsz`, `fp32_sha256`, `model_sha256`, `calib_method`, and `calib_sha256`), enforces FP32 PyTorch vs ONNX raw tensor `max_abs_diff <= 0.05`, benchmarks PyTorch FP32, ORT FP32, ORT Static INT8, and optional OpenVINO (`OpenVINOExecutionProvider` with `ORT_DISABLE_ALL` or native `openvino`) across shuffled trials with matched `4`-thread CPU budgets, measures per-backend isolated Peak RSS via blocking `Queue.get(timeout=120)` in fresh spawned processes, excludes cold warmup events from ORT profiler totals, supports stratified `--dataset val2017 --eval-images 500` with `pycocotools.COCOeval`, computes 1,000-resample paired image-level bootstrap 95% percentile CIs, and executes a 4-way quantization ablation.
* **`benchmarks/load_test.py`:** Launches a live Uvicorn worker and sweeps concurrency `C = 1, 2, 4, 8, 16` via `httpx.AsyncClient`, reporting RPS, P50/P95/P99 latency, errors, and child-process Peak RSS.

---

## 4. Repository Structure

```text
EdgeVision-Bench/
├── .github/workflows/ci.yml        # SHA-pinned Ruff, Mypy, Bandit, pip-audit, pytest (>=85% cov), Docker live smoke
├── benchmarks/
│   ├── run_edge_bench.py           # Multi-backend eval, isolated RSS, bootstrap CI, ablation & SVG generator
│   ├── load_test.py                # Live Uvicorn HTTP concurrency sweeper (C=1..16)
│   ├── generate_visual_diff.py     # Single-image FP32 vs INT8 qualitative visual comparison generator
│   ├── pareto_chart.svg            # Zero-dependency SVG Speed vs Accuracy Trade-Off chart
│   ├── visual_diff.png             # Qualitative FP32 vs INT8 detection image (coco128 000000000532.jpg)
│   ├── results.md                  # Reproducible Markdown benchmark report
│   └── results.json                # Structured benchmark telemetry
├── src/
│   ├── __init__.py
│   ├── vision_core.py              # Shared SIMD letterbox preprocess & batched per-class NMS
│   ├── export_onnx.py              # Dynamic ONNX export, INT8 calibration, SQNR sensitivity & manifest writer
│   ├── app.py                      # Hardened FastAPI service (sync & optional DynamicBatcher + Prometheus)
│   └── static/demo.html            # Self-contained SHA-256 CSP interactive /demo UI
├── tests/
│   └── test_engine.py              # Deterministic unit, security, regression, micro-batch & ORT tests
├── ARCHITECTURE.md
├── AUDIT.md
├── THIRD_PARTY_NOTICES.md
├── Dockerfile
├── LICENSE
├── pyproject.toml                  # Ruff & strict Mypy configuration
├── README.md
├── requirements.txt
├── requirements-dev.txt
└── requirements-bench.txt
```

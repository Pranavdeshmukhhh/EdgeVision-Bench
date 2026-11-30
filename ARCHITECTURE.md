# EdgeVision-Bench Architecture

**EdgeVision-Bench** is a reproducible CPU object detection benchmark and production serving service comparing **PyTorch FP32**, **ONNX Runtime FP32**, and **ONNX Runtime Static INT8 (Per-Channel QDQ)** across identical preprocessing, per-class Non-Maximum Suppression (`cv2.dnn.NMSBoxesBatched`), and calibration-disjoint **COCO128** `train2017` smoke evaluation.

---

## 1. System Topology

```mermaid
flowchart LR
    subgraph Offline["Offline Export & Calibration (requirements-bench.txt)"]
        PT["YOLOv8 PyTorch Weights (--weights *.pt)"] --> EXP["src/export_onnx.py (Opset 17, Dynamic Batch)"]
        EXP --> FP32["models/<stem>_fp32.onnx"]
        FP32 --> QPP["quant_pre_process (Shape Inference)"]
        COCO["COCO128 [:64] Real Images (>=32 Calib Frames)"] --> CDR["LetterboxCalibrationDataReader"]
        QPP --> QDQ["quantize_static (Per-Channel QDQ / QOperator)"]
        CDR --> QDQ
        QDQ --> INT8["models/<stem>_int8_static.onnx + .manifest.json"]
    end

    subgraph Core["Shared Vision Core (src/vision_core.py)"]
        PRE["preprocess() / preprocess_batch() — Fused SIMD blobFromImage Letterbox"]
        NMS["postprocess_per_class_nms() — cv2.dnn.NMSBoxesBatched + Unletterbox"]
    end

    subgraph Serving["Hardened FastAPI Service (requirements.txt)"]
        REQ["HTTP Client"] --> CORR["Security Headers + UUIDv4 X-Request-ID + 500 Net"]
        CORR --> GUARD["Pre-Body ASGI Guard: RateLimit (429) -> Fail-Closed Auth (401/503) -> Body Cap (413)"]
        GUARD --> ROUTE["Sync def /livez, /readyz, /health, /demo, /metrics, /detect, /detect/batch"]
        ROUTE --> PRE
        PRE --> SEM["Inference Semaphore + queue_wait_ms + Warmed ORT CPU Session"]
        INT8 -.-> SEM
        FP32 -.-> SEM
        SEM --> NMS
        NMS --> RESP["JSON Detections + Stage Latency Breakdown (ms)"]
    end

    subgraph Eval["Reproducible Benchmark (benchmarks/run_edge_bench.py)"]
        COCO_VAL["COCO128 [64:] train2017 Smoke Split"] --> BENCH["5x Shuffled Trials (Matched 4 Threads)"]
        PT -. "Verified torch.float32" .-> BENCH
        FP32 -.-> BENCH
        INT8 -.-> BENCH
        Core -. "Exact Parity Pre/Post" .-> BENCH
        BENCH --> REPORT["results.md + results.json + pareto_chart.svg"]
    end
```

---

## 2. Dependency Isolation

Production edge containers must not ship training frameworks. Dependencies are split into three strict tiers (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for license boundaries):

| File | Scope | Packages |
| :--- | :--- | :--- |
| `requirements.txt` | **Serving Runtime** (`Dockerfile`) | `fastapi`, `uvicorn[standard]`, `onnxruntime`, `opencv-python-headless`, `numpy`, `python-multipart` |
| `requirements-dev.txt` | **CI, Security Scans & Tests** | `-r requirements.txt`, `pytest`, `pytest-cov`, `httpx`, `ruff`, `onnx`, `bandit`, `pip-audit` |
| `requirements-bench.txt` | **Export, Quantization & Evaluation** | `-r requirements-dev.txt`, `ultralytics`, `torch`, `torchvision`, `pyyaml` |

---

## 3. Core Architectural Invariants

### 3.1 Unified Preprocessing & Per-Class NMS (`src/vision_core.py`)
* **Single Source of Truth:** Both the FastAPI serving runtime and all three benchmark backends (`PyTorch FP32`, `ONNX FP32`, `ONNX Static INT8`) invoke the exact same `preprocess()`, `preprocess_batch()`, `postprocess_per_class_nms()`, and `postprocess_batch_per_class_nms()` functions.
* **Fused SIMD Letterbox:** `preprocess()` validates strict `int` (non-`bool`, non-`float`) target dimensions, resizes proportionally with `max(1, round(...))` clamping, pads symmetrically with `(114, 114, 114)`, and executes `cv2.dnn.blobFromImage(padded, scalefactor=1.0 / 255.0, swapRB=True, crop=False)` to produce contiguous `NCHW` `float32` tensors in one C++ pass.
* **Class-Isolated Suppression (`cv2.dnn.NMSBoxesBatched`):** Naive class-agnostic NMS suppresses overlapping objects of distinct classes (e.g., `person` overlapping `bus` or `bicycle`). `postprocess_per_class_nms()` delegates directly to OpenCV's batched class-aware NMS (`cv2.dnn.NMSBoxesBatched`) after filtering non-finite `NaN`/`Inf` predictions, then unpads and clips boxes to `[0, orig_w]` and `[0, orig_h]`.

### 3.2 Dynamic Stem Naming, Calibration & Provenance (`src/export_onnx.py`)
* **Dynamic Filenames:** Output paths derive from `Path(args.weights).stem` (e.g., `--weights yolov8s.pt` produces `models/yolov8s_fp32.onnx`, `models/yolov8s_int8_static.onnx`, and `models/yolov8s_int8_static.manifest.json`).
* **Opset-17 Dynamic Batch & Static INT8:** Exports `['batch', 3, H, W]` FP32 ONNX, runs `quant_pre_process`, calibrates per-channel `QInt8` weights + `QUInt8` activations over at least `32` real images (`[:64]`), excludes sensitive post-neck `/dfl/` and `/model.22/` non-Conv fusion nodes, supports `--quant-format {qdq,qoperator}`, and recovers incomplete default `datasets/coco128` directories safely.
* **Provenance Sidecar:** Every INT8 export writes `<stem>_int8_static.manifest.json` recording `model_sha256`, `fp32_sha256`, `weights`, `num_calib`, `calib_files`, `per_channel`, `quant_format`, `ultralytics_version`, and `git_commit`.

### 3.3 Hardened Synchronous Serving (`src/app.py`, `src/static/demo.html`, `Dockerfile`)
* **Pre-Body ASGI Execution Order (`_EarlyContentLengthGuardMiddleware`):** Protected endpoints (`/detect`, `/detect/batch`, `/metrics`) run strictly in order **before** any multipart body spooling (`receive()`):
  1. **Per-IP Rate Limiter (`HTTP 429`):** Sliding-window `RateLimiter` runs first so invalid-key floods still trigger `429` + `Retry-After`.
  2. **Fail-Closed Auth (`HTTP 401` / `503`):** Enforces constant-time `X-API-Key` when `EDGEVISION_API_KEY` is set (`401`), allows unauthenticated traffic only when `EDGEVISION_ALLOW_UNAUTHENTICATED=1` is explicitly opted into without an API key, and otherwise fails closed with `HTTP 503`.
  3. **Upload & Stream Cap (`HTTP 413`):** Validates `Content-Length` (`MAX_SINGLE_CONTENT_LENGTH` / `MAX_BATCH_CONTENT_LENGTH`) and wraps ASGI `receive()`/`send()` to abort chunked streams exceeding the limit.
* **Fail-Closed Header Bomb Guard:** `_inspect_image_dimensions()` parses image headers (`PNG` `IHDR`, `BMP` `DIB`, `JPEG` `SOF*`, `WEBP` `VP8`/`VP8L`/`VP8X`) via stdlib `struct` before `cv2.imdecode()`, rejecting `None` / non-positive dimensions with `400` and `width * height > 33,554,432` pixels with `413`.
* **Synchronous Probes, Telemetry & Concurrency:**
  * `/livez` returns `200` unconditionally; `/readyz` returns `200` only after model load and 3-frame `warmup()` (`503` otherwise; used by `Dockerfile` `HEALTHCHECK`).
  * `threading.Semaphore` (`EDGEVISION_MAX_CONCURRENT_INFERENCES=2`) prevents CPU thrashing; `queue_wait_ms` is separated cleanly from pure `session.run()` `inference_ms` and tracked in Prometheus `edgevision_queue_wait_ms_total`.
  * Outer `_SecurityAndCorrelationMiddleware` injects security headers, UUIDv4 `X-Request-ID`, cardinality-capped Prometheus counters (`__unmatched__`), catches unhandled exceptions to guarantee `500` security headers + metric recording, and limits relaxed inline CSP strictly to `GET /demo` (`200`), which disables cleanly (`404`) under `EDGEVISION_DISABLE_DOCS=1`.

### 3.4 Fair CPU Benchmarking (`benchmarks/run_edge_bench.py`)
* **Matched Threading & Provenance:** Pins `torch.set_num_threads(ort_intra_threads)` (both `4` threads), validates `.manifest.json` (`SHA-256` + export args) prior to benchmarking, asserts `torch.float32`, runs warmup + `5` shuffled trials, evaluates COCO `DetMetrics` alongside exact `conf=0.25, nms_iou=0.45, IoU>=0.50` operating-point counts, and clearly documents that COCO128 `[64:]` is a calibration-disjoint `train2017` smoke subset (not unseen validation data).

---

## 4. Repository Structure

```text
EdgeVision-Bench/
├── .github/workflows/ci.yml        # Ruff + Bandit + pip-audit + pytest (>=85% cov) + Docker build
├── benchmarks/
│   ├── run_edge_bench.py           # Multi-backend COCO128 benchmark + manifest check + SVG report
│   ├── generate_visual_diff.py     # Side-by-side FP32 vs INT8 detection visual diff PNG generator
│   ├── pareto_chart.svg            # Stdlib SVG chart (FPS vs Size vs mAP@50)
│   ├── visual_diff.png             # Generated FP32 vs INT8 visual comparison
│   ├── results.md                  # Generated benchmark report with SHA-256 & git provenance
│   └── results.json                # Full machine-readable benchmark telemetry
├── src/
│   ├── __init__.py
│   ├── vision_core.py              # Shared SIMD letterbox preprocess & batched per-class NMS
│   ├── export_onnx.py              # Dynamic ONNX export, Static INT8 quantizer & manifest writer
│   ├── app.py                      # Hardened synchronous FastAPI inference service
│   └── static/demo.html            # Self-contained zero-CDN interactive /demo web UI
├── tests/
│   └── test_engine.py              # Deterministic unit, security, regression & ORT tests
├── ARCHITECTURE.md
├── AUDIT.md
├── THIRD_PARTY_NOTICES.md
├── Dockerfile
├── LICENSE
├── README.md
├── requirements.txt
├── requirements-dev.txt
└── requirements-bench.txt
```

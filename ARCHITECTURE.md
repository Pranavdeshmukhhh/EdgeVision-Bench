# EdgeVision-Bench Architecture

**EdgeVision-Bench** is a research-grade CPU object detection benchmark and hardened production serving stack comparing **PyTorch FP32**, **ONNX Runtime FP32**, and **ONNX Runtime Static INT8 (QDQ)** across identical preprocessing, per-class non-maximum suppression (NMS), and real COCO128 validation ground truth.

---

## 1. System Topology

```mermaid
flowchart LR
    subgraph Offline["Offline Export & Calibration (requirements-bench.txt)"]
        PT["YOLOv8 PyTorch Weights (--weights *.pt)"] --> EXP["src/export_onnx.py (Opset 17)"]
        EXP --> FP32["models/<stem>_fp32.onnx"]
        FP32 --> QPP["quant_pre_process (Shape Inference)"]
        COCO["COCO128 Real Images (>=32 Calib Frames)"] --> CDR["Letterbox CalibrationDataReader"]
        QPP --> QDQ["quantize_static (QDQ / QInt8)"]
        CDR --> QDQ
        QDQ --> INT8["models/<stem>_int8_static.onnx"]
    end

    subgraph Core["Shared Vision Core (src/vision_core.py)"]
        PRE["preprocess() — Letterbox 640, BGR->RGB, FP32 /255, NCHW"]
        NMS["postprocess_per_class_nms() — Class-Isolated NMS + Unletterbox"]
    end

    subgraph Serving["Hardened FastAPI Service (requirements.txt)"]
        REQ["HTTP Client"] --> SEC["Auth (X-API-Key) + Per-IP Rate Limit (60/min) + 10 MB Guard"]
        SEC --> ROUTE["Sync def /detect & /detect/batch (Worker Threadpool)"]
        ROUTE --> PRE
        PRE --> ORT["ONNX Runtime CPU InferenceSession"]
        INT8 -.-> ORT
        FP32 -.-> ORT
        ORT --> NMS
        NMS --> RESP["JSON Detections + Stage Latency Breakdown (ms)"]
    end

    subgraph Eval["Reproducible Benchmark (benchmarks/run_edge_bench.py)"]
        COCO_VAL["COCO128 Images + Ground-Truth Labels"] --> BENCH["5x Shuffled Multi-Backend Trials"]
        PT -. "Verified torch.float32" .-> BENCH
        FP32 -.-> BENCH
        INT8 -.-> BENCH
        Core -. "Exact Parity Pre/Post" .-> BENCH
        BENCH --> REPORT["benchmarks/results.md (Size, Mean/Std/P95, FPS, mAP@50, mAP@50:95)"]
    end
```

---

## 2. Dependency Isolation

Production edge containers must not ship multi-gigabyte training frameworks. Dependencies are split into three strict tiers:

| File | Scope | Packages |
| :--- | :--- | :--- |
| `requirements.txt` | **Serving Runtime** (`Dockerfile`) | `fastapi`, `uvicorn[standard]`, `onnxruntime`, `opencv-python-headless`, `numpy`, `python-multipart` |
| `requirements-dev.txt` | **CI, Linting & Unit Tests** | `-r requirements.txt`, `pytest`, `pytest-cov`, `httpx`, `ruff`, `onnx` |
| `requirements-bench.txt` | **Export, Quantization & Evaluation** | `-r requirements-dev.txt`, `ultralytics`, `torch`, `torchvision`, `pyyaml` |

---

## 3. Core Architectural Invariants

### 3.1 Unified Preprocessing & Per-Class NMS (`src/vision_core.py`)
* **Single Source of Truth:** Both the FastAPI serving runtime and all three benchmark backends (`PyTorch FP32`, `ONNX FP32`, `ONNX Static INT8`) invoke the exact same `preprocess()` and `postprocess_per_class_nms()` functions.
* **Aspect-Preserving Letterbox:** Images are resized proportionally to target `imgsz` (default `640x640`), symmetrically padded with `(114, 114, 114)`, converted `BGR -> RGB`, scaled to contiguous `float32` in `[0.0, 1.0]`, and transposed to `NCHW` `(1, 3, H, W)`. Scale ratio and `(pad_w, pad_h)` metadata are returned to invert coordinates accurately back to original image dimensions.
* **Class-Isolated Suppression:** Naive class-agnostic NMS erroneously suppresses overlapping objects of distinct classes (e.g., a `person` bounding box overlapping a `bicycle` or `skateboard`). `postprocess_per_class_nms()` applies coordinate class-offsetting (`boxes_xyxy + class_id * max_wh` / `cv2.dnn.NMSBoxesBatched`) so suppression operates strictly within each class ID before unpadding and clipping to `[0, orig_w]` and `[0, orig_h]`.

### 3.2 Dynamic Stem Naming & Static INT8 QDQ Pipeline (`src/export_onnx.py`)
* **Zero Hardcoded Filenames:** Output paths derive dynamically from `Path(args.weights).stem` (e.g., `--weights yolov8s.pt` produces `models/yolov8s_fp32.onnx` and `models/yolov8s_int8_static.onnx`).
* **Graph Preparation & Calibration:** Exports Opset 17 FP32 ONNX, validates structural integrity via `onnx.checker.check_model`, runs `onnxruntime.quantization.shape_inference.quant_pre_process`, and executes `quantize_static` in `QuantFormat.QDQ` (`QuantType.QInt8`) using a `CalibrationDataReader` fed at least 32 real `coco128` images preprocessed via `vision_core.preprocess()`.
* **Quantization Sensitivity Guard:** Detection head post-concat regression/classification projection layers that degrade box coordinate precision under coarse 8-bit scaling are preserved when beneficial while quantizing backbone/neck convolutions, transparently verified by downstream COCO `mAP@50:95` measurement.

### 3.3 Event-Loop-Safe & Hardened Serving (`src/app.py` + `Dockerfile`)
* **Threadpool Execution:** `/health`, `/detect`, and `/detect/batch` are defined as plain synchronous `def` endpoints (never `async def`) so CPU-bound OpenCV decoding and `session.run()` execute in FastAPI/Starlette's worker threadpool without stalling the asyncio event loop.
* **Sub-Stage Telemetry:** Responses separate `preprocess_ms`, `inference_ms` (pure `session.run()` wall time via `time.perf_counter()`), `postprocess_ms`, and `total_ms`.
* **Security Boundaries:**
  * **Payload Cap (`HTTP 413`):** Enforces `MAX_UPLOAD_BYTES = 10 * 1024 * 1024` per upload before decoding.
  * **Batch Cap (`HTTP 400`/`422`):** Rejects empty batches or batches exceeding `8` images on `/detect/batch`.
  * **Constant-Time API Key Auth (`HTTP 401`):** Enforces `X-API-Key` validation via `hmac.compare_digest` whenever `EDGEVISION_API_KEY` is configured in the environment.
  * **Sliding-Window Rate Limiter (`HTTP 429`):** Thread-safe in-memory per-IP limiter capping clients at `60` requests per `60` seconds.
  * **Container Hardening:** `Dockerfile` installs only `requirements.txt` and drops privileges to an unprivileged non-root system user.

### 3.4 Fair, Reproducible ML Benchmarking (`benchmarks/run_edge_bench.py`)
* **True FP32 Baseline:** Explicitly forces `model.model.float()` and asserts `next(model.model.parameters()).dtype == torch.float32` so PyTorch never silently runs half-precision or Ultralytics internal wrappers with divergent postprocessing; raw head outputs from `model.model(tensor)` are routed through `vision_core.postprocess_per_class_nms()`.
* **Bias-Resistant Timing:** Runs untimed warmup iterations followed by `5` repeated full passes over real `coco128` images with randomized/shuffled backend execution order per trial to mitigate CPU boost drift and cache bias.
* **Accuracy Accountability:** Evaluates predictions from every backend against ground-truth `coco128` YOLO labels across IoU thresholds `0.50:0.05:0.95` to report exact `mAP@50` and `mAP@50:95` alongside latency, throughput (FPS), and model disk footprint.

---

## 4. Planned Repository Structure

```text
EdgeVision-Bench/
├── .github/workflows/ci.yml   # Ubuntu 24.04 Ruff lint + Pytest coverage gate
├── benchmarks/
│   ├── run_edge_bench.py      # Multi-backend COCO128 latency & mAP evaluator
│   └── results.md             # Generated hardware metadata & benchmark results
├── src/
│   ├── __init__.py
│   ├── vision_core.py         # Shared letterbox preprocess & per-class NMS
│   ├── export_onnx.py         # Dynamic ONNX export & QDQ static INT8 quantizer
│   └── app.py                 # Hardened synchronous FastAPI inference service
├── tests/
│   └── test_engine.py         # Seeded unit, security, NMS, naming & ORT tests
├── ARCHITECTURE.md            # System design & invariants
├── Dockerfile                 # Minimal non-root serving container
├── LICENSE                    # MIT License
├── README.md                  # Documentation, 127.0.0.1 quickstart & results
├── requirements.txt           # Production serving dependencies
├── requirements-dev.txt       # Test, coverage & lint dependencies
└── requirements-bench.txt     # Offline export, quantization & benchmark deps
```

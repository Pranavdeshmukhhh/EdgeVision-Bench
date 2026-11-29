# EdgeVision-Bench

[![CI](https://github.com/Pranavdeshmukhhh/EdgeVision-Bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Pranavdeshmukhhh/EdgeVision-Bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Static_INT8_QDQ-005CED.svg)](https://onnxruntime.ai/)

**EdgeVision-Bench** is a reproducible CPU object detection benchmark and hardened production FastAPI inference service comparing **PyTorch FP32**, **ONNX Runtime FP32**, and **ONNX Runtime Static INT8 (QDQ)** across identical letterbox preprocessing, class-isolated Non-Maximum Suppression (NMS), and real **COCO128** ground-truth evaluation.

---

## Key Engineering Highlights

* **Strict Dependency Separation:** Production serving (`requirements.txt`) ships only FastAPI, Uvicorn, ONNX Runtime, headless OpenCV, NumPy, and `python-multipart` — zero multi-gigabyte training dependencies inside the container.
* **Apples-to-Apples Vision Core (`src/vision_core.py`):** One shared aspect-preserving `640x640` letterbox preprocessor (`BGR -> RGB`, `float32 / 255.0`, `NCHW`) and one shared **per-class NMS** postprocessor (`cv2.dnn.NMSBoxesBatched`) so overlapping detections of distinct classes (e.g., `person` + `bicycle`) never suppress each other.
* **Dynamic Opset-17 Export & Static INT8 QDQ (`src/export_onnx.py`):** Dynamically derives `models/<stem>_fp32.onnx` and `models/<stem>_int8_static.onnx` from `--weights`, runs `quant_pre_process`, and calibrates `QuantFormat.QDQ` (`QuantType.QInt8` weights) over `>= 32` real `coco128` frames while protecting terminal detection head coordinate/score scales.
* **Event-Loop-Safe Hardened API (`src/app.py` + `Dockerfile`):** Plain synchronous `def` endpoints (`/health`, `/detect`, `/detect/batch`) execute inside Starlette's worker threadpool, returning granular stage timings (`preprocess_ms`, pure `session.run()` `inference_ms`, `postprocess_ms`, `total_ms`) with `10 MiB` upload caps (`HTTP 413`), `33.5 MP` decompression-bomb guards, max batch size `8`, constant-time `X-API-Key` auth (`HTTP 401`), per-IP `60 req/min` rate limiting (`HTTP 429`), JSON logging, and a non-root container (`UID 10001`).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Export & Calibration (requirements-bench.txt)"]
        PT["YOLOv8 Weights (--weights *.pt)"] --> EXP["src/export_onnx.py (Opset 17)"]
        EXP --> FP32["models/<stem>_fp32.onnx"]
        FP32 --> QPP["quant_pre_process"]
        COCO["COCO128 Real Images (>=32 Frames)"] --> CDR["LetterboxCalibrationDataReader"]
        QPP --> QDQ["quantize_static (QDQ / QInt8)"]
        CDR --> QDQ
        QDQ --> INT8["models/<stem>_int8_static.onnx"]
    end

    subgraph Core["Unified Vision Core (src/vision_core.py)"]
        PRE["preprocess() — Letterbox 640, BGR->RGB, FP32 /255, NCHW"]
        NMS["postprocess_per_class_nms() — Per-Class NMS + Unletterbox"]
    end

    subgraph Serving["Hardened FastAPI Service (requirements.txt)"]
        REQ["HTTP Client"] --> SEC["X-API-Key (401) + Rate Limit 60/min (429) + 10 MB Guard (413)"]
        SEC --> ROUTE["Sync def /detect & /detect/batch (Threadpool)"]
        ROUTE --> PRE
        PRE --> ORT["ONNX Runtime CPU InferenceSession"]
        INT8 -.-> ORT
        FP32 -.-> ORT
        ORT --> NMS
        NMS --> RESP["JSON Detections + Stage Latency Breakdown (ms)"]
    end

    subgraph Bench["Reproducible Benchmark (benchmarks/run_edge_bench.py)"]
        VAL["COCO128 (128 Real Images + 929 GT Boxes)"] --> RUN["5x Shuffled Multi-Backend Trials"]
        PT -. "Verified torch.float32" .-> RUN
        FP32 -.-> RUN
        INT8 -.-> RUN
        Core -. "Exact Parity Pre/Post" .-> RUN
        RUN --> OUT["benchmarks/results.md & results.json"]
    end
```

---

## Reproducible COCO128 Benchmark Results

Evaluated over **all 128 real `coco128` images** (`126` foreground + `2` background no-object images, `929` deduplicated ground-truth instances across `71` active classes) with `10` warmup iterations and **5 repeated trials in shuffled backend order** (`640` timed inferences per backend, `seed=42`). PyTorch is explicitly verified to run in true `torch.float32` (`next(model.parameters()).dtype == torch.float32`).

### Hardware & Runtime Environment

* **OS / CPU:** `Windows 11 (10.0.26300)` — `Intel Core Ultra 5 125H` (`Intel64 Family 6 Model 170 Stepping 4`, `18` logical cores)
* **Stack:** `Python 3.12.10` | `PyTorch 2.15.0+cpu` | `ONNX Runtime 1.26.0` (`CPUExecutionProvider`) | `ONNX 1.23.2` | `OpenCV 5.1.0` | `NumPy 2.5.3`

### Multi-Backend Latency, Footprint & COCO Accuracy (`yolov8n`, `640x640`)

| Backend | Model Size (MB) | Session RSS Delta (MB) | Pure Inference Mean ± Std (ms) | Median (ms) | P95 (ms) | FPS | Speedup vs PyTorch FP32 | mAP@50 | mAP@50:95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | 6.25 | 24.78 | 51.72 ± 27.78 | 48.29 | 58.97 | 19.34 | 1.00x | 0.6107 | 0.4559 | 0.6541 | 0.5320 |
| **ONNX FP32** | 12.23 | 24.73 | 29.40 ± 17.85 | 26.38 | 36.29 | 34.01 | 1.76x | 0.6107 | 0.4559 | 0.6541 | 0.5320 |
| **ONNX Static INT8** | **3.38** | **6.63** | **26.97 ± 6.11** | **25.82** | **31.93** | **37.08** | **1.92x** | 0.5806 | 0.4234 | 0.6524 | 0.4864 |

* **Exact FP32 Parity:** `PyTorch FP32` and `ONNX FP32` produce identical `mAP@50` (`0.6107`) and `mAP@50:95` (`0.4559`) and identical `TP/FP/FN` (`464 / 186 / 465` at `conf=0.25, IoU=0.50`).
* **Static INT8 Trade-off:** `ONNX Static INT8` compresses disk size by **`3.62x`** (`12.23 MB -> 3.38 MB`), cuts session memory delta by **`3.73x`** (`24.73 MB -> 6.63 MB`), achieves **`1.92x` speedup** over PyTorch FP32 (`37.08 FPS`, `-12.01%` tighter P95 latency vs ONNX FP32), with transparent post-training quantization deltas of **`-3.01 pp`** (`-4.93%` relative) on `mAP@50` and **`-3.25 pp`** (`-7.13%` relative) on `mAP@50:95`.
* Full per-class AP tables, audit log, and raw JSON telemetry: [`benchmarks/results.md`](benchmarks/results.md) and [`benchmarks/results.json`](benchmarks/results.json).

---

## Dependency Tiers

| File | Purpose | Installed Packages |
| :--- | :--- | :--- |
| `requirements.txt` | Lean production serving (`Dockerfile`) | `fastapi`, `uvicorn[standard]`, `onnxruntime`, `opencv-python-headless`, `numpy`, `python-multipart` |
| `requirements-dev.txt` | Linting, unit/API tests & coverage (CI) | `-r requirements.txt`, `pytest`, `pytest-cov`, `httpx`, `ruff`, `onnx` |
| `requirements-bench.txt` | Export, static INT8 calibration & COCO benchmark | `-r requirements-dev.txt`, `ultralytics`, `torch`, `torchvision`, `pyyaml` |

---

## Quickstart

### 1. Setup Environment

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Install full benchmark & export stack (or requirements.txt for serving only)
pip install -r requirements-bench.txt
```

### 2. Export FP32 ONNX & Calibrate Static INT8 QDQ

Output filenames derive dynamically from the `--weights` stem (`yolov8n.pt` -> `models/yolov8n_fp32.onnx` and `models/yolov8n_int8_static.onnx`; `--weights yolov8s.pt` -> `models/yolov8s_fp32.onnx` and `models/yolov8s_int8_static.onnx`):

```bash
python -m src.export_onnx --weights yolov8n.pt --calib-dir datasets/coco128/images/train2017 --num-calib 64
```

### 3. Run the Hardened FastAPI Service (Bound to Loopback `127.0.0.1:8000`)

```bash
# Optional: enable X-API-Key header authentication
export EDGEVISION_API_KEY="replace-with-strong-secret"
export EDGEVISION_MODEL_PATH="models/yolov8n_int8_static.onnx"

uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Query endpoints:

```bash
# Health check
curl http://127.0.0.1:8000/health

# Single-image inference (returns detections + preprocess_ms, inference_ms, postprocess_ms, total_ms)
curl -X POST "http://127.0.0.1:8000/detect?conf_thres=0.25&iou_thres=0.45" \
  -H "X-API-Key: replace-with-strong-secret" \
  -F "file=@datasets/coco128/images/train2017/000000000009.jpg"

# Batch inference (up to 8 images per request)
curl -X POST "http://127.0.0.1:8000/detect/batch" \
  -H "X-API-Key: replace-with-strong-secret" \
  -F "files=@datasets/coco128/images/train2017/000000000009.jpg" \
  -F "files=@datasets/coco128/images/train2017/000000000025.jpg"
```

### 4. Run via Non-Root Docker Container

```bash
docker build -t edgevision-bench:latest .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$(pwd)/models:/app/models:ro" \
  -e EDGEVISION_API_KEY="replace-with-strong-secret" \
  edgevision-bench:latest
```

### 5. Reproduce Benchmarks & Run Tests

```bash
# Run 5-trial shuffled COCO128 benchmark (generates benchmarks/results.md & results.json)
python benchmarks/run_edge_bench.py --weights yolov8n.pt --imgsz 640 --warmup 10 --trials 5 --seed 42

# Lint & run deterministic test suite with coverage
ruff check src tests benchmarks
pytest --cov=src --cov-report=term-missing
```

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Pranavdeshmukhhh.

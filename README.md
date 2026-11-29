# EdgeVision-Bench

[![CI](https://github.com/Pranavdeshmukhhh/EdgeVision-Bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Pranavdeshmukhhh/EdgeVision-Bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Per--Channel_INT8_QDQ-005CED.svg)](https://onnxruntime.ai/)

**EdgeVision-Bench** is a reproducible CPU object detection benchmark and hardened production FastAPI inference service comparing **PyTorch FP32**, **ONNX Runtime FP32**, and **ONNX Runtime Static INT8 (Per-Channel QDQ)** across identical letterbox preprocessing, class-isolated Non-Maximum Suppression (NMS), and leak-free held-out **COCO128** ground-truth evaluation.

![EdgeVision-Bench Pareto Chart](benchmarks/pareto_chart.svg)

---

## Key Engineering Highlights

* **Strict Dependency Separation:** Production serving (`requirements.txt`) ships only FastAPI, Uvicorn, ONNX Runtime, headless OpenCV, NumPy, and `python-multipart` — zero multi-gigabyte training dependencies inside the container.
* **Apples-to-Apples Vision Core (`src/vision_core.py`):** One shared aspect-preserving `640x640` letterbox preprocessor (`BGR -> RGB`, `float32 / 255.0`, `NCHW`) and one shared **per-class NMS** postprocessor (`cv2.dnn.NMSBoxesBatched`) so overlapping detections of distinct classes (e.g., `person` + `bicycle`) never suppress each other.
* **Dynamic Opset-17 Export & Per-Channel Static INT8 QDQ (`src/export_onnx.py`):** Dynamically derives `models/<stem>_fp32.onnx` and `models/<stem>_int8_static.onnx` from `--weights`, runs `quant_pre_process`, and calibrates `QuantFormat.QDQ` with per-channel `QuantType.QInt8` weights (`--per-channel`, default `True`) over real `coco128` frames while protecting terminal detection head coordinate/score scales.
* **Zero-Leakage Disjoint Split (`benchmarks/run_edge_bench.py`):** Enforces `--disjoint-split` (default `True`), reserving strictly the first `64` sorted `coco128` images (`[:64]`) for Static INT8 calibration and evaluating strictly on the held-out last `64` images (`[64:]`) so zero calibration images leak into `mAP` metrics.
* **Event-Loop-Safe Hardened API (`src/app.py` + `Dockerfile`):** Plain synchronous `def` endpoints (`/health`, `/detect`, `/detect/batch`) execute inside Starlette's worker threadpool, returning granular stage timings (`preprocess_ms`, pure `session.run()` `inference_ms`, `postprocess_ms`, `total_ms`) with early `Content-Length` `HTTP 413` pre-checks before multipart spooling, `10 MiB` per-file upload caps, `33.5 MP` decompression-bomb guards, max batch size `8`, constant-time `X-API-Key` auth (`HTTP 401`), per-IP `60 req/min` rate limiting (`HTTP 429`), JSON logging, and a non-root container (`UID 10001`).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Export & Calibration (requirements-bench.txt)"]
        PT["YOLOv8 Weights (--weights *.pt)"] --> EXP["src/export_onnx.py (Opset 17)"]
        EXP --> FP32["models/<stem>_fp32.onnx"]
        FP32 --> QPP["quant_pre_process"]
        COCO_CAL["COCO128 Calib Split [:64] (64 Real Images)"] --> CDR["LetterboxCalibrationDataReader"]
        QPP --> QDQ["quantize_static (Per-Channel QDQ / QInt8)"]
        CDR --> QDQ
        QDQ --> INT8["models/<stem>_int8_static.onnx"]
    end

    subgraph Core["Unified Vision Core (src/vision_core.py)"]
        PRE["preprocess() — Letterbox 640, BGR->RGB, FP32 /255, NCHW"]
        NMS["postprocess_per_class_nms() — Per-Class NMS + Unletterbox"]
    end

    subgraph Serving["Hardened FastAPI Service (requirements.txt)"]
        REQ["HTTP Client"] --> SEC["Early Content-Length (413) + X-API-Key (401) + 60/min Limit (429)"]
        SEC --> ROUTE["Sync def /detect & /detect/batch (Threadpool)"]
        ROUTE --> PRE
        PRE --> ORT["ONNX Runtime CPU InferenceSession"]
        INT8 -.-> ORT
        FP32 -.-> ORT
        ORT --> NMS
        NMS --> RESP["JSON Detections + Stage Latency Breakdown (ms)"]
    end

    subgraph Bench["Disjoint Benchmark (benchmarks/run_edge_bench.py)"]
        VAL["COCO128 Held-Out Eval [64:] (64 Images / 387 GT Boxes)"] --> RUN["5x Shuffled Multi-Backend Trials"]
        PT -. "Verified torch.float32" .-> RUN
        FP32 -.-> RUN
        INT8 -.-> RUN
        Core -. "Exact Parity Pre/Post" .-> RUN
        RUN --> OUT["results.md + results.json + pareto_chart.svg"]
    end
```

---

## Reproducible COCO128 Benchmark Results (Disjoint Holdout Split)

* **Disjoint Split Protocol (`--disjoint-split`, default `True`):** Out of `128` real `coco128` images, strictly the first **`64` sorted images (`[:64]`)** are used for Static INT8 calibration and strictly the held-out last **`64` sorted images (`[64:]`)** (`63` foreground + `1` background no-object image, `387` deduplicated ground-truth boxes across `57` active COCO classes) are used for evaluation — verified at runtime with `set(calib).isdisjoint(set(eval))`.
* **Execution Protocol:** `10` untimed warmup iterations per backend followed by **5 repeated trials in shuffled backend order** (`320` timed inferences per backend, `seed=42`, `per_channel=True`). PyTorch is explicitly verified to run in true `torch.float32` (`next(model.parameters()).dtype == torch.float32`).

### Hardware & Runtime Environment

* **OS / CPU:** `Windows 11 (10.0.26300)` — `Intel Core Ultra 5 125H` (`Intel64 Family 6 Model 170 Stepping 4`, `18` logical cores)
* **Stack:** `Python 3.12.10` | `PyTorch 2.15.0+cpu` | `ONNX Runtime 1.26.0` (`CPUExecutionProvider`) | `ONNX 1.23.2` | `OpenCV 5.1.0` | `NumPy 2.5.3`

### Held-Out Multi-Backend Latency, Footprint & COCO Accuracy (`yolov8n`, `640x640`)

| Backend | Model Size (MB) | Session RSS Delta (MB) | Pure Inference Mean ± Std (ms) | Median (ms) | P95 (ms) | FPS | Speedup vs PyTorch FP32 | mAP@50 | mAP@50:95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | 6.25 | 24.76 | 56.20 ± 37.56 | 50.66 | 64.83 | 17.79 | 1.00x | 0.6096 | 0.4613 | 0.7827 | 0.5042 |
| **ONNX FP32** | 12.23 | 23.36 | 32.97 ± 33.54 | 27.77 | 33.57 | 30.33 | 1.70x | 0.6096 | 0.4613 | 0.7827 | 0.5042 |
| **ONNX Static INT8** | **3.45** | **6.66** | **31.03 ± 9.34** | **29.08** | **38.20** | **32.23** | **1.81x** | **0.6023** | **0.4573** | **0.7776** | **0.4864** |

* **Exact FP32 Parity:** `PyTorch FP32` and `ONNX FP32` match to `0.0000` on held-out `mAP@50` (`0.6096`) and `mAP@50:95` (`0.4613`), with identical `TP/FP/FN` (`202 / 76 / 185` at `conf=0.25, IoU=0.50`).
* **Per-Channel Static INT8 Gains:** Enabling per-channel `QInt8` weight quantization preserves held-out accuracy within **`-0.73 pp`** (`-1.20%` relative) on `mAP@50` and **`-0.40 pp`** (`-0.87%` relative) on `mAP@50:95` while shrinking disk size by **`3.54x`** (`12.23 MB -> 3.45 MB`), reducing session RSS delta by **`3.51x`** (`23.36 MB -> 6.66 MB`), and achieving **`1.81x` speedup** over PyTorch FP32 (`32.23 FPS`).
* Full benchmark report, machine-readable telemetry, and repository bug audit: [`benchmarks/results.md`](benchmarks/results.md), [`benchmarks/results.json`](benchmarks/results.json), [`benchmarks/pareto_chart.svg`](benchmarks/pareto_chart.svg), and [`AUDIT.md`](AUDIT.md).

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

### 2. Export FP32 ONNX & Calibrate Per-Channel Static INT8 QDQ

Output filenames derive dynamically from the `--weights` stem (`yolov8n.pt` -> `models/yolov8n_fp32.onnx` and `models/yolov8n_int8_static.onnx`; `--weights yolov8s.pt` -> `models/yolov8s_fp32.onnx` and `models/yolov8s_int8_static.onnx`):

```bash
python -m src.export_onnx --weights yolov8n.pt --calib-dir datasets/coco128/images/train2017 --num-calib 64 --per-channel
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

### 5. Reproduce Disjoint Benchmarks & Run Tests

```bash
# Run 5-trial shuffled benchmark on held-out [64:] split (saves results.md, results.json & pareto_chart.svg)
python benchmarks/run_edge_bench.py --weights yolov8n.pt --imgsz 640 --warmup 10 --trials 5 --seed 42 --disjoint-split

# Lint & run deterministic test suite with coverage
ruff check src tests benchmarks
pytest --cov=src --cov-report=term-missing
```

---

## Documentation & Audit Trail

* **Architecture & Invariants:** [`ARCHITECTURE.md`](ARCHITECTURE.md)
* **Bug & Security Audit:** [`AUDIT.md`](AUDIT.md)
* **Full Benchmark Report:** [`benchmarks/results.md`](benchmarks/results.md)

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Pranavdeshmukhhh.

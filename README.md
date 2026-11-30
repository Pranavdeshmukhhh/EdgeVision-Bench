# EdgeVision-Bench

[![CI](https://github.com/Pranavdeshmukhhh/EdgeVision-Bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Pranavdeshmukhhh/EdgeVision-Bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Dynamic_Batch_INT8_QDQ-005CED.svg)](https://onnxruntime.ai/)

**EdgeVision-Bench** is a reproducible CPU object detection benchmark and hardened production FastAPI inference service comparing **PyTorch FP32**, **ONNX Runtime FP32**, and **ONNX Runtime Static INT8 (Per-Channel QDQ)** across identical letterbox preprocessing, class-isolated Non-Maximum Suppression (NMS), and leak-free held-out **COCO128** ground-truth evaluation.

![Side-by-Side ONNX FP32 vs Static INT8 Detection Proof](benchmarks/visual_diff.png)
*Held-out COCO128 `[64:]` detection proof rendered through `src.vision_core`: `ONNX Static INT8` shrinks footprint **3.52x** (`12.24 MB -> 3.48 MB`) while preserving clean detections at lower CPU latency.*

![EdgeVision-Bench Pareto Chart](benchmarks/pareto_chart.svg)
*Multi-backend Pareto frontier across pure inference FPS, disk footprint (MB), and held-out COCO128 `mAP@50` (`[64:]`, zero calibration leakage).*

---

## Key Engineering Highlights

* **Strict Dependency Separation:** Production serving (`requirements.txt`) ships only FastAPI, Uvicorn, ONNX Runtime, headless OpenCV, NumPy, and `python-multipart` — zero multi-gigabyte training dependencies inside the container.
* **True Dynamic Batching, QDQ/QOperator & ORT CPU Tuning (`src/export_onnx.py`, `src/app.py`):** Exports Opset-17 graphs with a symbolic batch axis (`["batch", 3, 640, 640]`) and `--quant-format {qdq,qoperator}`, stacks `/detect/batch` frames into a single `session.run()` call (with automatic per-image fallback for static-batch graphs), preloads and warms 3 dummy frames at startup (`lifespan`), guards `session.run()` with `EDGEVISION_MAX_CONCURRENT_INFERENCES` (default `2`), and tunes `ort.SessionOptions()` (`EDGEVISION_INTRA_THREADS=4`, `inter_op_num_threads=1`, `ORT_SEQUENTIAL`, memory pattern + CPU arena reuse).
* **Fused SIMD Vision Core (`src/vision_core.py`):** Shared aspect-preserving `640x640` letterbox preprocessor using fused C++ SIMD `cv2.dnn.blobFromImage(..., swapRB=True, crop=False)` (`3.006 ms/image` on real COCO128) and **per-class NMS** postprocessor (`cv2.dnn.NMSBoxesBatched`) for single and batched `(B, 4+nc, anchors)` outputs so overlapping detections of distinct classes never suppress each other.
* **Zero-Leakage Disjoint Split (`benchmarks/run_edge_bench.py`):** Enforces `--disjoint-split` (default `True`), reserving strictly the first `64` sorted `coco128` images (`[:64]`) for per-channel Static INT8 calibration and evaluating strictly on the held-out last `64` images (`[64:]`).
* **Fortress API & Observability (`src/app.py` + `Dockerfile`):**
  * Plain synchronous `def` routes (`/health`, `/metrics`, `/detect`, `/detect/batch`) executing in Starlette's worker threadpool, served in Docker with `--no-server-header --limit-concurrency 32 --timeout-keep-alive 5`.
  * Dual `Content-Length` + streaming `Transfer-Encoding: chunked` ASGI `HTTP 413` guard (`10 MiB` per-file cap), pre-decode `struct` image header parser rejecting `> 33.5 MP` bombs (`PNG`/`BMP`/`JPEG`/`WEBP`) **before** `cv2.imdecode()`, magic-byte validation (`HTTP 415`), filename traversal/control-char sanitization, and `8`-image batch cap.
  * Constant-time `X-API-Key` auth (`HTTP 401`) on inference routes **and** `/metrics`, pluggable `RateLimiter` `Protocol` (`InMemoryRateLimiter` `60 req/min` -> `HTTP 429`), `EDGEVISION_DISABLE_DOCS=1` lock (disables `/demo`, `/docs`, `/redoc`, `/openapi.json`), strict security headers (`nosniff`, `DENY`, `no-store`, `default-src 'none'` on all API routes with self-contained CSP scoped strictly to `/demo`), UUIDv4 `X-Request-ID` correlation in headers + JSON logs, and cardinality-bounded Prometheus `/metrics` (`__unmatched__` path collapsing).
  * Automated CI security gates: `ruff`, `bandit -r src`, `pip-audit -r requirements.txt`, `pytest --cov`, and `docker build`.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Export & Calibration (requirements-bench.txt)"]
        PT["YOLOv8 Weights (--weights *.pt)"] --> EXP["src/export_onnx.py (Opset 17, Dynamic Batch)"]
        EXP --> FP32["models/<stem>_fp32.onnx"]
        FP32 --> QPP["quant_pre_process"]
        COCO_CAL["COCO128 Calib Split [:64] (64 Real Images)"] --> CDR["LetterboxCalibrationDataReader"]
        QPP --> QDQ["quantize_static (Per-Channel QDQ / QInt8)"]
        CDR --> QDQ
        QDQ --> INT8["models/<stem>_int8_static.onnx"]
    end

    subgraph Core["Unified Vision Core (src/vision_core.py)"]
        PRE["preprocess() / preprocess_batch() — Letterbox 640, NCHW"]
        NMS["postprocess_per_class_nms() / postprocess_batch_per_class_nms()"]
    end

    subgraph Serving["Hardened FastAPI Service (requirements.txt)"]
        REQ["HTTP Client"] --> MW["Security Headers + X-Request-ID + Early 413 Guard"]
        MW --> SEC["X-API-Key (401) + RateLimiter (429) + Magic Bytes (415)"]
        SEC --> ROUTE["Sync def /detect, /detect/batch, /metrics (Threadpool)"]
        ROUTE --> PRE
        PRE --> ORT["ORT CPU Session (4 Intra Threads, Sequential, Arena)"]
        INT8 -.-> ORT
        FP32 -.-> ORT
        ORT --> NMS
        NMS --> RESP["JSON Detections + Stage Latency Breakdown (ms)"]
    end

    subgraph Bench["Disjoint Benchmark (benchmarks/run_edge_bench.py)"]
        VAL["COCO128 Held-Out Eval [64:] (64 Images / 387 GT Boxes)"] --> RUN["5x Shuffled Trials + Batching + Thread Sweep + ORT Profiler"]
        PT -. "Verified torch.float32" .-> RUN
        FP32 -.-> RUN
        INT8 -.-> RUN
        Core -. "Exact Parity Pre/Post" .-> RUN
        RUN --> OUT["results.md + results.json + pareto_chart.svg"]
    end
```

---

## Reproducible COCO128 Benchmark Results (Disjoint Holdout Split + Tuned ORT)

* **Disjoint Split Protocol (`--disjoint-split`, default `True`):** Strictly the first **`64` sorted `coco128` images (`[:64]`)** calibrate Static INT8 and strictly the held-out last **`64` images (`[64:]`)** (`63` foreground + `1` background no-object image, `387` deduplicated ground-truth boxes across `57` active COCO classes) are evaluated — verified with `set(calib).isdisjoint(set(eval))`.
* **ORT Session Configuration:** `intra_op_num_threads=4`, `inter_op_num_threads=1`, `ORT_SEQUENTIAL`, `enable_mem_pattern=True`, `enable_cpu_mem_arena=True`.
* **Execution Protocol:** `10` untimed warmup iterations per backend followed by **5 repeated trials in shuffled backend order** (`320` timed inferences per backend, `seed=42`, `per_channel=True`). PyTorch is explicitly verified to run in true `torch.float32` (`next(model.parameters()).dtype == torch.float32`).

### Hardware & Runtime Environment

* **OS / CPU:** `Windows 11 (10.0.26300)` — `Intel Core Ultra 5 125H` (`Intel64 Family 6 Model 170 Stepping 4`, `18` logical cores)
* **Stack:** `Python 3.12.10` | `PyTorch 2.15.0+cpu` | `ONNX Runtime 1.26.0` (`CPUExecutionProvider`) | `ONNX 1.23.2` | `OpenCV 5.1.0` | `NumPy 2.5.3`

### Held-Out Multi-Backend Latency, Footprint & COCO Accuracy (`yolov8n`, `640x640`)

| Backend | Model Size (MB) | Session RSS Delta (MB) | Pure Inference Mean ± Std (ms) | Median (ms) | P95 (ms) | FPS | Speedup vs PyTorch FP32 | mAP@50 | mAP@50:95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | 6.25 | 24.81 | 52.57 ± 24.24 | 47.21 | 73.61 | 19.02 | 1.00x | 0.6096 | 0.4613 | 0.7827 | 0.5042 |
| **ONNX FP32** | 12.24 | 24.83 | 33.80 ± 4.16 | 32.99 | 39.09 | 29.59 | 1.56x | 0.6096 | 0.4613 | 0.7827 | 0.5042 |
| **ONNX Static INT8** | **3.48** | **4.17** | **27.10 ± 3.71** | **26.06** | **35.07** | **36.91** | **1.94x** | **0.6049** | **0.4599** | **0.7798** | **0.4945** |

* **Exact FP32 Parity:** `PyTorch FP32` and `ONNX FP32` match to `0.0000` on held-out `mAP@50` (`0.6096`) and `mAP@50:95` (`0.4613`), with identical `TP/FP/FN` (`202 / 76 / 185` at `conf=0.25, IoU=0.50`).
* **Tuned Static INT8 Gains:** `ONNX Static INT8` achieves **`36.91 FPS`** (**`1.94x` faster** than PyTorch FP32 and **`1.25x` faster** than ONNX FP32, cutting mean latency by `-19.82%`), compresses disk size by **`3.52x`** (`12.24 MB -> 3.48 MB`), cuts session RSS delta by **`5.95x`** (`24.83 MB -> 4.17 MB`), and retains accuracy within **`-0.47 pp`** (`mAP@50`) and **`-0.14 pp`** (`mAP@50:95`).

### Dynamic Batching, Thread Sweep & Operator Profiler Highlights

* **Dynamic Batching (`ONNX Static INT8`):** `batch=1`: `26.40 ms` (`37.87 FPS`) | `batch=4`: `114.08 ms` (`35.06 FPS`, `28.52 ms/img`) | `batch=8`: `267.11 ms` (`29.95 FPS`, `33.39 ms/img`).
* **Intra-Op Thread Sweep (`ONNX Static INT8`):** `1` thread: `60.09 ms` (`P95 70.01 ms`, `16.64 FPS`) | `2` threads: `33.89 ms` (`P95 35.89 ms`, `29.50 FPS`) | **`4` threads (optimal)**: **`26.17 ms` (`P95 28.33 ms`, `38.21 FPS`)** | `8` threads: `26.63 ms` (`P95 32.35 ms`, `37.56 FPS`).
* **Top 5 Slowest ONNX Operators (5-Frame `enable_profiling=True`):** `QLinearConv` (`30.55%`), `DequantizeLinear` (`20.07%`), `Mul` (`8.15%`), `Softmax` (`8.00%`), `QuantizeLinear` (`7.88%`).
* Full benchmark report, JSON telemetry, and repository bug audit: [`benchmarks/results.md`](benchmarks/results.md), [`benchmarks/results.json`](benchmarks/results.json), [`benchmarks/pareto_chart.svg`](benchmarks/pareto_chart.svg), and [`AUDIT.md`](AUDIT.md).

---

## Dependency Tiers

| File | Purpose | Installed Packages |
| :--- | :--- | :--- |
| `requirements.txt` | Lean production serving (`Dockerfile`) | `fastapi`, `uvicorn[standard]`, `onnxruntime`, `opencv-python-headless`, `numpy`, `python-multipart` |
| `requirements-dev.txt` | Linting, security scans, tests & coverage (CI) | `-r requirements.txt`, `pytest`, `pytest-cov`, `httpx`, `ruff`, `onnx`, `bandit`, `pip-audit` |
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

### 2. Export Dynamic-Batch FP32 ONNX & Calibrate Per-Channel Static INT8 QDQ

Output filenames derive dynamically from the `--weights` stem (`yolov8n.pt` -> `models/yolov8n_fp32.onnx` and `models/yolov8n_int8_static.onnx`; `--weights yolov8s.pt` -> `models/yolov8s_fp32.onnx` and `models/yolov8s_int8_static.onnx`):

```bash
python -m src.export_onnx --weights yolov8n.pt --calib-dir datasets/coco128/images/train2017 --num-calib 64 --per-channel --dynamic
```

### 3. Run the Interactive Demo & Hardened FastAPI Service (Bound to Loopback `127.0.0.1:8000`)

Launch locally and open the single-file zero-CDN web demo at [http://127.0.0.1:8000/demo](http://127.0.0.1:8000/demo) (drag-and-drop image upload, live `conf_thres` / `iou_thres` sliders, optional `X-API-Key`, HTML5 `<canvas>` overlay, and live segmented `preprocess_ms` / `inference_ms` / `postprocess_ms` bar):

```bash
export EDGEVISION_MODEL_PATH="models/yolov8n_int8_static.onnx"
export EDGEVISION_INTRA_THREADS="4"
export EDGEVISION_MAX_CONCURRENT_INFERENCES="2"

uvicorn src.app:app --host 127.0.0.1 --port 8000
```

In production API-only deployments, set `EDGEVISION_API_KEY="<strong-secret>"` and `EDGEVISION_DISABLE_DOCS="1"` to lock down `/demo`, `/docs`, `/redoc`, and `/openapi.json` (`404`) while keeping `/detect`, `/detect/batch`, and `/metrics` enforcing strict `default-src 'none'` CSP.

<details>
<summary>API Request Examples (<code>curl</code>)</summary>

```bash
# Health check & authenticated Prometheus text metrics
curl http://127.0.0.1:8000/health
curl -H "X-API-Key: replace-with-strong-secret" http://127.0.0.1:8000/metrics

# Single-image inference (validates JPEG/PNG/WEBP/BMP magic bytes; returns X-Request-ID & stage timings)
curl -X POST "http://127.0.0.1:8000/detect?conf_thres=0.25&iou_thres=0.45" \
  -H "X-API-Key: replace-with-strong-secret" \
  -F "file=@datasets/coco128/images/train2017/000000000532.jpg"

# True dynamic-batch inference (up to 8 images stacked into one session.run() call)
curl -X POST "http://127.0.0.1:8000/detect/batch" \
  -H "X-API-Key: replace-with-strong-secret" \
  -F "files=@datasets/coco128/images/train2017/000000000532.jpg" \
  -F "files=@datasets/coco128/images/train2017/000000000605.jpg"
```

</details>

### 4. Deploy via Docker / Hugging Face Spaces

Build and run the non-root container locally (`http://127.0.0.1:8000/demo` or API-only with `EDGEVISION_DISABLE_DOCS=1`):

```bash
docker build -t edgevision-bench:latest .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$(pwd)/models:/app/models:ro" \
  -e EDGEVISION_API_KEY="replace-with-strong-secret" \
  -e EDGEVISION_DISABLE_DOCS="1" \
  edgevision-bench:latest
```

> **Hugging Face Spaces / Cloud Docker Note:** Push this repo as a Docker Space with `app_port: 8000` (leave `EDGEVISION_DISABLE_DOCS` unset to expose `/demo`), bake `models/yolov8n_int8_static.onnx` into `/app/models/` or mount a volume, and set `EDGEVISION_API_KEY` as a Space Secret when restricting access.

### 5. Reproduce Benchmarks, Visual Proof, Security Scans & Tests

```bash
# Run 5-trial shuffled disjoint benchmark + batching + thread sweep + ORT profiler
python benchmarks/run_edge_bench.py --weights yolov8n.pt --imgsz 640 --warmup 10 --trials 5 --seed 42 --disjoint-split

# Regenerate side-by-side held-out FP32 vs Static INT8 detection proof
python benchmarks/generate_visual_diff.py

# Lint, security checks, and deterministic test suite with coverage
ruff check src tests benchmarks
bandit -r src
pip-audit -r requirements.txt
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

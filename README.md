# EdgeVision-Bench

[![CI](https://github.com/Pranavdeshmukhhh/EdgeVision-Bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Pranavdeshmukhhh/EdgeVision-Bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Dynamic_Batch_INT8_QDQ-005CED.svg)](https://onnxruntime.ai/)

**EdgeVision-Bench** is a reproducible CPU object detection benchmark and hardened FastAPI inference service comparing **PyTorch FP32**, **ONNX Runtime FP32**, and **ONNX Runtime Static INT8 (Per-Channel QDQ)** across shared letterbox preprocessing, class-isolated Non-Maximum Suppression (`cv2.dnn.NMSBoxesBatched`), and a calibration-disjoint **COCO128** `train2017` smoke evaluation split.

![Side-by-Side ONNX FP32 vs Static INT8 Detection Proof](benchmarks/visual_diff.png)
*COCO128 `[64:]` detection comparison (`000000000532.jpg`) rendered through `src.vision_core`: `ONNX Static INT8` compresses disk size **3.52x** (`12.24 MB -> 3.48 MB`) and cuts single-image median latency (`31.7 ms -> 26.2 ms`).*

![EdgeVision-Bench Pareto Chart](benchmarks/pareto_chart.svg)
*Multi-backend comparison across pure inference FPS, disk footprint (MB), and COCO128 `[64:]` `mAP@50` (matched `4`-thread CPU budget).*

---

## Key Engineering Highlights

* **Strict Dependency Separation:** Production serving (`requirements.txt`) ships only FastAPI, Uvicorn, ONNX Runtime, headless OpenCV, NumPy, and `python-multipart` — zero training libraries inside the serving container (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for Ultralytics AGPL-3.0 & COCO CC BY 4.0 license boundaries).
* **Dynamic Batching, Provenance Manifest & ORT CPU Tuning (`src/export_onnx.py`, `src/app.py`):** Exports Opset-17 graphs with a symbolic batch axis (`["batch", 3, 640, 640]`), `--quant-format {qdq,qoperator}`, and a `.manifest.json` provenance sidecar (`model_sha256`, `calib_files`, `git_commit`, `per_channel`); stacks `/detect/batch` frames into one `session.run()` call (falling back per image for static-batch models), warms 3 dummy frames at startup (`lifespan`), separates semaphore `queue_wait_ms` from pure `session.run()` `inference_ms` (`EDGEVISION_MAX_CONCURRENT_INFERENCES=2`), and tunes `ort.SessionOptions()` (`EDGEVISION_INTRA_THREADS=4`, `inter_op_num_threads=1`, `ORT_SEQUENTIAL`, memory pattern + CPU arena reuse).
* **Fused SIMD Vision Core (`src/vision_core.py`):** Shared `640x640` letterbox preprocessor using `cv2.dnn.blobFromImage(..., swapRB=True, crop=False)` (`2.806 ms/image`) and **per-class NMS** (`cv2.dnn.NMSBoxesBatched`) so overlapping detections of distinct classes never suppress each other.
* **Calibration-Disjoint COCO128 Split (`benchmarks/run_edge_bench.py`):** Reserves strictly the first `64` sorted `coco128` `train2017` images (`[:64]`) for per-channel Static INT8 calibration (`63` Conv weight scale tensors verified 1D multi-element) and evaluates on the disjoint last `64` images (`[64:]`). Note: COCO128 is a small `train2017` smoke subset (not unseen test/validation data) because pretrained COCO weights were trained on `train2017`.
* **API Security, Probes & Observability (`src/app.py` + `Dockerfile`):**
  * Plain synchronous `def` routes (`/livez`, `/readyz`, `/health`, `/demo`, `/metrics`, `/detect`, `/detect/batch`) running in Starlette's worker threadpool; rejects ONNX models with fixed static batch `> 1` at startup load; Docker runs non-root with `--no-server-header --limit-concurrency 32 --timeout-keep-alive 5` and probes `GET /readyz` (`200` only after model load and warmup, else `503`).
  * **Pre-body ASGI middleware execution order:** Protected routes (`/detect`, `/detect/batch`, `/metrics`) run `OrderedDict` LRU-bounded `RateLimiter` (`max_keys=10_000`, `HTTP 429` before auth so bad-key floods are throttled) and **fail-closed authentication** (`EDGEVISION_API_KEY` -> `401`, or explicit `EDGEVISION_ALLOW_UNAUTHENTICATED=1` opt-in for local dev; otherwise `HTTP 503`) **before** any request body bytes are read (`receive()`).
  * Dual `Content-Length` + streaming `Transfer-Encoding: chunked` `HTTP 413` body guard (`10 MiB` per file), fail-closed pre-decode `struct` header parser (rejects unparseable headers with `400`, single-frame `> 33.5 MP` bombs with `413`, and `/detect/batch` cumulative `> 67.1 MP` aggregate batch pixel budgets with `413` before `cv2.imdecode()`), magic-byte validation (`415`), filename sanitization, `conf_thres >= 0.05` lower bound, unhandled-`500` security header + metric guarantee, scoped CSP strictly on `GET /demo` (`EDGEVISION_DISABLE_DOCS=1` returns `404`), UUIDv4 `X-Request-ID`, and bounded-cardinality Prometheus `/metrics` (`__unmatched__`).
  * Automated CI gates: `ruff`, `bandit -r src`, `pip-audit -r requirements.txt`, `pytest --cov=src --cov-fail-under=85`, and `docker build`.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Export & Calibration (requirements-bench.txt)"]
        PT["YOLOv8 Weights (--weights *.pt)"] --> EXP["src/export_onnx.py (Opset 17, Dynamic Batch)"]
        EXP --> FP32["models/<stem>_fp32.onnx"]
        FP32 --> QPP["quant_pre_process"]
        COCO_CAL["COCO128 [:64] (64 Real Images)"] --> CDR["LetterboxCalibrationDataReader"]
        QPP --> QDQ["quantize_static (Per-Channel QDQ / QOperator)"]
        CDR --> QDQ
        QDQ --> INT8["models/<stem>_int8_static.onnx + .manifest.json"]
    end

    subgraph Core["Unified Vision Core (src/vision_core.py)"]
        PRE["preprocess() / preprocess_batch() — SIMD blobFromImage Letterbox"]
        NMS["postprocess_per_class_nms() — cv2.dnn.NMSBoxesBatched"]
    end

    subgraph Serving["Hardened FastAPI Service (requirements.txt)"]
        REQ["HTTP Client"] --> CORR["Security Headers + X-Request-ID + 500 Net"]
        CORR --> GUARD["Pre-Body ASGI Guard: RateLimit (429) -> Auth (401/503) -> 413 Cap"]
        GUARD --> ROUTE["Sync def /livez, /readyz, /metrics, /detect, /detect/batch"]
        ROUTE --> PRE
        PRE --> ORT["Semaphore (queue_wait_ms) + Warmed ORT CPU Session (4 Threads)"]
        INT8 -.-> ORT
        FP32 -.-> ORT
        ORT --> NMS
        NMS --> RESP["JSON Detections + Stage Latency Breakdown (ms)"]
    end

    subgraph Bench["Calibration-Disjoint Benchmark (benchmarks/run_edge_bench.py)"]
        VAL["COCO128 [64:] train2017 Smoke Split (64 Images / 387 GT Boxes)"] --> RUN["5x Shuffled Trials (Matched 4 Threads)"]
        PT -. "Verified torch.float32" .-> RUN
        FP32 -.-> RUN
        INT8 -.-> RUN
        Core -. "Exact Parity Pre/Post" .-> RUN
        RUN --> OUT["results.md + results.json + pareto_chart.svg"]
    end
```

---

## Reproducible COCO128 Benchmark Results (Calibration-Disjoint Smoke Split, 4 CPU Threads)

* **Split & Honesty Note (`--disjoint-split`, default `True`):** Strictly the first **`64` sorted `coco128` `train2017` images (`[:64]`)** calibrate Static INT8 and strictly the remaining **`64` images (`[64:]`)** (`63` foreground + `1` background no-object image, `387` deduplicated ground-truth boxes across `57` active COCO classes) are evaluated (`set(calib).isdisjoint(set(eval))`). Because `coco128` is sampled from COCO `train2017`, these accuracy numbers reflect calibration-disjoint smoke parity on `train2017` rather than generalization on an unseen test split.
* **Matched Threading & Session Config:** Both `PyTorch` (`torch.set_num_threads(4)`) and `ONNX Runtime` (`intra_op_num_threads=4`, `inter_op_num_threads=1`, `ORT_SEQUENTIAL`, memory pattern + CPU arena reuse) run on an identical `4`-thread budget, verified against `models/yolov8n_int8_static.manifest.json`.
* **Execution Protocol:** `10` untimed warmup iterations per backend followed by **5 repeated trials in shuffled backend order** (`320` timed inferences per backend, `seed=42`, `per_channel=True`). PyTorch is verified in true `torch.float32`.

### Hardware & Runtime Environment

* **OS / CPU:** `Windows 11 (10.0.26300)` — `Intel Core Ultra 5 125H` (`Intel64 Family 6 Model 170 Stepping 4`, `18` logical cores)
* **Stack:** `Python 3.12.10` | `PyTorch 2.15.0+cpu` | `ONNX Runtime 1.26.0` (`CPUExecutionProvider`) | `ONNX 1.23.2` | `OpenCV 5.1.0` | `NumPy 2.5.3`

### Multi-Backend Latency, Footprint & COCO Accuracy (`yolov8n`, `640x640`, `4` Threads)

| Backend | Model Size (MB) | Session RSS Delta (MB) | Pure Inference Mean ± Std (ms) | Median (ms) | P95 (ms) | FPS | Speedup vs PyTorch FP32 | mAP@50 | mAP@50:95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | 6.25 | 24.18 | 52.15 ± 8.33 | 50.80 | 67.21 | 19.18 | 1.00x | 0.6096 | 0.4613 | 0.7827 | 0.5042 |
| **ONNX FP32** | 12.24 | 24.16 | 32.75 ± 3.08 | 32.13 | 40.17 | 30.53 | 1.59x | 0.6096 | 0.4613 | 0.7827 | 0.5042 |
| **ONNX Static INT8** | **3.48** | **4.07** | **25.82 ± 2.19** | **25.43** | **29.96** | **38.72** | **2.02x** | **0.6049** | **0.4599** | **0.7798** | **0.4945** |

* **FP32 Numerical Parity:** `PyTorch FP32` and `ONNX FP32` match within `max_abs_diff = 7.507e-03` (`mean_abs_diff = 1.798e-06` across raw output tensors), yielding identical `mAP@50` (`0.6096`), `mAP@50:95` (`0.4613`), and `TP/FP/FN` (`202 / 57 / 185` at the API operating point `conf=0.25, nms_iou=0.45, GT IoU>=0.50`).
* **Tuned Static INT8 Results:** `ONNX Static INT8` reaches **`38.72 FPS`** (**`2.02x` faster** than PyTorch FP32 and **`1.27x` faster** than ONNX FP32, cutting mean latency by `-21.16%`), compresses disk size by **`3.52x`** (`12.24 MB -> 3.48 MB`), lowers session RSS delta by **`5.94x`** (`24.16 MB -> 4.07 MB`), and preserves accuracy within **`-0.47 pp`** (`mAP@50`) and **`-0.14 pp`** (`mAP@50:95`).

### Dynamic Batching, Thread Sweep & Operator Profiler Highlights

* **Dynamic Batching Finding (`ONNX Static INT8`):** On this CPU, **`batch=1` (`29.04 ms`, `34.43 FPS`, `29.04 ms/img`) beat both `batch=4` (`137.97 ms`, `28.99 FPS`, `34.49 ms/img`) and `batch=8` (`248.31 ms`, `32.22 FPS`, `31.04 ms/img`)** on per-image latency and effective FPS because larger activation tensors overflow L2/L3 cache bandwidth. Prefer `batch=1` single-stream execution for latency-critical CPU deployments unless GPU/accelerator batching is added.
* **Intra-Op Thread Sweep (`ONNX Static INT8`):** `1` thread: `52.54 ms` (`P95 58.51 ms`, `19.03 FPS`) | `2` threads: `34.40 ms` (`P95 38.56 ms`, `29.07 FPS`) | **`4` threads (optimal P95/FPS)**: **`24.87 ms` (`P95 26.51 ms`, `40.21 FPS`)** | `8` threads: `25.21 ms` (`P95 28.52 ms`, `39.67 FPS`).
* **Top 5 Slowest ONNX Operators (5-Frame `enable_profiling=True`):** `QLinearConv` (`34.49%`), `DequantizeLinear` (`18.75%`), `Softmax` (`7.87%`), `Mul` (`7.75%`), `QuantizeLinear` (`7.47%`).
* Full benchmark report, JSON telemetry, and audit trail: [`benchmarks/results.md`](benchmarks/results.md), [`benchmarks/results.json`](benchmarks/results.json), [`benchmarks/pareto_chart.svg`](benchmarks/pareto_chart.svg), [`AUDIT.md`](AUDIT.md), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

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

### 2. Export Dynamic-Batch FP32 ONNX, Calibrate Static INT8 QDQ & Write Manifest

Output files derive from the `--weights` stem (`yolov8n.pt` -> `models/yolov8n_fp32.onnx`, `models/yolov8n_int8_static.onnx`, and `models/yolov8n_int8_static.manifest.json`):

```bash
python -m src.export_onnx --weights yolov8n.pt --calib-dir datasets/coco128/images/train2017 --num-calib 64 --per-channel --dynamic
```

### 3. Run the Interactive Demo & Hardened FastAPI Service (`127.0.0.1:8000`)

Authentication is **fail-closed by default**: either set `EDGEVISION_API_KEY` (required in production) or explicitly opt into local unauthenticated access with `EDGEVISION_ALLOW_UNAUTHENTICATED=1`. Without either variable, `/detect`, `/detect/batch`, and `/metrics` return `HTTP 503` pre-body, while `/livez` returns `200` and `/demo` remains accessible at [http://127.0.0.1:8000/demo](http://127.0.0.1:8000/demo).

```bash
export EDGEVISION_API_KEY="replace-with-strong-secret"
# Or for local unauthenticated exploration of /demo only:
# export EDGEVISION_ALLOW_UNAUTHENTICATED="1"
export EDGEVISION_MODEL_PATH="models/yolov8n_int8_static.onnx"
export EDGEVISION_INTRA_THREADS="4"
export EDGEVISION_MAX_CONCURRENT_INFERENCES="2"

uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Set `EDGEVISION_DISABLE_DOCS="1"` in production API-only deployments to disable `/demo`, `/docs`, `/redoc`, and `/openapi.json` (`404`) while keeping `/detect`, `/detect/batch`, and `/metrics` under `default-src 'none'` CSP.

<details>
<summary>API Request Examples (<code>curl</code>)</summary>

```bash
# Liveness, readiness, and authenticated Prometheus metrics
curl http://127.0.0.1:8000/livez
curl http://127.0.0.1:8000/readyz
curl -H "X-API-Key: replace-with-strong-secret" http://127.0.0.1:8000/metrics

# Single-image inference (validates JPEG/PNG/WEBP/BMP magic bytes + headers; returns X-Request-ID & queue_wait_ms)
curl -X POST "http://127.0.0.1:8000/detect?conf_thres=0.25&iou_thres=0.45" \
  -H "X-API-Key: replace-with-strong-secret" \
  -F "file=@datasets/coco128/images/train2017/000000000532.jpg"

# Batch inference (up to 8 images stacked into one session.run() call when dynamic batch is enabled)
curl -X POST "http://127.0.0.1:8000/detect/batch" \
  -H "X-API-Key: replace-with-strong-secret" \
  -F "files=@datasets/coco128/images/train2017/000000000532.jpg" \
  -F "files=@datasets/coco128/images/train2017/000000000605.jpg"
```

</details>

### 4. Run via Non-Root Docker Container

Mount your own ONNX weights directory at runtime (the container intentionally excludes AGPL-3.0 training packages and model files; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)):

```bash
docker build -t edgevision-bench:latest .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$(pwd)/models:/app/models:ro" \
  -e EDGEVISION_API_KEY="replace-with-strong-secret" \
  -e EDGEVISION_DISABLE_DOCS="1" \
  edgevision-bench:latest
```

### 5. Reproduce Benchmarks, Visual Diff, Security Scans & Tests

```bash
# Run 5-trial shuffled disjoint benchmark + manifest verification + batching + thread sweep + ORT profiler
python benchmarks/run_edge_bench.py --weights yolov8n.pt --imgsz 640 --warmup 10 --trials 5 --seed 42 --disjoint-split

# Regenerate side-by-side COCO128 [64:] FP32 vs Static INT8 detection image
python benchmarks/generate_visual_diff.py

# Lint, SAST, supply-chain audit, and deterministic test suite with >=85% coverage gate
ruff check src tests benchmarks
bandit -r src
pip-audit -r requirements.txt
pytest --cov=src --cov-report=term-missing --cov-fail-under=85
```

---

## Documentation & Audit Trail

* **Architecture & Invariants:** [`ARCHITECTURE.md`](ARCHITECTURE.md)
* **Bug & Security Audit:** [`AUDIT.md`](AUDIT.md)
* **Full Benchmark Report:** [`benchmarks/results.md`](benchmarks/results.md)
* **Third-Party Notices & Licensing:** [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)

---

## License

Code in this repository is released under the [MIT License](LICENSE). Copyright (c) 2026 Pranavdeshmukhhh. Third-party model weights and dataset dependencies remain subject to their upstream licenses in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

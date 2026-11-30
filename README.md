# EdgeVision-Bench

[![CI](https://github.com/Pranavdeshmukhhh/EdgeVision-Bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Pranavdeshmukhhh/EdgeVision-Bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Dynamic_Batch_INT8_QDQ-005CED.svg)](https://onnxruntime.ai/)

EdgeVision-Bench evaluates CPU object detection trade-offs (`yolov8n`, 640x640) across **PyTorch FP32**, **ONNX Runtime FP32**, **ONNX Runtime Static INT8 (QDQ / QOperator)**, and **Intel OpenVINO FP32** using an identical OpenCV letterbox/NMS pipeline (`src/vision_core.py`) paired with a fail-closed FastAPI serving runtime (`src/app.py`).

![EdgeVision-Bench Speed vs Accuracy Trade-Off](benchmarks/pareto_chart.svg)
*Speed vs. Accuracy trade-off across 3 shuffled passes on `500` stratified unseen COCO `val2017` images (`4,904` GT boxes, all `80` COCO classes, `4` CPU threads).*

![Single-Image FP32 vs Static INT8 Visual Check](benchmarks/visual_diff.png)
*Independent qualitative single-image visual check (`000000000532.jpg`) rendered through `src.vision_core`; statistical latency, RSS, and COCO AP results below are measured over the `500`-image unseen `val2017` split.*

---

## Architecture & Dependency Separation

```mermaid
flowchart LR
    subgraph Offline["Offline Export, SQNR & Ablation (requirements-bench.txt)"]
        PT["YOLO Weights (.pt)"] --> EXP["src/export_onnx.py (Opset 17, Dynamic Batch)"]
        EXP --> FP32["models/<stem>_fp32.onnx"]
        FP32 --> QPP["quant_pre_process"]
        CAL["COCO128 [:64] Calib Images"] --> CDR["LetterboxCalibrationDataReader"]
        QPP --> QDQ["quantize_static (Per-Channel QDQ / QOperator)"]
        CDR --> QDQ
        QDQ --> INT8["models/<stem>_int8_static.onnx + .manifest.json"]
        INT8 --> SQNR["qdq_loss_debug Per-Layer SQNR (dB)"]
    end

    subgraph Core["Shared Vision Core (src/vision_core.py)"]
        PRE["preprocess() / preprocess_batch() — SIMD blobFromImage Letterbox"]
        NMS["postprocess_per_class_nms() — cv2.dnn.NMSBoxesBatched"]
    end

    subgraph Serving["Hardened FastAPI Runtime (requirements.txt)"]
        REQ["HTTP Client"] --> CORR["Security Headers + X-Request-ID + Histogram/In-Flight Metrics"]
        CORR --> GUARD["Pre-Body ASGI Guard: RateLimit (429) -> Auth (401/503) -> Byte Cap (413)"]
        GUARD --> ADM["Admission Semaphore + Pre-Decode Pixel Caps (16.8 MP / 33.6 MP)"]
        ADM --> MODE{"EDGEVISION_MICROBATCH=1?"}
        MODE -- "0 (default)" --> SYNC["Sync /detect & /detect/batch"]
        MODE -- "1" --> BATCH["DynamicBatcher (Queue=64, B<=8, 10 ms)"]
        SYNC --> PRE
        BATCH --> PRE
        PRE --> ORT["Warmed ORT CPU Session (4 Intra Threads)"]
        ORT --> NMS
    end
```

* **`requirements.txt`:** Lean serving runtime (`fastapi>=0.115.6`, `uvicorn[standard]`, `onnxruntime`, `opencv-python-headless`, `numpy`, `python-multipart`) with zero training dependencies. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for Ultralytics AGPL-3.0 and COCO CC BY 4.0 boundaries.
* **`requirements-dev.txt`:** Adds `pytest`, `pytest-cov`, `httpx`, `ruff`, `onnx`, `bandit`, `pip-audit`, and `mypy`.
* **`requirements-bench.txt`:** Adds `ultralytics`, `torch`, `torchvision`, `pyyaml`, `openvino`, and `pycocotools` for offline ONNX export, SQNR sensitivity checks, official COCOeval scoring, and Intel OpenVINO comparison.

---

## Reproducible Multi-Backend Results (Unseen COCO `val2017`, `N=500`, 4 Threads)

* **Hardware & Stack:** Windows 11 (`10.0.26300`), Intel Core Ultra 5 125H (`18` logical cores), Python `3.12.10`, PyTorch `2.15.0+cpu` (`torch.float32`, `num_threads=4`), ONNX Runtime `1.26.0` (`CPUExecutionProvider`, `intra_op=4`), OpenVINO `2026.5.0` (`native openvino.Core`, `CPU`, `[1, 3, 640, 640]`), `pycocotools 2.0.11`.
* **Calibration vs. Evaluation Split:** Static INT8 calibration uses `64` sorted `coco128[:64]` images (`calib_method=minmax`, `calib_sha256` verified inside `models/yolov8n_int8_static.manifest.json`); evaluation uses **`500` stratified unseen `val2017` images** (`4,904` unique GT boxes spanning all `80` COCO classes) scored via official `pycocotools.COCOeval`.
* **Process-Isolated Peak RSS & Parameter Footprint:** Each backend Peak RSS is measured in a fresh spawned single-backend process. PyTorch FP32 size reflects live FP32 parameter memory (`sum(p.numel() * p.element_size()) / 1024^2 = 12.02 MB`), listed alongside its FP16 disk checkpoint (`6.25 MB`).

| Backend | Size (MB) | Isolated Peak RSS (MB) | Mean ± Std (ms) | Median (ms) | P95 (ms) | FPS | Speedup vs PT FP32 | mAP@50 | mAP@50:95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | 12.02 (`.pt`: 6.25) | 367.27 | 58.82 ± 10.47 | 56.51 | 74.00 | 17.00 | 1.00x | 0.5326 | 0.3890 | 0.6268 | 0.4735 |
| **ONNX FP32** | 12.24 | 357.27 | 36.66 ± 3.33 | 36.08 | 41.38 | 27.28 | 1.60x | 0.5326 | 0.3890 | 0.6268 | 0.4735 |
| **ONNX Static INT8** | 3.48 | 364.54 | 28.46 ± 4.43 | 27.64 | 33.83 | 35.13 | 2.07x | 0.5195 | 0.3760 | 0.6117 | 0.4602 |
| **OpenVINO FP32** | 12.24 | 393.13 | 39.38 ± 5.54 | 37.90 | 49.55 | 25.39 | 1.49x | 0.5326 | 0.3890 | 0.6268 | 0.4735 |

* **FP32 Tensor Parity:** PyTorch FP32 and ONNX FP32 match to `max_abs_diff = 1.538e-02`, `mean_abs_diff = 1.742e-06` (`TP/FP/FN = 2180 / 980 / 2724` vs Static INT8 `2134 / 924 / 2770` at `conf=0.25, nms_iou=0.45, GT IoU>=0.50`).
* **Paired Image-Level Bootstrap (`N=500` stratified `val2017` subset, `1,000` resamples, `seed=42`, cached `COCOeval.evalImgs`):**
  * `ΔmAP@50 = -1.31 pp` (95% Bootstrap Percentile CI: `[-2.02, -0.63] pp`)
  * `ΔmAP@50:95 = -1.30 pp` (95% Bootstrap Percentile CI: `[-1.91, -0.72] pp`)
* **Top 5 Slowest ONNX INT8 Operators (5 Warm Profiled Frames, Cold Warmup Excluded — Share of Accumulated Profiled Node Duration, not Wall-Clock):** `QLinearConv` (`11.16 ms`, `30.27%`), `DequantizeLinear` (`7.41 ms`, `20.12%`), `Softmax` (`3.33 ms`, `9.03%`), `Mul` (`2.83 ms`, `7.67%`), `QuantizeLinear` (`2.82 ms`, `7.66%`).

### 4-Way Quantization Ablation (`num_calib=64`, Unseen `val2017`, `pycocotools`)

| Variant | Size (MB) | Mean Latency (ms) | FPS | mAP@50 | mAP@50:95 | ΔmAP@50:95 vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Per-Tensor MinMax QDQ** | 3.40 | 38.48 | 25.99 | 0.5038 | 0.3651 | -2.39 pp |
| **Per-Channel MinMax QDQ** | 3.48 | 28.46 | 35.13 | 0.5195 | 0.3760 | -1.30 pp |
| **Per-Channel Entropy QDQ** | 3.48 | 38.75 | 25.81 | 0.5195 | 0.3760 | -1.30 pp |
| **Per-Channel MinMax QOperator** | 3.37 | 32.87 | 30.43 | 0.5190 | 0.3778 | -1.12 pp |

Per-channel weight quantization improves unseen `mAP@50:95` by `+1.09 pp` (`0.3651 -> 0.3760`) and `mAP@50` by `+1.57 pp` (`0.5038 -> 0.5195`) over per-tensor MinMax QDQ, with `QDQ` yielding lower ORT CPU latency (`28.46 ms`) than `QOperator` (`32.87 ms`).

### Per-Layer SQNR Sensitivity Top-5 (`qdq_loss_debug`, `153` Matched Tensors, 8 Images)

| Tensor Name | Cumulative FP32 vs INT8 SQNR (dB) | Local Pre/Post QDQ SQNR (dB) |
| :--- | :---: | :---: |
| `/model.18/Slice_output_0` | 8.82 | 31.25 |
| `/model.21/Slice_output_0` | 9.25 | 30.31 |
| `/model.8/cv2/act/Mul_output_0` | 9.32 | 30.50 |
| `/model.8/Slice_output_0` | 9.39 | 32.82 |
| `/model.6/Slice_output_0` | 9.41 | 36.09 |

High activation mismatch along neck/head `Slice` and `SiLU` (`Mul`) boundaries quantitatively supports keeping post-neck `/dfl/` and `/model.22/` fusion nodes in FP32.

---

## Live HTTP Concurrency Load Test (`benchmarks/load_test.py`)

Measured against a live local Uvicorn process (`models/yolov8n_int8_static.onnx`, `16` requests per concurrency tier, `httpx.AsyncClient`, `0` HTTP errors across all runs; Peak RSS reports the single Uvicorn child process's lifetime high-water mark (`PeakWorkingSetSize` / `VmHWM`) across sequential concurrency tiers):

| Concurrency | Sync (`EDGEVISION_MICROBATCH=0`) RPS | Sync P50 / P95 (ms) | Sync Peak RSS (MB) | Microbatch (`EDGEVISION_MICROBATCH=1`) RPS | Microbatch P50 / P95 (ms) | Microbatch Peak RSS (MB) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30.43 | 32.53 / 34.06 | 167.41 | 20.04 | 49.68 / 55.75 | 168.61 |
| 2 | 44.82 | 43.44 / 49.36 | 203.99 | 30.81 | 63.61 / 70.60 | 171.05 |
| 4 | 53.69 | 70.88 / 88.77 | 216.07 | 28.12 | 138.52 / 147.48 | 305.63 |
| 8 | **54.62** | 132.47 / 162.38 | **218.73** | 24.53 | 322.75 / 328.22 | 516.23 |
| 16 | 50.06 | 192.50 / 304.28 | 218.73 | 25.94 | 358.24 / 614.96 | 567.28 |

Synchronous `batch=1` serving (`54.62 RPS` at `C=8`, `218.73 MB` RSS) outperforms cross-request CPU micro-batching (`30.81 RPS` peak, `567.28 MB` RSS) because YOLOv8n FLOPs scale linearly with batch size on CPU while queued larger activation tensors overflow L2/L3 cache bandwidth (`batch=1`: `28.61 ms/img` vs `batch=8`: `38.10 ms/img`) and add up to `10 ms` batch-formation delay. Dynamic micro-batching remains available via `EDGEVISION_MICROBATCH=1` for accelerator EPs where compute amortizes across batches.

---

## Quickstart & Commands

### Export, Calibrate & Serve Locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements-bench.txt

# Export dynamic-batch FP32 ONNX + per-channel Static INT8 QDQ + .manifest.json
python -m src.export_onnx --weights yolov8n.pt --calib-dir datasets/coco128/images/train2017 --num-calib 64 --per-channel --dynamic

# Start hardened FastAPI server (fail-closed auth by default; interactive UI at http://127.0.0.1:8000/demo)
export EDGEVISION_API_KEY="replace-with-strong-secret"   # or EDGEVISION_ALLOW_UNAUTHENTICATED=1 locally
export EDGEVISION_MODEL_PATH="models/yolov8n_int8_static.onnx"
uvicorn src.app:app --host 127.0.0.1 --port 8000
```

<details>
<summary>API Request Examples (<code>curl</code>)</summary>

```bash
curl http://127.0.0.1:8000/livez
curl http://127.0.0.1:8000/readyz
curl -H "X-API-Key: replace-with-strong-secret" http://127.0.0.1:8000/metrics

curl -X POST "http://127.0.0.1:8000/detect?conf_thres=0.25&iou_thres=0.45" \
  -H "X-API-Key: replace-with-strong-secret" \
  -F "file=@datasets/coco128/images/train2017/000000000532.jpg"

curl -X POST "http://127.0.0.1:8000/detect/batch" \
  -H "X-API-Key: replace-with-strong-secret" \
  -F "files=@datasets/coco128/images/train2017/000000000532.jpg" \
  -F "files=@datasets/coco128/images/train2017/000000000605.jpg"
```

</details>

### Non-Root Docker Container

`Dockerfile` runs as non-root `edgevision`, copies `/app/src` and sets `chmod -R a-w /app/src` (read-only), disables docs/demo by default (`EDGEVISION_DISABLE_DOCS=1`), and checks `/readyz`:

```bash
docker build -t edgevision-bench:latest .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$(pwd)/models:/app/models:ro" \
  -e EDGEVISION_API_KEY="replace-with-strong-secret" \
  edgevision-bench:latest
```

### Benchmark, Load Test & Verification Gates

```bash
python benchmarks/run_edge_bench.py --dataset val2017 --eval-images 500 --trials 3 --warmup 10 --seed 42
python benchmarks/load_test.py --concurrency 1 2 4 8 16 --requests-per-level 16 --no-microbatch
python benchmarks/generate_visual_diff.py

ruff check src tests benchmarks
mypy src
bandit -r src benchmarks
pip-audit -r requirements.txt
pip-audit -r requirements-dev.txt
pytest -k "not smoke" --cov=src --cov-report=term-missing --cov-fail-under=85
```

---

## Documentation & License

* [`ARCHITECTURE.md`](ARCHITECTURE.md) | [`AUDIT.md`](AUDIT.md) | [`benchmarks/results.md`](benchmarks/results.md) | [`benchmarks/results.json`](benchmarks/results.json) | [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
* MIT License ([`LICENSE`](LICENSE)). Upstream Ultralytics and COCO terms are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

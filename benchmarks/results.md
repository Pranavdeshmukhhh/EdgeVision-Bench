# EdgeVision-Bench — Reproducible COCO128 Benchmark Report

Generated (UTC): `2026-11-30T02:47:51.107340+00:00` | Git Commit: `d2a830fa181db05a722db60d97b8c4415325eabb`

![EdgeVision-Bench Pareto Chart](pareto_chart.svg)

---

## 1. Environment & Hardware Details

| Property | Value |
| :--- | :--- |
| **Operating System** | `Windows 11 (10.0.26300)` |
| **CPU / Architecture** | `Intel64 Family 6 Model 170 Stepping 4, GenuineIntel` (`18` logical cores) |
| **Python** | `3.12.10` |
| **PyTorch** | `2.15.0+cpu` (verified `torch.float32`, `num_threads=4`) |
| **ONNX Runtime** | `1.26.0` (`CPUExecutionProvider`, `intra_op=4`) |
| **ONNX / OpenCV / NumPy** | `1.23.2` / `5.1.0` / `2.5.3` |
| **Peak Benchmark RSS** | `1532.57 MB` |

---

## 2. Dataset & Calibration-Disjoint Smoke Split

* **Dataset:** `COCO128 (Ultralytics train2017 128-image smoke subset)` (`datasets/coco128/images/train2017` + `labels/train2017`, `128` total images — note: COCO128 is a `train2017` smoke subset, not an unseen validation split)
* **Calibration vs. Evaluation Split:** Calibration-disjoint smoke split enabled (`disjoint_split=True`): strictly first `64` sorted `train2017` images (`[:64]`) reserved for Static INT8 calibration and strictly separate last `64` sorted images (`[64:]`) out of `128` total `coco128` images used for evaluation (zero calibration-to-evaluation leakage; note COCO128 is a `train2017` smoke subset, not unseen test data).
* **COCO128 `[64:]` Images Evaluated:** `64` real images (`63` foreground images with objects + `1` background no-object images)
* **Ground-Truth Instances:** `387` unique bounding boxes across `57` active classes (out of `80` COCO classes; exact duplicate annotation rows in raw `coco128` label files are deduplicated via `np.unique` matching Ultralytics `verify_image_label`)
* **Category Mapping:** Contiguous YOLO `0..79` class IDs verified and cross-referenced against official MS COCO `1..90` category IDs (`COCO80_TO_COCO91`)

---

## 3. Model Information, Provenance & Graph Verification

* **Base Weights:** `yolov8n.pt` (`imgsz=640x640`) | **Git Commit:** `d2a830fa181db05a722db60d97b8c4415325eabb`
* **PyTorch FP32 Verification:** Layers fused (`yolo.fuse()`), forced `.float().eval()`, verified `next(model.parameters()).dtype == torch.float32` across every parameter tensor.
* **ONNX FP32 Verification (`models/yolov8n_fp32.onnx`):** Opset `17`, `407` nodes, `127` `FLOAT` initializers, **`0` quantized ops**, SHA-256 `c7b6ac635af246e630ae931aa64458fab1eed000c94fe68bdc949e418092b3a5`.
* **ONNX Static INT8 Verification (`models/yolov8n_int8_static.onnx`):** Opset `17`, `839` total QDQ graph nodes (`153` `QuantizeLinear` + `279` `DequantizeLinear`), **`279` INT8/UINT8 quantized initializers** (`63` per-channel Conv weight scale tensors), calibrated over `64` real `coco128` letterboxed images (`per_channel=True`, `disjoint_split=True`), SHA-256 `95afd3b0760a842912e03a5dc39c132592e69c6937893712ee1b344e1a733325`, manifest verified against `.manifest.json`.
* **Numerical Integrity:** `NaN`/`Inf` check passed on every output tensor (`nan_inf_detected = False`). Raw FP32 tensor parity (`PyTorch FP32` vs `ONNX FP32`): `max_abs_diff = 7.507e-03`, `mean_abs_diff = 1.798e-06`.

---

## 4. Benchmark Methodology

* **Apples-to-Apples Pipeline:** All three backends consume identical `src.vision_core.preprocess()` (`640x640` letterbox, `BGR -> RGB`, `float32 / 255.0`, `NCHW`), share an identical `4`-thread CPU budget (`torch.set_num_threads(4)` and `intra_op_num_threads=4`), and decode raw outputs via `src.vision_core.postprocess_per_class_nms()`.
* **Reproducibility & Bias Control:** Fixed seed (`seed=42`), `10` untimed warmup iterations per backend, followed by **`5` full passes** (`320` timed inferences per backend) with both backend order and image order shuffled per trial:
  - Trial 1: `ONNX Static INT8 -> ONNX FP32 -> PyTorch FP32`
  - Trial 2: `PyTorch FP32 -> ONNX FP32 -> ONNX Static INT8`
  - Trial 3: `ONNX FP32 -> PyTorch FP32 -> ONNX Static INT8`
  - Trial 4: `ONNX Static INT8 -> PyTorch FP32 -> ONNX FP32`
  - Trial 5: `PyTorch FP32 -> ONNX Static INT8 -> ONNX FP32`
* **Pure Inference Timing:** `mean_ms`, `std_ms`, `median_ms`, and `p95_ms` measure pure `model(tensor)` / `session.run()` execution via `time.perf_counter()`. Shared preprocessing averaged `2.806 ms/image`.
* **COCO Accuracy Protocol:** Evaluated with Ultralytics' validated 101-point `DetMetrics` + `DetectionValidator.match_predictions` (`conf_thres=0.001`, `iou_thres=0.70`, `max_det=300`, IoU `0.50:0.05:0.95`, COCO ascending `image_id` tie-breaking), plus exact `TP`/`FP`/`FN` counts at the API deployment operating point (`conf_thres=0.25`, `nms_iou=0.45`, GT match `IoU>=0.50`).

---

## 5. Multi-Backend Summary & FP32 Results

| Backend | Size (MB) | Mean ± Std (ms) | Median (ms) | P95 (ms) | FPS | Speedup vs PyTorch FP32 | mAP@50 | mAP@50:95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | 6.25 | 52.15 ± 8.33 | 50.80 | 67.21 | 19.18 | 1.00x | 0.6096 | 0.4613 | 0.7827 | 0.5042 |
| **ONNX FP32** | 12.24 | 32.75 ± 3.08 | 32.13 | 40.17 | 30.53 | 1.59x | 0.6096 | 0.4613 | 0.7827 | 0.5042 |
| **ONNX Static INT8** | 3.48 | 25.82 ± 2.19 | 25.43 | 29.96 | 38.72 | 2.02x | 0.6049 | 0.4599 | 0.7798 | 0.4945 |

* **ONNX FP32 Trial Means (ms):** `[31.33, 33.18, 32.46, 34.14, 32.65]` (inter-trial std: `1.03 ms`, session RSS delta: `24.16 MB`)
* **PyTorch FP32 Trial Means (ms):** `[48.17, 54.56, 51.0, 51.63, 55.39]` (inter-trial std: `2.91 ms`, model RSS delta: `24.18 MB`)
* **FP32 Numerical Parity:** PyTorch FP32 and ONNX FP32 match within `max_abs_diff=7.507e-03` (`mean_abs_diff=1.798e-06` across raw prediction tensors), yielding identical `mAP@50` (`0.6096` vs `0.6096`) and `mAP@50:95` (`0.4613` vs `0.4613`).

---

## 6. ONNX Static INT8 Results

* **Model Footprint:** `3.48 MB` (`3.52x` smaller than ONNX FP32 `12.24 MB`, `-71.57%` relative size change; session RSS delta `4.07 MB`).
* **Pure Inference Latency:** `25.82 ± 2.19 ms` (median `25.43 ms`, P95 `29.96 ms`, trial means `[24.99, 25.69, 25.93, 25.69, 26.82]`).
* **Throughput:** `38.72 FPS` (`2.02x` vs PyTorch FP32, `1.27x` vs ONNX FP32).
* **Detection Accuracy:** `mAP@50 = 0.6049`, `mAP@50:95 = 0.4599`, `Precision = 0.7798`, `Recall = 0.4945`.

---

## 7. Accuracy Comparison (ONNX FP32 vs ONNX Static INT8)

> **Terminology Note:** Percentage-point (`pp`) differences report `100 * (INT8 - FP32)` on `[0, 1]` metrics, whereas relative percentage (`%`) changes report `100 * (INT8 - FP32) / FP32`.

| Metric | ONNX FP32 | ONNX Static INT8 | Absolute Delta (pp / count) | Relative Change (%) |
| :--- | :---: | :---: | :---: | :---: |
| **mAP@50** | 0.6096 | 0.6049 | -0.47 pp | -0.77% |
| **mAP@50:95** | 0.4613 | 0.4599 | -0.14 pp | -0.30% |
| **Precision (max-F1)** | 0.7827 | 0.7798 | -0.29 pp | -0.37% |
| **Recall (max-F1)** | 0.5042 | 0.4945 | -0.97 pp | -1.92% |
| **TP (`conf>=0.25, nms=0.45, IoU>=0.50`)** | 202 (PT: 202) | 197 | -5 boxes | -2.48% |
| **FP (`conf>=0.25, nms=0.45, IoU>=0.50`)** | 57 (PT: 57) | 59 | +2 boxes | +3.51% |
| **FN (`conf>=0.25, nms=0.45, IoU>=0.50`)** | 185 (PT: 185) | 190 | +5 boxes | +2.70% |

### Per-Class AP Breakdown (Top 15 Active Classes by Ground-Truth Instance Count)

| Class ID (COCO-91 ID) | Class Name | GT Boxes | FP32 AP@50 | INT8 AP@50 | FP32 AP@50:95 | INT8 AP@50:95 | INT8 vs FP32 AP@50:95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (`1`) | person | 115 | 0.7889 | 0.7756 | 0.5978 | 0.5796 | -1.82 pp |
| `73` (`84`) | book | 24 | 0.2185 | 0.2620 | 0.0916 | 0.0956 | +0.40 pp |
| `2` (`3`) | car | 17 | 0.1213 | 0.0880 | 0.0827 | 0.0697 | -1.30 pp |
| `56` (`62`) | chair | 17 | 0.5035 | 0.4633 | 0.2829 | 0.2421 | -4.08 pp |
| `77` (`88`) | teddy bear | 17 | 0.7102 | 0.6568 | 0.4692 | 0.4492 | -2.00 pp |
| `54` (`60`) | donut | 14 | 0.9500 | 0.9500 | 0.8521 | 0.8493 | -0.28 pp |
| `51` (`57`) | carrot | 10 | 0.7857 | 0.7678 | 0.5914 | 0.5777 | -1.37 pp |
| `14` (`16`) | bird | 8 | 1.0000 | 0.9500 | 0.6328 | 0.5913 | -4.15 pp |
| `26` (`31`) | handbag | 8 | 0.3205 | 0.2479 | 0.1457 | 0.1074 | -3.83 pp |
| `20` (`22`) | elephant | 7 | 1.0000 | 1.0000 | 0.7520 | 0.7650 | +1.30 pp |
| `38` (`43`) | tennis racket | 7 | 0.5231 | 0.5514 | 0.3213 | 0.3338 | +1.25 pp |
| `65` (`75`) | remote | 7 | 0.5825 | 0.5128 | 0.4888 | 0.4331 | -5.57 pp |
| `67` (`77`) | cell phone | 7 | 0.0733 | 0.0742 | 0.0317 | 0.0267 | -0.50 pp |
| `5` (`6`) | bus | 6 | 0.6634 | 0.6634 | 0.6307 | 0.6307 | +0.00 pp |
| `8` (`9`) | boat | 6 | 0.3558 | 0.4369 | 0.1590 | 0.1906 | +3.16 pp |

*(Full `57`-class AP breakdown is saved in `benchmarks/results.json`.)*

---

## 8. Latency & Footprint Comparison

| Metric | PyTorch FP32 | ONNX FP32 | ONNX Static INT8 | INT8 vs ONNX FP32 |
| :--- | :---: | :---: | :---: | :---: |
| **Model Size (MB)** | 6.25 | 12.24 | 3.48 | -71.57% (3.52x smaller) |
| **Mean Latency (ms)** | 52.15 | 32.75 | 25.82 | -21.16% (1.27x) |
| **Median Latency (ms)** | 50.80 | 32.13 | 25.43 | -20.85% |
| **P95 Latency (ms)** | 67.21 | 40.17 | 29.96 | -25.42% |
| **Throughput (FPS)** | 19.18 | 30.53 | 38.72 | +26.83% |
| **Postprocess NMS Mean (ms)** | 3.346 | 3.343 | 3.738 | Shared `vision_core` |

### 8.1 Dynamic Batching Throughput (`batch = 1 vs 4 vs 8`, Tuned ORT CPU)

| Batch Size | ONNX FP32 Batch Latency (FPS) | ONNX Static INT8 Batch Latency (FPS) | INT8 Latency / Image |
| :--- | :---: | :---: | :---: |
| `batch=1` | 36.73 ms (27.23 FPS) | 29.04 ms (34.43 FPS) | 29.04 ms |
| `batch=4` | 144.26 ms (27.73 FPS) | 137.97 ms (28.99 FPS) | 34.49 ms |
| `batch=8` | 289.76 ms (27.61 FPS) | 248.31 ms (32.22 FPS) | 31.04 ms |

### 8.2 ORT Intra-Op Thread Sweep (`ONNX Static INT8`, `ORT_SEQUENTIAL`, `inter_op=1`, CPU Arena Enabled)

| `intra_op_num_threads` | Mean Latency (ms) | P95 Latency (ms) | Throughput (FPS) |
| :---: | :---: | :---: | :---: |
| `1` | 52.54 | 58.51 | 19.03 |
| `2` | 34.40 | 38.56 | 29.07 |
| `4` | 24.87 | 26.51 | 40.21 |
| `8` | 25.21 | 28.52 | 39.67 |

### 8.3 Top 5 Slowest ONNX Operators (`ONNX Static INT8`, 5-Frame Profiler Pass)

| Operator (`op_name`) | Total Time (ms) | Mean / Frame (ms) | Share of Node Time | Invocations |
| :--- | :---: | :---: | :---: | :---: |
| `QLinearConv` | 68.81 | 11.47 | 34.49% | 378 |
| `DequantizeLinear` | 37.41 | 6.24 | 18.75% | 744 |
| `Softmax` | 15.70 | 2.62 | 7.87% | 6 |
| `Mul` | 15.46 | 2.58 | 7.75% | 402 |
| `QuantizeLinear` | 14.91 | 2.48 | 7.47% | 414 |

---

## 9. Audit Log, Automated Testing & Known Limitations

* **Repository Bug & Security Audit:** See [`AUDIT.md`](../AUDIT.md) for the complete catalog of discovered defects, root causes, and regression-tested fixes.
* **Validation Gates:** Verified via `ruff check src tests benchmarks`, `pytest --cov=src --cov-report=term-missing`, and `docker build -t edgevision-bench:ci .` in GitHub Actions.
* **Remaining Limitations:**
  * **Hybrid CPU Thread Scheduling:** On hybrid Intel Core Ultra CPUs (`18` logical threads across P/E/LP-E cores), `SiLU` activations execute in FP32 between quantized `Conv` blocks, bounding single-stream INT8 vs ONNX FP32 wall-clock gains while still cutting disk size by **`3.52x`** (`12.24 MB -> 3.48 MB`) and accelerating inference vs PyTorch FP32 by **`2.02x`**.
  * **PTQ Accuracy Delta:** Static INT8 post-training quantization without QAT incurs `-0.47 pp` on `mAP@50` and `-0.14 pp` on `mAP@50:95` on the calibration-disjoint `[64:]` COCO128 `train2017` smoke split.
  * **Per-Process Rate Limiter:** `InMemoryRateLimiter` tracks sliding windows per OS process; multi-worker deployments should back rate limiting with Redis.

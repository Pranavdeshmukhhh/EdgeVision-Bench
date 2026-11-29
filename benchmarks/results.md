# EdgeVision-Bench — Reproducible COCO128 Benchmark Report

Generated (UTC): `2026-11-29T05:13:43.159594+00:00`

![EdgeVision-Bench Pareto Chart](pareto_chart.svg)

---

## 1. Environment & Hardware Details

| Property | Value |
| :--- | :--- |
| **Operating System** | `Windows 11 (10.0.26300)` |
| **CPU / Architecture** | `Intel64 Family 6 Model 170 Stepping 4, GenuineIntel` (`18` logical cores) |
| **Python** | `3.12.10` |
| **PyTorch** | `2.15.0+cpu` (verified `torch.float32`) |
| **ONNX Runtime** | `1.26.0` (`CPUExecutionProvider`) |
| **ONNX / OpenCV / NumPy** | `1.23.2` / `5.1.0` / `2.5.3` |
| **Peak Benchmark RSS** | `1360.96 MB` |

---

## 2. Dataset & Disjoint Calibration/Evaluation Split

* **Dataset:** `COCO128 (Ultralytics real validation subset)` (`datasets/coco128/images/train2017` + `labels/train2017`, `128` total images)
* **Calibration vs. Evaluation Split:** Disjoint holdout enabled (`disjoint_split=True`): strictly first `64` sorted images (`[:64]`) reserved for Static INT8 calibration and strictly held-out last `64` sorted images (`[64:]`) out of `128` total `coco128` images used for evaluation (zero calibration-to-evaluation leakage).
* **Held-Out Images Evaluated:** `64` real images (`63` foreground images with objects + `1` background no-object images)
* **Ground-Truth Instances:** `387` unique bounding boxes across `57` active classes (out of `80` COCO classes; exact duplicate annotation rows in raw `coco128` label files are deduplicated via `np.unique` matching Ultralytics `verify_image_label`)
* **Category Mapping:** Contiguous YOLO `0..79` class IDs verified and cross-referenced against official MS COCO `1..90` category IDs (`COCO80_TO_COCO91`)

---

## 3. Model Information & Graph Verification

* **Base Weights:** `yolov8n.pt` (`imgsz=640x640`)
* **PyTorch FP32 Verification:** Layers fused (`yolo.fuse()`), forced `.float().eval()`, verified `next(model.parameters()).dtype == torch.float32` across every parameter tensor.
* **ONNX FP32 Verification (`models/yolov8n_fp32.onnx`):** Opset `17`, `263` nodes, `127` `FLOAT` initializers, **`0` quantized ops**.
* **ONNX Static INT8 Verification (`models/yolov8n_int8_static.onnx`):** Opset `17`, `681` total QDQ graph nodes (`161` `QuantizeLinear` + `287` `DequantizeLinear`), **`271` INT8/UINT8 quantized initializers**, calibrated over `64` real `coco128` letterboxed images (`per_channel=True`, `disjoint_split=True`).
* **Numerical Integrity:** `NaN`/`Inf` check passed on every output tensor (`nan_inf_detected = False`).

---

## 4. Benchmark Methodology

* **Apples-to-Apples Pipeline:** All three backends consume identical `src.vision_core.preprocess()` (`640x640` letterbox, `BGR -> RGB`, `float32 / 255.0`, `NCHW`) tensors and decode raw outputs via `src.vision_core.postprocess_per_class_nms()`.
* **Reproducibility & Bias Control:** Fixed seed (`seed=42`), `10` untimed warmup iterations per backend, followed by **`5` full passes** (`320` timed inferences per backend) with both backend order and image order shuffled per trial:
  - Trial 1: `ONNX Static INT8 -> ONNX FP32 -> PyTorch FP32`
  - Trial 2: `PyTorch FP32 -> ONNX FP32 -> ONNX Static INT8`
  - Trial 3: `ONNX FP32 -> PyTorch FP32 -> ONNX Static INT8`
  - Trial 4: `ONNX Static INT8 -> PyTorch FP32 -> ONNX FP32`
  - Trial 5: `PyTorch FP32 -> ONNX Static INT8 -> ONNX FP32`
* **Pure Inference Timing:** `mean_ms`, `std_ms`, `median_ms`, and `p95_ms` measure pure `model(tensor)` / `session.run()` execution via `time.perf_counter()`. Shared preprocessing averaged `4.959 ms/image`.
* **COCO Accuracy Protocol:** Evaluated with Ultralytics' validated 101-point `DetMetrics` + `DetectionValidator.match_predictions` (`conf_thres=0.001`, `iou_thres=0.70`, `max_det=300`, IoU `0.50:0.05:0.95`, COCO ascending `image_id` tie-breaking), plus exact `TP`/`FP`/`FN` counts at the deployment operating point (`conf_thres=0.25`, `iou_thres=0.50`).

---

## 5. Multi-Backend Summary & FP32 Results

| Backend | Size (MB) | Mean ± Std (ms) | Median (ms) | P95 (ms) | FPS | Speedup vs PyTorch FP32 | mAP@50 | mAP@50:95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | 6.25 | 56.20 ± 37.56 | 50.66 | 64.83 | 17.79 | 1.00x | 0.6096 | 0.4613 | 0.7827 | 0.5042 |
| **ONNX FP32** | 12.23 | 32.97 ± 33.54 | 27.77 | 33.57 | 30.33 | 1.70x | 0.6096 | 0.4613 | 0.7827 | 0.5042 |
| **ONNX Static INT8** | 3.45 | 31.03 ± 9.34 | 29.08 | 38.20 | 32.23 | 1.81x | 0.6023 | 0.4573 | 0.7776 | 0.4864 |

* **ONNX FP32 Trial Means (ms):** `[36.04, 28.28, 35.78, 29.0, 35.74]` (inter-trial std: `3.96 ms`, session RSS delta: `23.36 MB`)
* **PyTorch FP32 Trial Means (ms):** `[55.48, 50.56, 54.64, 58.01, 62.33]` (inter-trial std: `4.35 ms`, model RSS delta: `24.76 MB`)
* **FP32 Parity:** PyTorch FP32 and ONNX FP32 match to `0.0000` on `mAP@50` (`0.6096` vs `0.6096`) and `mAP@50:95` (`0.4613` vs `0.4613`).

---

## 6. ONNX Static INT8 Results

* **Model Footprint:** `3.45 MB` (`3.54x` smaller than ONNX FP32 `12.23 MB`, `-71.79%` relative size change; session RSS delta `6.66 MB`).
* **Pure Inference Latency:** `31.03 ± 9.34 ms` (median `29.08 ms`, P95 `38.20 ms`, trial means `[27.26, 36.51, 30.03, 30.37, 30.96]`).
* **Throughput:** `32.23 FPS` (`1.81x` vs PyTorch FP32, `1.06x` vs ONNX FP32).
* **Detection Accuracy:** `mAP@50 = 0.6023`, `mAP@50:95 = 0.4573`, `Precision = 0.7776`, `Recall = 0.4864`.

---

## 7. Accuracy Comparison (ONNX FP32 vs ONNX Static INT8)

> **Terminology Note:** Percentage-point (`pp`) differences report `100 * (INT8 - FP32)` on `[0, 1]` metrics, whereas relative percentage (`%`) changes report `100 * (INT8 - FP32) / FP32`.

| Metric | ONNX FP32 | ONNX Static INT8 | Absolute Delta (pp / count) | Relative Change (%) |
| :--- | :---: | :---: | :---: | :---: |
| **mAP@50** | 0.6096 | 0.6023 | -0.73 pp | -1.20% |
| **mAP@50:95** | 0.4613 | 0.4573 | -0.40 pp | -0.87% |
| **Precision (max-F1)** | 0.7827 | 0.7776 | -0.51 pp | -0.65% |
| **Recall (max-F1)** | 0.5042 | 0.4864 | -1.78 pp | -3.53% |
| **TP (`conf>=0.25, IoU>=0.50`)** | 202 (PT: 202) | 197 | -5 boxes | -2.48% |
| **FP (`conf>=0.25, IoU>=0.50`)** | 76 (PT: 76) | 79 | +3 boxes | +3.95% |
| **FN (`conf>=0.25, IoU>=0.50`)** | 185 (PT: 185) | 190 | +5 boxes | +2.70% |

### Per-Class AP Breakdown (Top 15 Active Classes by Ground-Truth Instance Count)

| Class ID (COCO-91 ID) | Class Name | GT Boxes | FP32 AP@50 | INT8 AP@50 | FP32 AP@50:95 | INT8 AP@50:95 | INT8 vs FP32 AP@50:95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (`1`) | person | 115 | 0.7889 | 0.7831 | 0.5978 | 0.5842 | -1.36 pp |
| `73` (`84`) | book | 24 | 0.2185 | 0.2036 | 0.0916 | 0.0813 | -1.03 pp |
| `2` (`3`) | car | 17 | 0.1213 | 0.0866 | 0.0827 | 0.0681 | -1.46 pp |
| `56` (`62`) | chair | 17 | 0.5035 | 0.4673 | 0.2829 | 0.2416 | -4.13 pp |
| `77` (`88`) | teddy bear | 17 | 0.7102 | 0.6489 | 0.4692 | 0.4531 | -1.61 pp |
| `54` (`60`) | donut | 14 | 0.9500 | 0.9446 | 0.8521 | 0.8375 | -1.46 pp |
| `51` (`57`) | carrot | 10 | 0.7857 | 0.7451 | 0.5914 | 0.5578 | -3.36 pp |
| `14` (`16`) | bird | 8 | 1.0000 | 0.9649 | 0.6328 | 0.5551 | -7.77 pp |
| `26` (`31`) | handbag | 8 | 0.3205 | 0.2195 | 0.1457 | 0.0963 | -4.94 pp |
| `20` (`22`) | elephant | 7 | 1.0000 | 0.9814 | 0.7520 | 0.7110 | -4.10 pp |
| `38` (`43`) | tennis racket | 7 | 0.5231 | 0.5140 | 0.3213 | 0.3441 | +2.28 pp |
| `65` (`75`) | remote | 7 | 0.5825 | 0.4757 | 0.4888 | 0.4114 | -7.74 pp |
| `67` (`77`) | cell phone | 7 | 0.0733 | 0.0798 | 0.0317 | 0.0273 | -0.44 pp |
| `5` (`6`) | bus | 6 | 0.6634 | 0.6634 | 0.6307 | 0.6307 | +0.00 pp |
| `8` (`9`) | boat | 6 | 0.3558 | 0.3361 | 0.1590 | 0.1706 | +1.16 pp |

*(Full `57`-class AP breakdown is saved in `benchmarks/results.json`.)*

---

## 8. Latency & Footprint Comparison

| Metric | PyTorch FP32 | ONNX FP32 | ONNX Static INT8 | INT8 vs ONNX FP32 |
| :--- | :---: | :---: | :---: | :---: |
| **Model Size (MB)** | 6.25 | 12.23 | 3.45 | -71.79% (3.54x smaller) |
| **Mean Latency (ms)** | 56.20 | 32.97 | 31.03 | -5.88% (1.06x) |
| **Median Latency (ms)** | 50.66 | 27.77 | 29.08 | +4.72% |
| **P95 Latency (ms)** | 64.83 | 33.57 | 38.20 | +13.79% |
| **Throughput (FPS)** | 17.79 | 30.33 | 32.23 | +6.26% |
| **Postprocess NMS Mean (ms)** | 3.671 | 3.645 | 3.939 | Shared `vision_core` |

---

## 9. Audit Log, Automated Testing & Known Limitations

* **Repository Bug & Security Audit:** See [`AUDIT.md`](../AUDIT.md) for the complete catalog of discovered defects, root causes, and regression-tested fixes.
* **Validation Gates:** Verified via `ruff check src tests benchmarks`, `pytest --cov=src --cov-report=term-missing`, and `docker build -t edgevision-bench:ci .` in GitHub Actions.
* **Remaining Limitations:**
  * **Hybrid CPU Thread Scheduling:** On hybrid Intel Core Ultra CPUs (`18` logical threads across P/E/LP-E cores), `SiLU` activations execute in FP32 between quantized `Conv` blocks, bounding single-stream INT8 vs ONNX FP32 wall-clock gains while still cutting disk size by **`3.54x`** (`12.23 MB -> 3.45 MB`) and accelerating inference vs PyTorch FP32 by **`1.81x`**.
  * **PTQ Accuracy Delta:** Static INT8 post-training quantization without QAT incurs `-0.73 pp` on `mAP@50` and `-0.40 pp` on `mAP@50:95` on the strictly disjoint held-out split.
  * **Per-Process Rate Limiter:** `InMemoryRateLimiter` tracks sliding windows per OS process; multi-worker deployments should back rate limiting with Redis.

# EdgeVision-Bench — Reproducible Inference Benchmark Report

Generated (UTC): `2026-11-30T15:08:06.253665+00:00` | Git Commit: `f01c9a0ce0d5bbd0cc80f06b9b4944fad38a225a`

![EdgeVision-Bench Speed vs Accuracy Trade-Off](pareto_chart.svg)

---

## 1. Environment & Hardware Details

| Property | Value |
| :--- | :--- |
| **Operating System** | `Windows 11 (10.0.26300)` |
| **CPU / Architecture** | `Intel64 Family 6 Model 170 Stepping 4, GenuineIntel` (`18` logical cores) |
| **Python** | `3.12.10` |
| **PyTorch** | `2.15.0+cpu` (verified `torch.float32`, `num_threads=4`) |
| **ONNX Runtime** | `1.26.0` (`CPUExecutionProvider`, `intra_op=4`) |
| **Optional OpenVINO EP** | `skipped (not installed)` |
| **ONNX / OpenCV / NumPy** | `1.23.2` / `5.1.0` / `2.5.3` |
| **Benchmark Orchestrator Peak RSS** | `1601.93 MB` |

---

## 2. Dataset & Calibration-Disjoint Split

* **Dataset:** `COCO128 (Ultralytics train2017 128-image smoke subset)` (`128` source images)
* **Calibration vs. Evaluation Split:** Evaluation split `[64:]` (`64` images) strictly disjoint from `64` calibration images (`[:64]`).
* **Images Evaluated:** `64` real images (`63` foreground + `1` background no-object images)
* **Ground-Truth Instances:** `387` unique bounding boxes across `57` active classes (out of `80` COCO classes)
* **Category Mapping:** Contiguous YOLO `0..79` class IDs verified and cross-referenced against official MS COCO `1..90` category IDs (`COCO80_TO_COCO91`)

---

## 3. Model Information, Provenance & Graph Verification

* **Base Weights:** `yolov8n.pt` (`imgsz=640x640`) | **Git Commit:** `f01c9a0ce0d5bbd0cc80f06b9b4944fad38a225a`
* **PyTorch FP32 Verification:** Fused FP32 parameter memory = **`12.02 MB`** (`sum(numel * element_size)`, verified `torch.float32` across all parameters); checkpoint file on disk = `6.25 MB` (stored in FP16 on disk by Ultralytics).
* **ONNX FP32 Verification (`models/yolov8n_fp32.onnx`):** Opset `17`, `407` nodes, `127` `FLOAT` initializers, **`0` quantized ops**, SHA-256 `c7b6ac635af246e630ae931aa64458fab1eed000c94fe68bdc949e418092b3a5`.
* **ONNX Static INT8 Verification (`models/yolov8n_int8_static.onnx`):** Opset `17`, `839` QDQ graph nodes (`153` `QuantizeLinear` + `279` `DequantizeLinear`), **`279` INT8/UINT8 initializers** (`63` per-channel Conv weight scales), `calib_method=minmax`, `num_calib=64`, `calib_sha256=acf463d65966d16da6492dd1d37775e059ea80ab87ce9abaafc6f47d9bf32ef1`, `model_sha256=95afd3b0760a842912e03a5dc39c132592e69c6937893712ee1b344e1a733325`, manifest verified against `.manifest.json`.
* **Numerical Integrity:** `NaN`/`Inf` check passed (`nan_inf_detected = False`). Raw FP32 tensor parity (`PyTorch FP32` vs `ONNX FP32`): `max_abs_diff = 7.507e-03`, `mean_abs_diff = 1.798e-06`.

---

## 4. Benchmark Methodology

* **Apples-to-Apples Pipeline:** All backends consume identical `src.vision_core.preprocess()` (`640x640` letterbox, `BGR -> RGB`, `float32 / 255.0`, `NCHW`), share an identical `4`-thread CPU budget (`torch.set_num_threads(4)` and `intra_op_num_threads=4`), and decode raw outputs via `src.vision_core.postprocess_per_class_nms()`.
* **Reproducibility & Bias Control:** Fixed seed (`seed=42`), `10` untimed warmup iterations per backend, followed by **`5` shuffled passes** (`320` timed inferences per backend):
  - Trial 1: `ONNX Static INT8 -> ONNX FP32 -> PyTorch FP32`
  - Trial 2: `PyTorch FP32 -> ONNX FP32 -> ONNX Static INT8`
  - Trial 3: `ONNX FP32 -> PyTorch FP32 -> ONNX Static INT8`
  - Trial 4: `ONNX Static INT8 -> PyTorch FP32 -> ONNX FP32`
  - Trial 5: `PyTorch FP32 -> ONNX Static INT8 -> ONNX FP32`
* **Isolated Peak RSS & Pure Inference Timing:** Latency reflects pure `model(tensor)` / `session.run()` execution (`preprocess_mean_ms=3.379 ms`). Per-backend Peak RSS is measured in fresh single-backend spawned subprocesses (eliminating shared allocator interference).

---

## 5. Multi-Backend Summary & FP32 Results

| Backend | Size (MB) | Isolated Peak RSS (MB) | Mean ± Std (ms) | Median (ms) | P95 (ms) | FPS | Speedup vs PyTorch FP32 | mAP@50 | mAP@50:95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | 12.02 (`.pt`: 6.25) | 367.77 | 61.96 ± 11.08 | 59.83 | 78.14 | 16.14 | 1.00x | 0.6096 | 0.4613 | 0.7827 | 0.5042 |
| **ONNX FP32** | 12.24 | 355.30 | 35.14 ± 4.02 | 33.98 | 41.32 | 28.46 | 1.76x | 0.6096 | 0.4613 | 0.7827 | 0.5042 |
| **ONNX Static INT8** | 3.48 | 364.38 | 27.42 ± 2.46 | 26.89 | 32.18 | 36.47 | 2.26x | 0.6049 | 0.4599 | 0.7798 | 0.4945 |

* **ONNX FP32 Trial Means (ms):** `[33.63, 38.64, 34.84, 34.25, 34.33]` (inter-trial std: `2.00 ms`)
* **PyTorch FP32 Trial Means (ms):** `[56.67, 64.46, 58.52, 65.78, 64.39]` (inter-trial std: `4.08 ms`)
* **FP32 Numerical Parity:** `max_abs_diff=7.507e-03`, `mean_abs_diff=1.798e-06` -> identical `mAP@50` (`0.6096` vs `0.6096`) and `mAP@50:95` (`0.4613` vs `0.4613`).

---

## 6. ONNX Static INT8 Results

* **Model Footprint:** `3.48 MB` (`3.52x` smaller than ONNX FP32 `12.24 MB`, `-71.57%`; isolated Peak RSS `364.38 MB`).
* **Pure Inference Latency:** `27.42 ± 2.46 ms` (median `26.89 ms`, P95 `32.18 ms`, trial means `[25.76, 28.23, 26.97, 27.08, 29.07]`).
* **Throughput:** `36.47 FPS` (`2.26x` vs PyTorch FP32, `1.28x` vs ONNX FP32).
* **Detection Accuracy:** `mAP@50 = 0.6049`, `mAP@50:95 = 0.4599`, `Precision = 0.7798`, `Recall = 0.4945`.

---

## 7. Accuracy Comparison & Paired Bootstrap Statistical Significance (ONNX FP32 vs INT8)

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

* **Paired Image-Level Bootstrap (`N=64`, `1000` resamples, seed=`42`):**
  * `ΔmAP@50 = -0.47 pp` (95% CI: `[-3.25, +1.53] pp`, two-sided `p = 0.5235`)
  * `ΔmAP@50:95 = -0.14 pp` (95% CI: `[-1.57, +1.58] pp`, two-sided `p = 0.9391`)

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

## 8. Latency, Micro-Benchmarks & Quantization Sensitivity Analysis

| Metric | PyTorch FP32 | ONNX FP32 | ONNX Static INT8 | INT8 vs ONNX FP32 |
| :--- | :---: | :---: | :---: | :---: |
| **Model Size (MB)** | 12.02 | 12.24 | 3.48 | -71.57% (3.52x smaller) |
| **Isolated Peak RSS (MB)** | 367.77 | 355.30 | 364.38 | Process-isolated |
| **Mean Latency (ms)** | 61.96 | 35.14 | 27.42 | -21.97% (1.28x) |
| **Median Latency (ms)** | 59.83 | 33.98 | 26.89 | -20.87% |
| **P95 Latency (ms)** | 78.14 | 41.32 | 32.18 | -22.12% |
| **Throughput (FPS)** | 16.14 | 28.46 | 36.47 | +28.14% |
| **Postprocess NMS Mean (ms)** | 3.444 | 3.468 | 3.846 | Shared `vision_core` |

### 8.1 Dynamic Batching Throughput (`batch = 1 vs 4 vs 8`, Tuned ORT CPU)

| Batch Size | ONNX FP32 Batch Latency (FPS) | ONNX Static INT8 Batch Latency (FPS) | INT8 Latency / Image |
| :--- | :---: | :---: | :---: |
| `batch=1` | 28.68 ms (34.87 FPS) | 25.01 ms (39.98 FPS) | 25.01 ms |
| `batch=4` | 124.43 ms (32.15 FPS) | 109.91 ms (36.39 FPS) | 27.48 ms |
| `batch=8` | 266.79 ms (29.99 FPS) | 247.51 ms (32.32 FPS) | 30.94 ms |

### 8.2 ORT Intra-Op Thread Sweep (`ONNX Static INT8`, `ORT_SEQUENTIAL`, `inter_op=1`, CPU Arena Enabled)

| `intra_op_num_threads` | Mean Latency (ms) | P95 Latency (ms) | Throughput (FPS) |
| :---: | :---: | :---: | :---: |
| `1` | 52.79 | 55.90 | 18.94 |
| `2` | 33.94 | 36.34 | 29.46 |
| `4` | 24.85 | 27.53 | 40.24 |
| `8` | 23.64 | 26.67 | 42.30 |

### 8.3 Top 5 Slowest ONNX Operators (`ONNX Static INT8`, 5 Warm Profiled Frames — Cold Warmup Excluded)

| Operator (`op_name`) | Total Time (ms) | Mean / Frame (ms) | Share of Node Time | Invocations |
| :--- | :---: | :---: | :---: | :---: |
| `QLinearConv` | 48.53 | 9.71 | 30.16% | 315 |
| `DequantizeLinear` | 33.25 | 6.65 | 20.66% | 620 |
| `QuantizeLinear` | 12.71 | 2.54 | 7.90% | 345 |
| `Softmax` | 12.64 | 2.53 | 7.86% | 5 |
| `Mul` | 12.60 | 2.52 | 7.83% | 335 |

### 8.4 Per-Layer SQNR Sensitivity (`qdq_loss_debug`, FP32 vs Static INT8 QDQ)

Lowest-SQNR tensors (`matched=153`, evaluated across `8` real images) empirically identify neck/detect-head layers whose mixed `[0, 640]` coordinate and `[0, 1]` probability ranges suffer high quantization error, justifying excluding post-neck `/dfl/` and `/model.22/` fusion nodes from INT8.

| Tensor Name | Cumulative FP32 vs INT8 SQNR (dB) | Local Pre/Post QDQ SQNR (dB) |
| :--- | :---: | :---: |
| `/model.21/Slice_output_0` | 9.06 | 30.20 |
| `/model.8/Slice_output_0` | 9.12 | 32.76 |
| `/model.18/Slice_output_0` | 9.27 | 30.57 |
| `/model.6/Slice_output_0` | 9.36 | 36.38 |
| `/model.8/cv2/act/Mul_output_0` | 9.67 | 30.33 |
| `/model.7/act/Mul_output_0` | 10.00 | 29.67 |
| `/model.2/m.0/cv2/conv/Conv_output_0` | 10.36 | 29.96 |
| `/model.6/m.0/cv1/act/Mul_output_0` | 10.37 | 32.78 |
| `/model.4/Slice_output_0` | 10.65 | 36.56 |
| `/model.8/Concat_output_0` | 10.67 | 31.46 |

### 8.5 4-Way Quantization Ablation (`num_calib=64`, `[64:]`)

| Variant | Size (MB) | Mean Latency (ms) | FPS | mAP@50 | mAP@50:95 | ΔmAP@50:95 vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Per-Tensor MinMax QDQ** | 3.40 | 31.02 | 32.24 | 0.5739 | 0.4375 | -2.38 pp |
| **Per-Channel MinMax QDQ** | 3.48 | 27.42 | 36.47 | 0.6049 | 0.4599 | -0.14 pp |
| **Per-Channel Entropy QDQ** | 3.48 | 36.35 | 27.51 | 0.6049 | 0.4599 | -0.14 pp |
| **Per-Channel MinMax QOperator** | 3.37 | 30.22 | 33.09 | 0.6107 | 0.4592 | -0.21 pp |

---

## 9. Audit Log, Automated Testing & Known Limitations

* **Repository Bug & Security Audit:** See [`AUDIT.md`](../AUDIT.md) for the complete catalog of discovered defects, root causes, and regression-tested fixes.
* **Validation Gates:** Verified via `ruff check src tests benchmarks`, `mypy src`, `bandit -r src benchmarks`, `pytest --cov=src --cov-report=term-missing --cov-fail-under=85`, and `docker build`.
* **Remaining Limitations:**
  * **Hybrid CPU Thread Scheduling:** On hybrid Intel Core Ultra CPUs (`18` logical threads across P/E/LP-E cores), `SiLU` activations execute in FP32 between quantized `Conv` blocks under ORT `CPUExecutionProvider`, bounding single-stream INT8 vs ONNX FP32 wall-clock gains while cutting model size by **`3.52x`** (`12.24 MB -> 3.48 MB`) and accelerating inference vs PyTorch FP32 by **`2.26x`**.
  * **PTQ Accuracy Delta:** Static INT8 post-training quantization without QAT incurs `-0.47 pp` on `mAP@50` and `-0.14 pp` on `mAP@50:95` on `[64:]`.
  * **Per-Process Rate Limiter:** `InMemoryRateLimiter` tracks sliding windows per OS process; multi-worker deployments should back rate limiting with Redis.

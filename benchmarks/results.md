# EdgeVision-Bench — Reproducible Inference Benchmark Report

Generated (UTC): `2026-11-30T15:46:15.678632+00:00` | Git Commit: `cb58315566e2b0d580e544344f914cf121fa96dc`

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
| **Optional OpenVINO EP** | `active` |
| **ONNX / OpenCV / NumPy** | `1.23.2` / `5.1.0` / `2.5.3` |
| **Benchmark Orchestrator Peak RSS** | `7497.43 MB` |

---

## 2. Dataset & Calibration-Disjoint Split

* **Dataset:** `COCO val2017 (500-image stratified unseen split)` (`5000` source images)
* **Calibration vs. Evaluation Split:** Evaluation split `val2017 stratified (N=500, seed=42)` (`500` images) strictly disjoint from `64` calibration images (`coco128[:64]`).
* **Images Evaluated:** `500` real images (`500` foreground + `0` background no-object images)
* **Ground-Truth Instances:** `4904` unique bounding boxes across `80` active classes (out of `80` COCO classes)
* **Category Mapping:** Contiguous YOLO `0..79` class IDs verified and cross-referenced against official MS COCO `1..90` category IDs (`COCO80_TO_COCO91`)

---

## 3. Model Information, Provenance & Graph Verification

* **Base Weights:** `yolov8n.pt` (`imgsz=640x640`, `weights_sha256=f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`) | **Git Commit:** `cb58315566e2b0d580e544344f914cf121fa96dc`
* **PyTorch FP32 Verification:** Fused FP32 parameter memory = **`12.02 MB`** (`sum(numel * element_size)`, verified `torch.float32` across all parameters); checkpoint file on disk = `6.25 MB` (stored in FP16 on disk by Ultralytics).
* **ONNX FP32 Verification (`models/yolov8n_fp32.onnx`):** Opset `17`, `407` nodes, `127` `FLOAT` initializers, **`0` quantized ops**, SHA-256 `c7b6ac635af246e630ae931aa64458fab1eed000c94fe68bdc949e418092b3a5`.
* **ONNX Static INT8 Verification (`models/yolov8n_int8_static.onnx`):** Opset `17`, `839` QDQ graph nodes (`153` `QuantizeLinear` + `279` `DequantizeLinear`), **`279` INT8/UINT8 initializers** (`63` per-channel Conv weight scales), `calib_method=minmax`, `num_calib=64`, `calib_sha256=acf463d65966d16da6492dd1d37775e059ea80ab87ce9abaafc6f47d9bf32ef1`, `model_sha256=95afd3b0760a842912e03a5dc39c132592e69c6937893712ee1b344e1a733325`, manifest verified against `.manifest.json`.
* **Numerical Integrity:** `NaN`/`Inf` check passed (`nan_inf_detected = False`). Raw FP32 tensor parity (`PyTorch FP32` vs `ONNX FP32`): `max_abs_diff = 1.538e-02`, `mean_abs_diff = 1.742e-06`.

---

## 4. Benchmark Methodology

* **Apples-to-Apples Pipeline:** All backends consume identical `src.vision_core.preprocess()` (`640x640` letterbox, `BGR -> RGB`, `float32 / 255.0`, `NCHW`), share an identical `4`-thread CPU budget (`torch.set_num_threads(4)` and `intra_op_num_threads=4`), and decode raw outputs via `src.vision_core.postprocess_per_class_nms()`.
* **Reproducibility & Bias Control:** Fixed seed (`seed=42`), `10` untimed warmup iterations per backend, followed by **`3` shuffled passes** (`1500` timed inferences per backend):
  - Trial 1: `OpenVINO FP32 -> ONNX Static INT8 -> ONNX FP32 -> PyTorch FP32`
  - Trial 2: `PyTorch FP32 -> OpenVINO FP32 -> ONNX FP32 -> ONNX Static INT8`
  - Trial 3: `ONNX FP32 -> ONNX Static INT8 -> PyTorch FP32 -> OpenVINO FP32`
* **Isolated Peak RSS & Pure Inference Timing:** Latency reflects pure `model(tensor)` / `session.run()` execution (`preprocess_mean_ms=7.260 ms`). Per-backend Peak RSS is measured in fresh single-backend spawned subprocesses (eliminating shared allocator interference).

---

## 5. Multi-Backend Summary & FP32 Results

| Backend | Size (MB) | Isolated Peak RSS (MB) | Mean ± Std (ms) | Median (ms) | P95 (ms) | FPS | Speedup vs PyTorch FP32 | mAP@50 | mAP@50:95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | 12.02 (`.pt`: 6.25) | 367.27 | 58.82 ± 10.47 | 56.51 | 74.00 | 17.00 | 1.00x | 0.5326 | 0.3890 | 0.6268 | 0.4735 |
| **ONNX FP32** | 12.24 | 357.27 | 36.66 ± 3.33 | 36.08 | 41.38 | 27.28 | 1.60x | 0.5326 | 0.3890 | 0.6268 | 0.4735 |
| **ONNX Static INT8** | 3.48 | 364.54 | 28.46 ± 4.43 | 27.64 | 33.83 | 35.13 | 2.07x | 0.5195 | 0.3760 | 0.6117 | 0.4602 |
| **OpenVINO FP32** | 12.24 | 393.13 | 39.38 ± 5.54 | 37.90 | 49.55 | 25.39 | 1.49x | 0.5326 | 0.3890 | 0.6268 | 0.4735 |

* **ONNX FP32 Trial Means (ms):** `[36.05, 36.74, 37.19]` (inter-trial std: `0.57 ms`)
* **PyTorch FP32 Trial Means (ms):** `[56.75, 56.77, 62.95]` (inter-trial std: `3.57 ms`)
* **FP32 Numerical Parity:** `max_abs_diff=1.538e-02`, `mean_abs_diff=1.742e-06` -> identical `mAP@50` (`0.5326` vs `0.5326`) and `mAP@50:95` (`0.3890` vs `0.3890`).

---

## 6. ONNX Static INT8 Results

* **Model Footprint:** `3.48 MB` (`3.52x` smaller than ONNX FP32 `12.24 MB`, `-71.57%`; isolated Peak RSS `364.54 MB`).
* **Pure Inference Latency:** `28.46 ± 4.43 ms` (median `27.64 ms`, P95 `33.83 ms`, trial means `[28.21, 28.0, 29.18]`).
* **Throughput:** `35.13 FPS` (`2.07x` vs PyTorch FP32, `1.29x` vs ONNX FP32).
* **Detection Accuracy:** `mAP@50 = 0.5195`, `mAP@50:95 = 0.3760`, `Precision = 0.6117`, `Recall = 0.4602`.

---

## 7. Accuracy Comparison & Paired Bootstrap Statistical Significance (ONNX FP32 vs INT8)

> **Terminology Note:** Percentage-point (`pp`) differences report `100 * (INT8 - FP32)` on `[0, 1]` metrics, whereas relative percentage (`%`) changes report `100 * (INT8 - FP32) / FP32`.

| Metric | ONNX FP32 | ONNX Static INT8 | Absolute Delta (pp / count) | Relative Change (%) |
| :--- | :---: | :---: | :---: | :---: |
| **mAP@50** | 0.5326 | 0.5195 | -1.31 pp | -2.46% |
| **mAP@50:95** | 0.3890 | 0.3760 | -1.30 pp | -3.34% |
| **Precision (max-F1)** | 0.6268 | 0.6117 | -1.51 pp | -2.41% |
| **Recall (max-F1)** | 0.4735 | 0.4602 | -1.33 pp | -2.81% |
| **TP (`conf>=0.25, nms=0.45, IoU>=0.50`)** | 2180 (PT: 2180) | 2134 | -46 boxes | -2.11% |
| **FP (`conf>=0.25, nms=0.45, IoU>=0.50`)** | 980 (PT: 980) | 924 | -56 boxes | -5.71% |
| **FN (`conf>=0.25, nms=0.45, IoU>=0.50`)** | 2724 (PT: 2724) | 2770 | +46 boxes | +1.69% |

* **Paired Image-Level Bootstrap (`N=500` stratified `val2017` subset, `1000` resamples, seed=`42`):**
  * `ΔmAP@50 = -1.31 pp` (95% Bootstrap Percentile CI: `[-2.02, -0.63] pp`)
  * `ΔmAP@50:95 = -1.30 pp` (95% Bootstrap Percentile CI: `[-1.91, -0.72] pp`)

### Per-Class AP Breakdown (Top 15 Active Classes by Ground-Truth Instance Count)

| Class ID (COCO-91 ID) | Class Name | GT Boxes | FP32 AP@50 | INT8 AP@50 | FP32 AP@50:95 | INT8 AP@50:95 | INT8 vs FP32 AP@50:95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (`1`) | person | 1167 | 0.7425 | 0.7397 | 0.5084 | 0.5008 | -0.76 pp |
| `56` (`62`) | chair | 316 | 0.4715 | 0.4637 | 0.3246 | 0.3227 | -0.19 pp |
| `39` (`44`) | bottle | 224 | 0.4254 | 0.4142 | 0.2818 | 0.2764 | -0.54 pp |
| `73` (`84`) | book | 219 | 0.1973 | 0.2096 | 0.0917 | 0.0975 | +0.58 pp |
| `41` (`47`) | cup | 196 | 0.4753 | 0.4571 | 0.3350 | 0.3183 | -1.67 pp |
| `45` (`51`) | bowl | 161 | 0.5031 | 0.5011 | 0.3517 | 0.3443 | -0.74 pp |
| `2` (`3`) | car | 144 | 0.5280 | 0.5051 | 0.3467 | 0.3286 | -1.81 pp |
| `60` (`67`) | dining table | 123 | 0.4841 | 0.4867 | 0.3191 | 0.3250 | +0.59 pp |
| `40` (`46`) | wine glass | 74 | 0.3233 | 0.3181 | 0.2229 | 0.2235 | +0.06 pp |
| `43` (`49`) | knife | 74 | 0.1826 | 0.1693 | 0.1032 | 0.0906 | -1.26 pp |
| `46` (`52`) | banana | 73 | 0.4304 | 0.4168 | 0.2877 | 0.2573 | -3.04 pp |
| `26` (`31`) | handbag | 70 | 0.2119 | 0.1800 | 0.0852 | 0.0771 | -0.81 pp |
| `44` (`50`) | spoon | 69 | 0.0732 | 0.1075 | 0.0403 | 0.0435 | +0.32 pp |
| `50` (`56`) | broccoli | 65 | 0.4639 | 0.4489 | 0.2802 | 0.2721 | -0.81 pp |
| `51` (`57`) | carrot | 65 | 0.3901 | 0.4141 | 0.2605 | 0.2628 | +0.23 pp |

*(Full `80`-class AP breakdown is saved in `benchmarks/results.json`.)*

---

## 8. Latency, Micro-Benchmarks & Quantization Sensitivity Analysis

| Metric | PyTorch FP32 | ONNX FP32 | ONNX Static INT8 | OpenVINO FP32 | INT8 vs ONNX FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Model Size (MB)** | 12.02 | 12.24 | 3.48 | 12.24 | -71.57% (3.52x smaller) |
| **Isolated Peak RSS (MB)** | 367.27 | 357.27 | 364.54 | 393.13 | Process-isolated |
| **Mean Latency (ms)** | 58.82 | 36.66 | 28.46 | 39.38 | -22.37% (1.29x) |
| **Median Latency (ms)** | 56.51 | 36.08 | 27.64 | 37.90 | -23.39% |
| **P95 Latency (ms)** | 74.00 | 41.38 | 33.83 | 49.55 | -18.25% |
| **Throughput (FPS)** | 17.00 | 27.28 | 35.13 | 25.39 | +28.78% |
| **Postprocess NMS Mean (ms)** | 12.369 | 15.440 | 18.054 | 16.023 | Shared `vision_core` |

### 8.1 Dynamic Batching Throughput (`batch = 1 vs 4 vs 8`, Tuned ORT CPU)

| Batch Size | ONNX FP32 Batch Latency (FPS) | ONNX Static INT8 Batch Latency (FPS) | INT8 Latency / Image |
| :--- | :---: | :---: | :---: |
| `batch=1` | 29.24 ms (34.20 FPS) | 28.61 ms (34.95 FPS) | 28.61 ms |
| `batch=4` | 127.19 ms (31.45 FPS) | 110.52 ms (36.19 FPS) | 27.63 ms |
| `batch=8` | 299.03 ms (26.75 FPS) | 304.81 ms (26.25 FPS) | 38.10 ms |

### 8.2 ORT Intra-Op Thread Sweep (`ONNX Static INT8`, `ORT_SEQUENTIAL`, `inter_op=1`, CPU Arena Enabled)

| `intra_op_num_threads` | Mean Latency (ms) | P95 Latency (ms) | Throughput (FPS) |
| :---: | :---: | :---: | :---: |
| `1` | 60.95 | 64.54 | 16.41 |
| `2` | 34.52 | 37.51 | 28.97 |
| `4` | 29.26 | 31.55 | 34.18 |
| `8` | 28.54 | 31.94 | 35.03 |

### 8.3 Top 5 Slowest ONNX Operators (`ONNX Static INT8`, 5 Warm Profiled Frames — Cold Warmup Excluded)

*(Percentages reflect each operator's share of accumulated profiled node execution duration, not wall-clock frame time.)*

| Operator (`op_name`) | Total Time (ms) | Mean / Frame (ms) | Share of Accumulated Node Duration | Invocations |
| :--- | :---: | :---: | :---: | :---: |
| `QLinearConv` | 55.78 | 11.16 | 30.27% | 315 |
| `DequantizeLinear` | 37.07 | 7.41 | 20.12% | 620 |
| `Softmax` | 16.65 | 3.33 | 9.03% | 5 |
| `Mul` | 14.13 | 2.83 | 7.67% | 335 |
| `QuantizeLinear` | 14.11 | 2.82 | 7.66% | 345 |

### 8.4 Per-Layer SQNR Sensitivity (`qdq_loss_debug`, FP32 vs Static INT8 QDQ)

Lowest-SQNR tensors (`matched=153`, evaluated across `8` real images) empirically identify neck/detect-head layers whose mixed `[0, 640]` coordinate and `[0, 1]` probability ranges suffer high quantization error, justifying excluding post-neck `/dfl/` and `/model.22/` fusion nodes from INT8.

| Tensor Name | Cumulative FP32 vs INT8 SQNR (dB) | Local Pre/Post QDQ SQNR (dB) |
| :--- | :---: | :---: |
| `/model.18/Slice_output_0` | 8.82 | 31.25 |
| `/model.21/Slice_output_0` | 9.25 | 30.31 |
| `/model.8/cv2/act/Mul_output_0` | 9.32 | 30.50 |
| `/model.8/Slice_output_0` | 9.39 | 32.82 |
| `/model.6/Slice_output_0` | 9.41 | 36.09 |
| `/model.2/m.0/cv2/conv/Conv_output_0` | 10.16 | 29.53 |
| `/model.21/cv2/act/Mul_output_0` | 10.23 | 28.42 |
| `/model.7/act/Mul_output_0` | 10.24 | 29.88 |
| `/model.8/Concat_output_0` | 10.55 | 31.43 |
| `/model.4/Slice_output_0` | 10.62 | 36.31 |

### 8.5 4-Way Quantization Ablation (`num_calib=64`, `val2017 stratified (N=500, seed=42)`)

| Variant | Size (MB) | Mean Latency (ms) | FPS | mAP@50 | mAP@50:95 | ΔmAP@50:95 vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Per-Tensor MinMax QDQ** | 3.40 | 38.48 | 25.99 | 0.5038 | 0.3651 | -2.39 pp |
| **Per-Channel MinMax QDQ** | 3.48 | 28.46 | 35.13 | 0.5195 | 0.3760 | -1.30 pp |
| **Per-Channel Entropy QDQ** | 3.48 | 38.75 | 25.81 | 0.5195 | 0.3760 | -1.30 pp |
| **Per-Channel MinMax QOperator** | 3.37 | 32.87 | 30.43 | 0.5190 | 0.3778 | -1.12 pp |

---

## 9. Audit Log, Automated Testing & Known Limitations

* **Repository Bug & Security Audit:** See [`AUDIT.md`](../AUDIT.md) for the complete catalog of discovered defects, root causes, and regression-tested fixes.
* **Validation Gates:** Verified via `ruff check src tests benchmarks`, `mypy src`, `bandit -r src benchmarks`, `pytest --cov=src --cov-report=term-missing --cov-fail-under=85`, and `docker build`.
* **Remaining Limitations:**
  * **Hybrid CPU Thread Scheduling:** On hybrid Intel Core Ultra CPUs (`18` logical threads across P/E/LP-E cores), `SiLU` activations execute in FP32 between quantized `Conv` blocks under ORT `CPUExecutionProvider`, bounding single-stream INT8 vs ONNX FP32 wall-clock gains while cutting model size by **`3.52x`** (`12.24 MB -> 3.48 MB`) and accelerating inference vs PyTorch FP32 by **`2.07x`**.
  * **PTQ Accuracy Delta:** Static INT8 post-training quantization without QAT incurs `-1.31 pp` on `mAP@50` and `-1.30 pp` on `mAP@50:95` on `val2017 stratified (N=500, seed=42)`.
  * **Per-Process Rate Limiter:** `InMemoryRateLimiter` tracks sliding windows per OS process; multi-worker deployments should back rate limiting with Redis.

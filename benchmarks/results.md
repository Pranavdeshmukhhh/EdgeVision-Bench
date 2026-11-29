# EdgeVision-Bench — Reproducible COCO128 Benchmark & Audit Report

Generated (UTC): `2026-11-29T04:37:05.288824+00:00`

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
| **Peak Benchmark RSS** | `2261.88 MB` |

---

## 2. Dataset Information

* **Dataset:** `COCO128 (Ultralytics real validation subset)` (`datasets/coco128/images/train2017` + `labels/train2017`)
* **Images Evaluated:** `128` real images (`126` foreground images with objects + `2` background no-object images)
* **Ground-Truth Instances:** `929` unique bounding boxes across `71` active classes (out of `80` COCO classes; exact duplicate annotation rows in raw `coco128` label files are deduplicated via `np.unique` matching Ultralytics `verify_image_label`)
* **Category Mapping:** Contiguous YOLO `0..79` class IDs verified and cross-referenced against official MS COCO `1..90` category IDs (`COCO80_TO_COCO91`)

---

## 3. Model Information & Graph Verification

* **Base Weights:** `yolov8n.pt` (`imgsz=640x640`)
* **PyTorch FP32 Verification:** Layers fused (`yolo.fuse()`), forced `.float().eval()`, verified `next(model.parameters()).dtype == torch.float32` across every parameter tensor.
* **ONNX FP32 Verification (`models/yolov8n_fp32.onnx`):** Opset `17`, `263` nodes, `127` `FLOAT` initializers, **`0` quantized ops**.
* **ONNX Static INT8 Verification (`models/yolov8n_int8_static.onnx`):** Opset `17`, `681` total QDQ graph nodes (`161` `QuantizeLinear` + `287` `DequantizeLinear`), **`271` INT8/UINT8 quantized initializers**, calibrated over 64 real `coco128` letterboxed images.
* **Numerical Integrity:** `NaN`/`Inf` check passed on every output tensor (`nan_inf_detected = False`).

---

## 4. Benchmark Methodology

* **Apples-to-Apples Pipeline:** All three backends consume identical `src.vision_core.preprocess()` (`640x640` letterbox, `BGR -> RGB`, `float32 / 255.0`, `NCHW`) tensors and decode raw `(1, 84, 8400)` outputs via `src.vision_core.postprocess_per_class_nms()`.
* **Reproducibility & Bias Control:** Fixed seed (`seed=42`), `10` untimed warmup iterations per backend, followed by **`5` full passes** (`640` timed inferences per backend) with both backend order and image order shuffled per trial:
  - Trial 1: `ONNX Static INT8 -> ONNX FP32 -> PyTorch FP32`
  - Trial 2: `ONNX FP32 -> PyTorch FP32 -> ONNX Static INT8`
  - Trial 3: `PyTorch FP32 -> ONNX Static INT8 -> ONNX FP32`
  - Trial 4: `ONNX FP32 -> PyTorch FP32 -> ONNX Static INT8`
  - Trial 5: `ONNX FP32 -> ONNX Static INT8 -> PyTorch FP32`
* **Pure Inference Timing:** `mean_ms`, `std_ms`, `median_ms`, and `p95_ms` measure pure `model(tensor)` / `session.run()` execution via `time.perf_counter()`. Shared preprocessing averaged `4.337 ms/image`.
* **COCO Accuracy Protocol:** Evaluated with Ultralytics' validated 101-point `DetMetrics` + `DetectionValidator.match_predictions` (`conf_thres=0.001`, `iou_thres=0.70`, `max_det=300`, IoU `0.50:0.05:0.95`, COCO ascending `image_id` tie-breaking), plus exact `TP`/`FP`/`FN` counts at the deployment operating point (`conf_thres=0.25`, `iou_thres=0.50`).

---

## 5. Multi-Backend Summary & FP32 Results

| Backend | Size (MB) | Mean ± Std (ms) | Median (ms) | P95 (ms) | FPS | Speedup vs PyTorch FP32 | mAP@50 | mAP@50:95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | 6.25 | 51.72 ± 27.78 | 48.29 | 58.97 | 19.34 | 1.00x | 0.6107 | 0.4559 | 0.6541 | 0.5320 |
| **ONNX FP32** | 12.23 | 29.40 ± 17.85 | 26.38 | 36.29 | 34.01 | 1.76x | 0.6107 | 0.4559 | 0.6541 | 0.5320 |
| **ONNX Static INT8** | 3.38 | 26.97 ± 6.11 | 25.82 | 31.93 | 37.08 | 1.92x | 0.5806 | 0.4234 | 0.6524 | 0.4864 |

* **ONNX FP32 Trial Means (ms):** `[32.08, 28.47, 30.12, 26.49, 29.84]` (inter-trial std: `2.08 ms`, session RSS delta: `24.73 MB`)
* **PyTorch FP32 Trial Means (ms):** `[52.59, 49.77, 53.51, 50.55, 52.16]` (inter-trial std: `1.53 ms`, model RSS delta: `24.78 MB`)
* **FP32 Parity:** PyTorch FP32 and ONNX FP32 match to `0.0000` on `mAP@50` (`0.6107` vs `0.6107`) and `mAP@50:95` (`0.4559` vs `0.4559`).

---

## 6. ONNX Static INT8 Results

* **Model Footprint:** `3.38 MB` (`3.62x` smaller than ONNX FP32 `12.23 MB`, `-72.36%` relative size change; session RSS delta `6.63 MB`).
* **Pure Inference Latency:** `26.97 ± 6.11 ms` (median `25.82 ms`, P95 `31.93 ms`, trial means `[26.08, 26.86, 27.15, 26.1, 28.64]`).
* **Throughput:** `37.08 FPS` (`1.92x` vs PyTorch FP32, `1.09x` vs ONNX FP32).
* **Detection Accuracy:** `mAP@50 = 0.5806`, `mAP@50:95 = 0.4234`, `Precision = 0.6524`, `Recall = 0.4864`.

---

## 7. Accuracy Comparison (ONNX FP32 vs ONNX Static INT8)

> **Terminology Note:** Percentage-point (`pp`) differences report `100 * (INT8 - FP32)` on `[0, 1]` metrics, whereas relative percentage (`%`) changes report `100 * (INT8 - FP32) / FP32`.

| Metric | ONNX FP32 | ONNX Static INT8 | Absolute Delta (pp / count) | Relative Change (%) |
| :--- | :---: | :---: | :---: | :---: |
| **mAP@50** | 0.6107 | 0.5806 | -3.01 pp | -4.93% |
| **mAP@50:95** | 0.4559 | 0.4234 | -3.25 pp | -7.13% |
| **Precision (max-F1)** | 0.6541 | 0.6524 | -0.17 pp | -0.26% |
| **Recall (max-F1)** | 0.5320 | 0.4864 | -4.56 pp | -8.57% |
| **TP (`conf>=0.25, IoU>=0.50`)** | 464 (PT: 464) | 438 | -26 boxes | -5.60% |
| **FP (`conf>=0.25, IoU>=0.50`)** | 186 (PT: 186) | 196 | +10 boxes | +5.38% |
| **FN (`conf>=0.25, IoU>=0.50`)** | 465 (PT: 465) | 491 | +26 boxes | +5.59% |

### Per-Class AP Breakdown (Top 15 Classes by Ground-Truth Instance Count)

| Class ID (COCO-91 ID) | Class Name | GT Boxes | FP32 AP@50 | INT8 AP@50 | FP32 AP@50:95 | INT8 AP@50:95 | INT8 vs FP32 AP@50:95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (`1`) | person | 254 | 0.7649 | 0.7535 | 0.5385 | 0.5160 | -2.25 pp |
| `2` (`3`) | car | 46 | 0.2651 | 0.2512 | 0.1780 | 0.1542 | -2.38 pp |
| `41` (`47`) | cup | 36 | 0.4097 | 0.3912 | 0.2783 | 0.2482 | -3.01 pp |
| `56` (`62`) | chair | 35 | 0.4177 | 0.4130 | 0.2350 | 0.2242 | -1.08 pp |
| `73` (`84`) | book | 29 | 0.3073 | 0.2905 | 0.1608 | 0.1509 | -0.99 pp |
| `45` (`51`) | bowl | 28 | 0.6232 | 0.5955 | 0.4763 | 0.4817 | +0.54 pp |
| `51` (`57`) | carrot | 24 | 0.6210 | 0.5442 | 0.3942 | 0.3192 | -7.50 pp |
| `44` (`50`) | spoon | 22 | 0.3202 | 0.3126 | 0.1710 | 0.2037 | +3.27 pp |
| `77` (`88`) | teddy bear | 21 | 0.5853 | 0.5290 | 0.3843 | 0.3714 | -1.29 pp |
| `26` (`31`) | handbag | 19 | 0.1504 | 0.1774 | 0.0846 | 0.0939 | +0.93 pp |
| `25` (`28`) | umbrella | 18 | 0.7167 | 0.7123 | 0.4157 | 0.4312 | +1.55 pp |
| `39` (`44`) | bottle | 18 | 0.4195 | 0.4489 | 0.2492 | 0.2319 | -1.73 pp |
| `20` (`22`) | elephant | 17 | 0.8896 | 0.9225 | 0.6562 | 0.7245 | +6.83 pp |
| `14` (`16`) | bird | 16 | 0.8702 | 0.8183 | 0.5193 | 0.4825 | -3.68 pp |
| `40` (`46`) | wine glass | 16 | 0.4917 | 0.4547 | 0.3271 | 0.2946 | -3.25 pp |

*(Full 71-class AP breakdown is saved in `benchmarks/results.json`.)*

---

## 8. Latency & Footprint Comparison

| Metric | PyTorch FP32 | ONNX FP32 | ONNX Static INT8 | INT8 vs ONNX FP32 |
| :--- | :---: | :---: | :---: | :---: |
| **Model Size (MB)** | 6.25 | 12.23 | 3.38 | -72.36% (3.62x smaller) |
| **Mean Latency (ms)** | 51.72 | 29.40 | 26.97 | -8.27% (1.09x) |
| **Median Latency (ms)** | 48.29 | 26.38 | 25.82 | -2.12% |
| **P95 Latency (ms)** | 58.97 | 36.29 | 31.93 | -12.01% |
| **Throughput (FPS)** | 19.34 | 34.01 | 37.08 | +9.03% |
| **Postprocess NMS Mean (ms)** | 4.115 | 4.826 | 4.903 | Shared `vision_core` |

---

## 9. Detected Bugs (Repository Audit)

1. **Bug #1 (`src/vision_core.py:preprocess` & `src/app.py:/detect`):** Extreme aspect-ratio / 1px-thin valid images (e.g., `1 x 2000` PNG) caused `round(orig_h * scale) == 0`, raising unhandled `cv2.error: (-215:Assertion failed) inv_scale_x > 0` and crashing FastAPI `/detect` with `HTTP 500`.
2. **Bug #2 (`src/vision_core.py:_normalize_imgsz`):** Passing boolean `imgsz=True` or `(True, 640)` bypassed `isinstance(imgsz, int)` validation because `bool` subclasses `int` in Python, silently resizing to `1 x 1`.
3. **Bug #3 (`src/vision_core.py:postprocess_per_class_nms`):** `NaN` / `Inf` coordinates in raw model outputs bypassed `(w > 0) & (h > 0)` and `bx2 <= bx1` (`nan <= nan` is `False`), leaking `NaN` floats into `Detection` and failing strict JSON serialization (`Out of range float values are not JSON compliant: nan`).
4. **Bug #4 (`src/export_onnx.py:derive_export_paths` & `ensure_coco128_calib_dir`):** `derive_export_paths('..')` / `'.pt'` accepted dotfile/traversal stems (`models/.._fp32.onnx`), and passing a file path to `ensure_coco128_calib_dir()` crashed with unhandled `NotADirectoryError` on `target.iterdir()` or returned directories with `< 32` images.
5. **Bug #5 (`src/app.py:_decode_image_bgr`, `create_app` & `Dockerfile`):** Unbounded decoded pixel dimensions exposed `/detect` to compressed PNG decompression bombs; module-level `app = create_app()` eagerly allocated a ~35 MB ONNX Runtime session at `import src.app` time; and `Dockerfile` referenced legacy `libglib2.0-0` instead of Debian Trixie `libglib2.0-0t64`.
6. **Bug #6 (`src/export_onnx.py:quantize_fp32_to_int8_static` — caught during Stage 3/5 QDQ profiling):** Default `s8s8` QDQ without operator scoping quantized `SiLU` `Sigmoid` activations and mixed `[0, 640]` box / `[0, 1]` score scales in `/model.22/`, causing 2.3x x86 latency regression (`57.96 ms`) or score collapse if head fusion ops were quantized.

---

## 10. Root Causes

* **Bugs #1–#3:** Missing lower-bound clamping (`max(1, ...)`), Python `bool <: int` subtype semantics, and IEEE-754 `NaN` comparison semantics (`NaN <= x` is always `False`, `np.clip(NaN, ...)` propagates `NaN`).
* **Bug #4:** `pathlib.Path('..').stem` returns `'..'`, and `Path.exists()` returns `True` for regular files as well as directories.
* **Bug #5:** Compressed byte size (`<= 10 MiB`) does not bound uncompressed pixel count (`W * H * 3`); module-top `create_app()` ran `ONNXVisionEngine` eagerly during import.
* **Bug #6:** x86 AVX-VNNI `vpdpbusd` natively accelerates unsigned `u8` activations × signed `s8` weights (`QUInt8`/`QInt8`), whereas `SiLU` elementwise ops lack quantized CPU kernels in ONNX Runtime and add costly Q/DQ round-trips.

---

## 11. Fixes Applied

* Clamped `new_w = max(1, round(orig_w * scale))` and `new_h = max(1, round(orig_h * scale))` and rejected `bool` `imgsz` in `src/vision_core.py`.
* Added `np.isfinite(...)` pre-NMS filtering and `math.isfinite(...)` post-unletterbox checks in `src/vision_core.py`.
* Hardened `derive_export_paths()` against `.` / `..` / leading-dot stems and validated `target.is_dir()` + `>= 32` image count in `src/export_onnx.py`.
* Added `MAX_IMAGE_PIXELS = 33_554_432` guard in `_decode_image_bgr()`, switched default `create_app(model_path=None)` to thread-safe lazy autoloading on first request, and updated `Dockerfile` to `libglib2.0-0t64`.
* Scoped `quantize_static` to `QUInt8` activations + `QInt8` weights across `Conv`/`MatMul`/`Gemm`/`MaxPool`/`Concat`/`Split`/`Resize`/`Add` while excluding `/dfl/` and non-Conv `/model.22/` head coordinate ops.

---

## 12. Automated Test & Validation Summary

* Full `pytest --cov=src --cov-report=term-missing` suite in `tests/test_engine.py` passes with seeded RNG (`np.random.default_rng(42)`), covering unit, API security (`401`, `413`, `429`), per-class NMS overlap retention, dynamic stem derivation, deterministic ONNX Runtime inference, and regression tests for every bug above.
* `ruff check src tests benchmarks` passes with zero warnings/errors.

---

## 13. Remaining Known Limitations

* **Hybrid CPU Thread Scheduling:** On hybrid Intel Core Ultra CPUs (P-cores + E-cores + LP-E-cores) with default thread pools, tiny `yolov8n` (`3.15M` params) leaves limited compute-to-memory headroom between ONNX FP32 and ONNX Static INT8 QDQ (`SiLU` activations still execute in FP32 between quantized `Conv` blocks), though Static INT8 still reduces model size by **`3.62x`** (`12.23 MB -> 3.38 MB`) and accelerates inference vs PyTorch FP32 by **`1.92x`**.
* **Post-Training Quantization Recall Drop:** Static INT8 PTQ without Quantization-Aware Training (QAT) incurs `-3.01 pp` on `mAP@50` and `-3.25 pp` on `mAP@50:95` primarily from lower recall on small/occluded objects (`-4.56 pp`), while precision remains nearly unchanged (`-0.17 pp`).
* **Per-Process Rate Limiter:** `InMemoryRateLimiter` tracks sliding windows per OS process; multi-worker deployments should back rate limiting with Redis.

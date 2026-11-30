# Third-Party Notices & Licensing

The **EdgeVision-Bench** codebase (`src/`, `benchmarks/`, `tests/`) is released under the [MIT License](LICENSE). Third-party weights, datasets, and runtime dependencies remain under their respective upstream licenses and carry specific obligations summarized below.

---

## 1. Model Weights & Export Tooling

| Component | Upstream Project | License | Boundary & Compliance Note |
| :--- | :--- | :--- | :--- |
| **`ultralytics` / `yolov8n.pt`** | [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) | **AGPL-3.0** (or Ultralytics Commercial License) | Isolated strictly to offline export & evaluation (`requirements-bench.txt`). Excluded from `requirements.txt` and `Dockerfile`. Pretrained `yolov8n.pt` weights (and ONNX derivatives exported from them) are governed by AGPL-3.0 unless a separate commercial license is obtained; operators hosting derived models must satisfy AGPL-3.0 source-disclosure or licensing terms rather than baking third-party weights into proprietary images without compliance review. |

---

## 2. Evaluation & Calibration Dataset

| Dataset | Source | License | Boundary & Compliance Note |
| :--- | :--- | :--- | :--- |
| **MS COCO / COCO128** | [COCO Dataset](https://cocodataset.org/) / Ultralytics `coco128` subset | **CC BY 4.0** (annotations) + Flickr image terms | Used solely for offline quantization calibration (`[:64]`) and smoke evaluation (`[64:]`). Excluded from git tracking and production Docker images. |

---

## 3. Production Serving Dependencies (`requirements.txt`)

| Package | License | Role |
| :--- | :--- | :--- |
| `fastapi` | MIT | Synchronous threadpool REST routes and Pydantic validation |
| `uvicorn[standard]` | BSD-3-Clause | ASGI server with hardened keep-alive & concurrency flags |
| `onnxruntime` | MIT | CPU ONNX inference engine (`CPUExecutionProvider`) |
| `opencv-python-headless` | Apache-2.0 | Image decode (`cv2.imdecode`), fused SIMD `blobFromImage`, and `NMSBoxesBatched` |
| `numpy` | BSD-3-Clause | Tensor/box array math |
| `python-multipart` | Apache-2.0 | Multipart form upload parsing |

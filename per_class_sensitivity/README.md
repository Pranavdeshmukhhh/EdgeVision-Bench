# Class sensitivity

Python 3.12 with the repository serving dependencies and Pydantic 2. The analyzer is independent of ONNX Runtime, FastAPI, the model files and the benchmark runner.

```python
import json
from pathlib import Path
from per_class_sensitivity import analyze_coco

payload = json.loads(Path("web/src/example.json").read_text())
report = analyze_coco(**payload)
print(report.model_dump_json(indent=2))
```

POST the same object to `/api/v1/sensitivity/analyze` with the configured `X-API-Key`. The JSON body limit is 32 MiB. Use the same evaluation slice for both runs. Include every evaluated image, including negative images, in `ground_truth.images`. A missing prediction for an in-scope image means no detection. Predictions with unknown image or category IDs are rejected.

- `ground_truth` is a COCO instances object with unique image, annotation and category IDs. Supply absolute `[x,y,width,height]` boxes, annotation IDs, image IDs, category IDs and category names. Crowd regions are supported. The API rejects groups above 2,000 annotations for a single image and class.
- `fp32` and `int8` are arrays of COCO results with image_id, category_id, bbox and score. Convert live detector xyxy boxes and zero-based class indices to COCO xywh and category IDs before comparing with labeled instances. Use full score sweeps for AP. Already filtered detections yield truncated curves.
- `confidence` defaults to 0.25 and affects operating metrics only. Signed deltas are INT8 minus FP32. AP deltas have percentage-point units. All other shifts use fractions.
- AP uses the top 100 detections per image and category, stable score ordering, greedy matching per threshold, 101 interpolated recall points and ten IoUs from .50 to .95 inclusive. A crowd match uses intersection over detection area and is ignored if no regular match is available. Classes without non-crowd targets have null AP and recall and are excluded from macro mAP.
- At IoU ≥ .50, compute precision, recall and mean matched IoU after the score cut. Precision is zero with no eligible predictions. No TP means undefined mean IoU. Missed-object migrations use GT identities. Remaining FPs are paired in descending FP32 score order by best same-class, same-image IoU ≥ .50. Unpaired FPs are counted as added or removed.
- ECE uses all scored non-ignored detections at IoU .50, with duplicates counted as incorrect. Ten equal-width bins are left-inclusive, with 1.0 in the last bin. ECE is the count-weighted absolute difference between bin accuracy and confidence. Empty bins have null means. ECE is null for an empty set. Constant scores occupy one bin.

The summary endpoint reads the frozen results. Per-category differences use the recorded four-decimal AP values. The aggregate and its paired interval come directly from the benchmark comparison and bootstrap fields. Calibration cannot be reconstructed from aggregate AP.

The comparison endpoint accepts one multipart `file` and optional `conf_thres` and `iou_thres`. It uses the serving engine for INT8 and lazily warms a sibling FP32 engine. A trusted export manifest must identify per-channel QDQ and match the SHA-256 of both model files. Use immutable model mounts and restart after changing exports. New routes inherit authentication, rate limits, admission and body guards. The comparator performs two sequential runs with one decoded image. The profiler reports INT8 compute time only.

"""COCO bbox AP (101 recall points, maxDets=100) and operating-point drift."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum
from statistics import fmean
from typing import Any

import numpy as np

from .schemas import (
    Analysis,
    AnalysisRequest,
    Annotation,
    ClassResult,
    Metrics,
    Prediction,
    ReliabilityBin,
)

type Key = tuple[int, int]
type Match = tuple[Prediction, int | None, float]
_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def _iou(box: list[float], other: list[float], crowd: bool = False) -> float:
    x, y, w, h = box
    a, b, c, d = other
    area = max(0.0, min(x + w, a + c) - max(x, a)) * max(0.0, min(y + h, b + d) - max(y, b))
    union = w * h if crowd else w * h + c * d - area
    return min(1.0, area / union) if union > 0 else 0.0


def _match_image(
    gt: list[Annotation], predictions: list[Prediction], ranked: list[list[Match]]
) -> None:
    # At each threshold a non-crowd GT may be claimed once. Crowd matches
    # are reusable, lower priority and excluded from every denominator.
    used: list[set[int]] = [set() for _ in ranked]
    for pred in sorted(predictions, key=lambda p: -p.score)[:100]:
        candidates = sorted(
            ((_iou(pred.bbox, a.bbox), a.id) for a in gt if not a.iscrowd),
            key=lambda pair: -pair[0],
        )
        crowd = max((_iou(pred.bbox, a.bbox, True) for a in gt if a.iscrowd), default=0.0)
        for i, threshold in enumerate(_THRESHOLDS):
            for overlap, uid in candidates:
                if overlap >= threshold and uid not in used[i]:
                    used[i].add(uid)
                    ranked[i].append((pred, uid, overlap))
                    break
            else:
                if crowd < threshold:
                    ranked[i].append((pred, None, 0.0))


def _ap(matches: list[Match], support: int) -> float:
    ordered = sorted(matches, key=lambda m: -m[0].score)
    tp = np.cumsum([uid is not None for _, uid, _ in ordered], dtype=float)
    precision = tp / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(tp / support, np.linspace(0, 1, 101))
    return float(np.append(envelope, 0.0)[indices].mean())


def _calibration(matches: list[Match]) -> tuple[float | None, list[ReliabilityBin]]:
    buckets: list[list[Match]] = [[] for _ in range(10)]
    for match in matches:
        buckets[min(9, int(match[0].score * 10))].append(match)
    bins = []
    errors = []
    for i, bucket in enumerate(buckets):
        score = accuracy = None
        if bucket:
            score = fmean(p.score for p, _, _ in bucket)
            accuracy = fmean(uid is not None for _, uid, _ in bucket)
            errors.append(abs(score - accuracy) * len(bucket))
        bins.append(
            ReliabilityBin(
                low=i / 10,
                high=(i + 1) / 10,
                count=len(bucket),
                confidence=score,
                accuracy=accuracy,
            )
        )
    return (fsum(errors) / len(matches) if matches else None), bins


@dataclass
class _Evaluation:
    metrics: Metrics
    hits: set[int]
    errors: list[Prediction]


def _evaluate(
    images: list[int],
    truth: dict[Key, list[Annotation]],
    predictions: dict[Key, list[Prediction]],
    category: int,
    support: int,
    confidence: float,
) -> _Evaluation:
    ranked: list[list[Match]] = [[] for _ in _THRESHOLDS]
    for image in images:
        key = (category, image)
        _match_image(truth.get(key, []), predictions.get(key, []), ranked)
    ap = [_ap(matches, support) for matches in ranked] if support else []
    ece, bins = _calibration(ranked[0])
    active = [m for m in ranked[0] if m[0].score >= confidence]
    hits = {uid for _, uid, _ in active if uid is not None}
    overlaps = [overlap for _, uid, overlap in active if uid is not None]
    errors = [p for p, uid, _ in active if uid is None]
    metrics = Metrics(
        ap50=ap[0] if support else None,
        ap50_95=fmean(ap) if support else None,
        precision=len(hits) / len(active) if active else 0.0,
        recall=len(hits) / support if support else None,
        mean_iou=fmean(overlaps) if overlaps else None,
        tp=len(hits),
        fp=len(errors),
        fn=support - len(hits),
        ece=ece,
        reliability=bins,
    )
    return _Evaluation(metrics, hits, errors)


def _shared_fp(left: Sequence[Prediction], right: Sequence[Prediction]) -> int:
    """Associate false positives one-to-one within each image at IoU >= .50."""
    remaining: dict[int, list[Prediction]] = defaultdict(list)
    for pred in right:
        remaining[pred.image_id].append(pred)
    count = 0
    for pred in left:
        candidates = remaining[pred.image_id]
        best = max(
            ((_iou(pred.bbox, item.bbox), i) for i, item in enumerate(candidates)),
            default=(0.0, -1),
        )
        if best[0] >= 0.5:
            candidates.pop(best[1])
            count += 1
    return count


def _delta(a: float | None, b: float | None, scale: int = 1) -> float | None:
    return None if a is None or b is None else (b - a) * scale


def analyze(request: AnalysisRequest) -> Analysis:
    """Compare a validated pair without mutating inputs. All signed shifts are INT8 - FP32."""
    truth: dict[Key, list[Annotation]] = defaultdict(list)
    images: dict[int, set[int]] = defaultdict(set)
    support: dict[int, int] = defaultdict(int)
    for ann in request.ground_truth.annotations:
        truth[ann.category_id, ann.image_id].append(ann)
        support[ann.category_id] += 1 - ann.iscrowd
    groups: list[dict[Key, list[Prediction]]] = []
    for rows in (request.fp32, request.int8):
        group: dict[Key, list[Prediction]] = defaultdict(list)
        for pred in rows:
            group[pred.category_id, pred.image_id].append(pred)
            images[pred.category_id].add(pred.image_id)
        groups.append(group)

    classes = []
    for cat in request.ground_truth.categories:
        cid = cat.id
        first, second = (
            _evaluate(sorted(images[cid]), truth, group, cid, support[cid], request.confidence)
            for group in groups
        )
        shared = _shared_fp(first.errors, second.errors)
        a, b = first.metrics, second.metrics
        classes.append(
            ClassResult(
                category_id=cid,
                name=cat.name,
                support=support[cid],
                fp32=a,
                int8=b,
                delta_map_pp=_delta(a.ap50_95, b.ap50_95, 100),
                delta_ap50_pp=_delta(a.ap50, b.ap50, 100),
                delta_precision=b.precision - a.precision,
                delta_recall=_delta(a.recall, b.recall),
                iou_shift=_delta(a.mean_iou, b.mean_iou),
                ece_drift=_delta(a.ece, b.ece),
                fp_added=b.fp - shared,
                fp_removed=a.fp - shared,
                fn_added=len(first.hits - second.hits),
                fn_removed=len(second.hits - first.hits),
            )
        )
    left = [c.fp32.ap50_95 for c in classes if c.fp32.ap50_95 is not None]
    right = [c.int8.ap50_95 for c in classes if c.int8.ap50_95 is not None]
    fp32_map = fmean(left) if left else None
    int8_map = fmean(right) if right else None
    return Analysis(
        confidence=request.confidence,
        classes=classes,
        fp32_map=fp32_map,
        int8_map=int8_map,
        delta_map_pp=_delta(fp32_map, int8_map, 100),
    )


def analyze_coco(
    ground_truth: dict[str, Any],
    fp32: list[dict[str, Any]],
    int8: list[dict[str, Any]],
    confidence: float = 0.25,
) -> Analysis:
    """Entry point for decoded instances JSON and two COCO bbox result arrays."""
    return analyze(
        AnalysisRequest.model_validate(
            {
                "ground_truth": ground_truth,
                "fp32": fp32,
                "int8": int8,
                "confidence": confidence,
            }
        )
    )

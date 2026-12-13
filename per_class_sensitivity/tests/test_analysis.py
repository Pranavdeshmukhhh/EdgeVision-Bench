"""Hand-computable COCO cases, including disjoint FP/FN migrations."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from per_class_sensitivity import analyze_coco

BOX = [0, 0, 10, 10]
PRED = {"category_id": 7, "image_id": 3, "bbox": BOX, "score": 0.8}
GT = {
    "images": [{"id": 3}, {"id": 9}],
    "categories": [{"id": 7, "name": "car"}, {"id": 2, "name": "unused"}],
    "annotations": [{"category_id": 7, "image_id": 3, "bbox": BOX, "id": 0}],
}


def test_shift_ap_and_calibration():
    copy = deepcopy(GT)
    shifted = {**PRED, "bbox": [2, 0, 10, 10], "score": 0.6}
    report = analyze_coco(GT, [PRED], [shifted])
    row = report.classes[0]
    assert copy == GT
    assert row.fp32.ap50_95 == row.int8.ap50 == 1
    assert row.int8.ap50_95 == pytest.approx(0.4)
    assert row.delta_map_pp == report.delta_map_pp == pytest.approx(-60)
    assert row.iou_shift == pytest.approx(-1 / 3)
    assert row.ece_drift == pytest.approx(0.2)
    assert report.classes[1].fp32.ap50 is None
    assert report.fp32_map == 1


def test_empty_detections():
    row = analyze_coco(GT, [PRED], []).classes[0]
    assert row.int8.fn == row.fn_added == 1
    assert row.int8.recall == row.int8.ap50 == row.int8.precision == 0
    assert row.delta_precision == row.delta_recall == -1
    assert row.iou_shift is row.int8.ece is row.ece_drift is None
    assert len(row.int8.reliability) == 10
    assert all(b.count == 0 and b.confidence is None for b in row.int8.reliability)
    assert analyze_coco(GT, [], []).delta_map_pp == 0


@pytest.mark.parametrize(("score", "index"), [(0.0, 0), (0.5, 5), (1.0, 9)])
def test_constant_confidence_duplicate_and_endpoints(score, index):
    rows = [{**PRED, "score": score}] * 2
    row = analyze_coco(GT, rows, rows, confidence=0).classes[0]
    assert row.fp32.tp == row.fp32.fp == 1
    assert row.fp32.ece == abs(score - 0.5)
    assert row.fp32.reliability[index].accuracy == 0.5
    assert row.fp32.reliability[index].count == 2
    assert row.fp_added == row.fp_removed == 0


def test_migration_in_both_directions():
    gt = {
        **GT,
        "annotations": [*GT["annotations"], {**GT["annotations"][0], "id": 1, "image_id": 9}],
    }
    fp = {**PRED, "bbox": [70, 0, 10, 10]}
    row = analyze_coco(gt, [PRED, fp], [{**PRED, "image_id": 9}, {**fp, "image_id": 9}]).classes[0]
    assert row.fp_added == row.fp_removed == row.fn_added == row.fn_removed == 1
    assert row.fp32.ap50 == pytest.approx(51 / 101)


def test_crowd_is_reusable_and_unscored():
    gt = {**GT, "annotations": [{**GT["annotations"][0], "iscrowd": 1}]}
    report = analyze_coco(gt, [PRED, PRED], [{**PRED, "image_id": 9}])
    assert report.delta_map_pp is None
    assert report.classes[0].fp32.fp == 0
    assert report.classes[0].int8.fp == 1


def test_cutoff_is_separate_from_ap_and_ece():
    row = analyze_coco(GT, [PRED], [{**PRED, "score": 0.1}]).classes[0]
    assert row.delta_map_pp == 0
    assert row.int8.tp == 0
    assert row.int8.ece == pytest.approx(0.9)


def test_max_detections_per_image():
    negatives = [{**PRED, "bbox": [0, 20, 1, 1]}] * 100
    row = analyze_coco(GT, [*negatives, PRED], []).classes[0]
    assert row.fp32.fp == 100
    assert row.fp32.ap50 == 0


@pytest.mark.parametrize(
    "patch",
    [
        {"category_id": 99},
        {"image_id": 10},
        {"score": 1.1},
        {"score": float("nan")},
        {"bbox": [0, 0, 0, 10]},
        {"bbox": [0, 1, 2]},
        {"category_id": True},
        {"image_id": "3"},
        {"other": True},
        {"score": "0.7"},
    ],
)
def test_reject_invalid_detection(patch):
    with pytest.raises(ValidationError):
        analyze_coco(GT, [], [{**PRED, **patch}])


def test_missing_category_and_duplicates():
    with pytest.raises(ValidationError, match="category_id"):
        analyze_coco(GT, [{"image_id": 3, "bbox": BOX, "score": 1}], [])
    with pytest.raises(ValidationError, match="duplicate"):
        analyze_coco({**GT, "images": [{"id": 3}] * 2}, [], [])
    with pytest.raises(ValidationError, match="unknown category_id"):
        analyze_coco({**GT, "categories": [GT["categories"][1]]}, [], [])


def test_pathological_annotation_group_is_rejected():
    many = [{**GT["annotations"][0], "id": i} for i in range(2001)]
    with pytest.raises(ValidationError, match="too many annotations"):
        analyze_coco({**GT, "annotations": many}, [], [])

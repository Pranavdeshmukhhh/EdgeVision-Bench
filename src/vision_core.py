"""Unified YOLOv8 letterbox preprocessing and per-class NMS postprocessing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

LETTERBOX_PAD_VALUE: tuple[int, int, int] = (114, 114, 114)
MAX_NMS_CANDIDATES: int = 30_000

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)

COCO80_TO_COCO91: tuple[int, ...] = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
)


@dataclass(frozen=True, slots=True)
class LetterboxMeta:
    """Geometry metadata required to invert letterbox coordinates to original image space."""

    orig_shape: tuple[int, int]
    input_shape: tuple[int, int]
    scale: float
    pad: tuple[int, int]

    def __post_init__(self) -> None:
        for field_name, dims in (("orig_shape", self.orig_shape), ("input_shape", self.input_shape)):
            if (
                not isinstance(dims, tuple)
                or len(dims) != 2
                or any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in dims)
            ):
                raise ValueError(f"{field_name} must be a 2-tuple of positive ints, got {dims!r}")
        if (
            isinstance(self.scale, bool)
            or not isinstance(self.scale, (int, float))
            or not math.isfinite(self.scale)
            or self.scale <= 0.0
        ):
            raise ValueError(f"scale must be finite and > 0, got {self.scale!r}")
        if (
            not isinstance(self.pad, tuple)
            or len(self.pad) != 2
            or any(
                isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p)
                for p in self.pad
            )
        ):
            raise ValueError(f"pad must be a 2-tuple of finite numbers, got {self.pad!r}")


@dataclass(frozen=True, slots=True)
class Detection:
    """Single object detection mapped to original image pixel coordinates."""

    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": [round(v, 4) for v in self.bbox],
            "confidence": round(self.confidence, 6),
            "class_id": self.class_id,
            "class_name": self.class_name,
        }


def _normalize_imgsz(imgsz: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(imgsz, int) and not isinstance(imgsz, bool):
        if imgsz <= 0:
            raise ValueError(f"imgsz must be positive, got {imgsz}")
        return (imgsz, imgsz)
    if (
        isinstance(imgsz, tuple)
        and len(imgsz) == 2
        and isinstance(imgsz[0], int)
        and not isinstance(imgsz[0], bool)
        and isinstance(imgsz[1], int)
        and not isinstance(imgsz[1], bool)
    ):
        h, w = imgsz
        if h <= 0 or w <= 0:
            raise ValueError(f"imgsz dimensions must be positive, got {imgsz}")
        return (h, w)
    raise ValueError(f"imgsz must be int or (height, width) tuple, got {imgsz!r}")


def preprocess(
    image_bgr: np.ndarray,
    imgsz: int | tuple[int, int] = 640,
) -> tuple[np.ndarray, LetterboxMeta]:
    """Letterbox BGR uint8 image to NCHW float32 RGB tensor in [0.0, 1.0]."""
    if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr must be a 3-channel HWC numpy.ndarray")
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"image_bgr must have dtype uint8, got {image_bgr.dtype}")
    orig_h, orig_w = image_bgr.shape[:2]
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"image_bgr must be non-empty, got shape {image_bgr.shape}")

    target_h, target_w = _normalize_imgsz(imgsz)
    scale = min(target_h / orig_h, target_w / orig_w)
    new_w = max(1, round(orig_w * scale))
    new_h = max(1, round(orig_h * scale))

    if (orig_w, orig_h) != (new_w, new_h):
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image_bgr

    dw = (target_w - new_w) / 2.0
    dh = (target_h - new_h) / 2.0
    # +/- 0.1 avoids banker's rounding off-by-one when total padding is odd
    top = round(dh - 0.1)
    bottom = round(dh + 0.1)
    left = round(dw - 0.1)
    right = round(dw + 0.1)

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=LETTERBOX_PAD_VALUE
    )
    tensor = cv2.dnn.blobFromImage(
        padded,
        scalefactor=1.0 / 255.0,
        swapRB=True,
        crop=False,
    )

    meta = LetterboxMeta(
        orig_shape=(orig_h, orig_w),
        input_shape=(target_h, target_w),
        scale=scale,
        pad=(left, top),
    )
    return tensor, meta


def preprocess_batch(
    images_bgr: Sequence[np.ndarray],
    imgsz: int | tuple[int, int] = 640,
) -> tuple[np.ndarray, list[LetterboxMeta]]:
    """Preprocess a non-empty sequence of BGR images into a contiguous (B, 3, H, W) tensor."""
    if isinstance(images_bgr, np.ndarray):
        raise ValueError("images_bgr must be a sequence of 3D HWC uint8 images, not a numpy.ndarray")
    if not images_bgr:
        raise ValueError("images_bgr must contain at least one image")
    tensors: list[np.ndarray] = []
    metas: list[LetterboxMeta] = []
    for image_bgr in images_bgr:
        tensor, meta = preprocess(image_bgr, imgsz=imgsz)
        tensors.append(tensor)
        metas.append(meta)
    batch_tensor = np.ascontiguousarray(np.concatenate(tensors, axis=0), dtype=np.float32)
    return batch_tensor, metas


def _extract_prediction_matrix(raw_output: Any) -> np.ndarray:
    pred = raw_output[0] if isinstance(raw_output, (tuple, list)) else raw_output
    if hasattr(pred, "detach"):
        pred = pred.detach().cpu().numpy()
    arr = np.asarray(pred, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected single-image batch size 1, got shape {arr.shape}")
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] < 5:
        raise ValueError(
            f"Expected YOLOv8 prediction shape (1, 4+nc, anchors) or (4+nc, anchors), got {arr.shape}"
        )
    return arr


def postprocess_per_class_nms(
    raw_output: Any,
    meta: LetterboxMeta | None = None,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    max_det: int = 300,
    class_names: Sequence[str] = COCO_CLASSES,
    multi_label: bool = True,
) -> list[Detection]:
    """Decode raw YOLOv8 output and apply per-class NMS so distinct classes never suppress each other."""
    if not (0.0 <= conf_thres <= 1.0):
        raise ValueError(f"conf_thres must be in [0.0, 1.0], got {conf_thres}")
    if not (0.0 <= iou_thres <= 1.0):
        raise ValueError(f"iou_thres must be in [0.0, 1.0], got {iou_thres}")
    if not isinstance(max_det, int) or isinstance(max_det, bool) or max_det < 1:
        raise ValueError(f"max_det must be a positive integer >= 1, got {max_det!r}")

    pred = _extract_prediction_matrix(raw_output)
    expected_rows = 4 + len(class_names)
    if pred.shape[0] != expected_rows:
        raise ValueError(
            f"Expected YOLOv8 prediction rows 4 + len(class_names) = {expected_rows}, "
            f"got shape {pred.shape} (verify output is not transposed (1, anchors, 4+nc))."
        )
    num_anchors = pred.shape[1]
    if num_anchors == 0:
        return []

    boxes_cxcywh = pred[:4, :]
    class_scores = pred[4:, :]
    num_classes = class_scores.shape[0]

    if multi_label and num_classes > 1:
        cls_ids, anchor_ids = np.nonzero(class_scores > conf_thres)
        if anchor_ids.size == 0:
            return []
        scores = class_scores[cls_ids, anchor_ids]
        cx, cy, w, h = boxes_cxcywh[:, anchor_ids]
    else:
        safe_class_scores = np.where(np.isfinite(class_scores), class_scores, -np.inf)
        cls_ids = np.argmax(safe_class_scores, axis=0)
        scores = safe_class_scores[cls_ids, np.arange(num_anchors)]
        keep_mask = np.isfinite(scores) & (scores > conf_thres)
        if not np.any(keep_mask):
            return []
        cls_ids = cls_ids[keep_mask]
        scores = scores[keep_mask]
        cx, cy, w, h = boxes_cxcywh[:, keep_mask]

    valid_geom = (
        np.isfinite(cx)
        & np.isfinite(cy)
        & np.isfinite(w)
        & np.isfinite(h)
        & np.isfinite(scores)
        & (w > 0.0)
        & (h > 0.0)
    )
    if not np.any(valid_geom):
        return []
    cx, cy, w, h = cx[valid_geom], cy[valid_geom], w[valid_geom], h[valid_geom]
    scores = scores[valid_geom]
    cls_ids = cls_ids[valid_geom]

    if scores.size > MAX_NMS_CANDIDATES:
        top_idx = np.argsort(scores)[::-1][:MAX_NMS_CANDIDATES]
        cx, cy, w, h = cx[top_idx], cy[top_idx], w[top_idx], h[top_idx]
        scores = scores[top_idx]
        cls_ids = cls_ids[top_idx]

    x_tl = cx - 0.5 * w
    y_tl = cy - 0.5 * h
    with np.errstate(over="ignore"):
        finite_boxes = (
            np.isfinite(x_tl)
            & np.isfinite(y_tl)
            & np.isfinite(x_tl + w)
            & np.isfinite(y_tl + h)
        )
    if not np.any(finite_boxes):
        return []
    x_tl, y_tl, w, h = (
        x_tl[finite_boxes],
        y_tl[finite_boxes],
        w[finite_boxes],
        h[finite_boxes],
    )
    scores = scores[finite_boxes]
    cls_ids = cls_ids[finite_boxes]
    boxes_xywh = np.column_stack((x_tl, y_tl, w, h))

    nms_indices = cv2.dnn.NMSBoxesBatched(
        boxes_xywh.tolist(),
        scores.tolist(),
        cls_ids.tolist(),
        float(conf_thres),
        float(iou_thres),
    )
    kept = np.asarray(nms_indices, dtype=np.int64).reshape(-1)
    if kept.size == 0:
        return []

    kept = kept[np.argsort(scores[kept])[::-1]][:max_det]

    x1 = x_tl[kept].copy()
    y1 = y_tl[kept].copy()
    x2 = x1 + w[kept]
    y2 = y1 + h[kept]

    if meta is not None:
        pad_left, pad_top = meta.pad
        inv_scale = 1.0 / meta.scale
        orig_h, orig_w = meta.orig_shape
        x1 = np.clip((x1 - pad_left) * inv_scale, 0.0, float(orig_w))
        x2 = np.clip((x2 - pad_left) * inv_scale, 0.0, float(orig_w))
        y1 = np.clip((y1 - pad_top) * inv_scale, 0.0, float(orig_h))
        y2 = np.clip((y2 - pad_top) * inv_scale, 0.0, float(orig_h))

    detections: list[Detection] = []
    num_names = len(class_names)
    for idx_pos, k in enumerate(kept):
        bx1, by1, bx2, by2 = float(x1[idx_pos]), float(y1[idx_pos]), float(x2[idx_pos]), float(y2[idx_pos])
        if not (math.isfinite(bx1) and math.isfinite(by1) and math.isfinite(bx2) and math.isfinite(by2)):
            continue
        if bx2 <= bx1 or by2 <= by1:
            continue
        cid = int(cls_ids[k])
        cname = class_names[cid] if 0 <= cid < num_names else f"class_{cid}"
        detections.append(
            Detection(
                bbox=(bx1, by1, bx2, by2),
                confidence=float(scores[k]),
                class_id=cid,
                class_name=cname,
            )
        )
    return detections


def postprocess_batch_per_class_nms(
    raw_output: Any,
    metas: Sequence[LetterboxMeta | None],
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    max_det: int = 300,
    class_names: Sequence[str] = COCO_CLASSES,
    multi_label: bool = True,
) -> list[list[Detection]]:
    """Decode batched (B, 4+nc, anchors) YOLOv8 predictions with per-class NMS per image."""
    pred = raw_output[0] if isinstance(raw_output, (tuple, list)) else raw_output
    if hasattr(pred, "detach"):
        pred = pred.detach().cpu().numpy()
    arr = np.asarray(pred, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected batched 3D output (B, 4+nc, anchors), got {arr.shape}")
    if arr.shape[0] != len(metas):
        raise ValueError(
            f"Batch output size {arr.shape[0]} does not match metadata length {len(metas)}"
        )
    return [
        postprocess_per_class_nms(
            arr[i],
            meta=metas[i],
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_det=max_det,
            class_names=class_names,
            multi_label=multi_label,
        )
        for i in range(arr.shape[0])
    ]

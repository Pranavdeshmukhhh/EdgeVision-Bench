"""Generate side-by-side ONNX FP32 vs Static INT8 detection proof on held-out COCO128."""

from __future__ import annotations

import argparse
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app import ONNXVisionEngine

DEFAULT_HOLDOUT_IMAGE = Path("datasets/coco128/images/train2017/000000000532.jpg")
DEFAULT_FP32_MODEL = Path("models/yolov8n_fp32.onnx")
DEFAULT_INT8_MODEL = Path("models/yolov8n_int8_static.onnx")
DEFAULT_OUTPUT_PNG = Path("benchmarks/visual_diff.png")

HEADER_HEIGHT_PX = 56
DIVIDER_WIDTH_PX = 4

# High-contrast vibrant BGR palette indexed deterministically by class_id.
_CLASS_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (255, 165, 52),   # electric blue
    (129, 185, 16),   # emerald
    (59, 130, 246),   # vivid amber-orange (BGR)
    (246, 92, 139),   # violet
    (212, 182, 6),    # cyan
    (96, 72, 236),    # coral-pink
    (36, 191, 251),   # gold
    (168, 121, 56),   # teal
)


def class_color_bgr(class_id: int) -> tuple[int, int, int]:
    """Return a deterministic high-contrast BGR color for a given COCO class index."""
    return _CLASS_PALETTE_BGR[int(class_id) % len(_CLASS_PALETTE_BGR)]


def draw_detections_panel(
    image_bgr: np.ndarray,
    detections: Sequence[dict[str, Any]],
    header_title: str,
    header_subtitle: str,
    accent_bgr: tuple[int, int, int],
) -> np.ndarray:
    """Render bounding boxes, clamped label pills, and a clean metric header above the image."""
    img_h, img_w = image_bgr.shape[:2]
    panel = np.empty((img_h + HEADER_HEIGHT_PX, img_w, 3), dtype=np.uint8)
    panel[:HEADER_HEIGHT_PX, :, :] = (24, 19, 17)
    panel[:3, :, :] = accent_bgr
    panel[HEADER_HEIGHT_PX:, :, :] = image_bgr

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        panel,
        header_title,
        (14, 24),
        font,
        0.58,
        (245, 247, 250),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        header_subtitle,
        (14, 45),
        font,
        0.46,
        (178, 186, 198),
        1,
        cv2.LINE_AA,
    )

    canvas = panel[HEADER_HEIGHT_PX:, :, :]
    # Render larger background boxes first so foreground labels remain unobscured.
    ordered = sorted(
        detections,
        key=lambda d: max(0.0, float(d["bbox"][2]) - float(d["bbox"][0]))
        * max(0.0, float(d["bbox"][3]) - float(d["bbox"][1])),
        reverse=True,
    )
    for det in ordered:
        x1, y1, x2, y2 = (round(float(v)) for v in det["bbox"])
        x1 = max(0, min(img_w - 1, x1))
        x2 = max(0, min(img_w - 1, x2))
        y1 = max(0, min(img_h - 1, y1))
        y2 = max(0, min(img_h - 1, y2))
        if x2 <= x1 or y2 <= y1:
            continue

        color = class_color_bgr(int(det.get("class_id", 0)))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        label = f"{det['class_name']} {float(det['confidence']):.2f}"
        (txt_w, txt_h), baseline = cv2.getTextSize(label, font, 0.45, 1)
        pill_w = txt_w + 10
        pill_h = txt_h + baseline + 8

        pill_x1 = max(0, min(x1, img_w - pill_w))
        pill_x2 = min(img_w, pill_x1 + pill_w)
        if y1 - pill_h >= 0:
            pill_y1, pill_y2 = y1 - pill_h, y1
        else:
            pill_y1 = y1
            pill_y2 = min(img_h, y1 + pill_h)

        luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        text_color = (15, 17, 21) if luminance > 145.0 else (248, 250, 252)

        cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), color, -1)
        text_y = pill_y2 - baseline - 4
        cv2.putText(
            canvas,
            label,
            (pill_x1 + 5, text_y),
            font,
            0.45,
            text_color,
            1,
            cv2.LINE_AA,
        )

    return panel


def compose_side_by_side(
    left_panel: np.ndarray,
    right_panel: np.ndarray,
    divider_px: int = DIVIDER_WIDTH_PX,
) -> np.ndarray:
    """Concatenate left and right rendered panels with a thin dark divider."""
    if left_panel.shape[0] != right_panel.shape[0]:
        raise ValueError("Left and right panels must share identical pixel height.")
    divider = np.full((left_panel.shape[0], divider_px, 3), (48, 44, 40), dtype=np.uint8)
    return np.hstack([left_panel, divider, right_panel])


def _benchmark_pair(
    fp32_engine: ONNXVisionEngine,
    int8_engine: ONNXVisionEngine,
    image_bgr: np.ndarray,
    *,
    conf_thres: float,
    iou_thres: float,
    warmup: int,
    runs: int,
) -> tuple[list[dict[str, Any]], float, list[dict[str, Any]], float]:
    """Warm up and interleave both engines frame-by-frame to eliminate thermal skew."""
    for _ in range(max(0, warmup)):
        fp32_engine.predict_bgr(image_bgr, conf_thres=conf_thres, iou_thres=iou_thres)
        int8_engine.predict_bgr(image_bgr, conf_thres=conf_thres, iou_thres=iou_thres)

    fp32_times: list[float] = []
    int8_times: list[float] = []
    fp32_dets: list[dict[str, Any]] = []
    int8_dets: list[dict[str, Any]] = []
    for i in range(max(1, runs)):
        if i % 2 == 0:
            r1 = fp32_engine.predict_bgr(image_bgr, conf_thres=conf_thres, iou_thres=iou_thres)
            r2 = int8_engine.predict_bgr(image_bgr, conf_thres=conf_thres, iou_thres=iou_thres)
        else:
            r2 = int8_engine.predict_bgr(image_bgr, conf_thres=conf_thres, iou_thres=iou_thres)
            r1 = fp32_engine.predict_bgr(image_bgr, conf_thres=conf_thres, iou_thres=iou_thres)
        fp32_times.append(float(r1["inference_ms"]))
        int8_times.append(float(r2["inference_ms"]))
        fp32_dets = r1["detections"]
        int8_dets = r2["detections"]
    return fp32_dets, statistics.median(fp32_times), int8_dets, statistics.median(int8_times)


def generate_visual_diff(
    image_path: Path,
    fp32_model: Path,
    int8_model: Path,
    output_path: Path,
    *,
    conf_thres: float = 0.30,
    iou_thres: float = 0.45,
    warmup: int = 10,
    runs: int = 20,
) -> dict[str, Any]:
    """Run FP32 & Static INT8 ONNX engines on one image and save side-by-side proof PNG."""
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Unable to read input image: {image_path}")

    fp32_engine = ONNXVisionEngine(fp32_model)
    int8_engine = ONNXVisionEngine(int8_model)

    fp32_dets, fp32_ms, int8_dets, int8_ms = _benchmark_pair(
        fp32_engine,
        int8_engine,
        image_bgr,
        conf_thres=conf_thres,
        iou_thres=iou_thres,
        warmup=warmup,
        runs=runs,
    )

    fp32_mb = fp32_model.stat().st_size / (1024 * 1024)
    int8_mb = int8_model.stat().st_size / (1024 * 1024)

    left_panel = draw_detections_panel(
        image_bgr,
        fp32_dets,
        header_title=f"ONNX FP32: {fp32_mb:.2f} MB | {fp32_ms:.1f} ms",
        header_subtitle=f"{len(fp32_dets)} detections | Held-out COCO128 ({image_path.name})",
        accent_bgr=(235, 160, 52),
    )
    right_panel = draw_detections_panel(
        image_bgr,
        int8_dets,
        header_title=f"ONNX Static INT8: {int8_mb:.2f} MB | {int8_ms:.1f} ms",
        header_subtitle=(
            f"{len(int8_dets)} detections | {fp32_mb / int8_mb:.2f}x smaller vs FP32"
        ),
        accent_bgr=(129, 185, 16),
    )

    combined = compose_side_by_side(left_panel, right_panel)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), combined):
        raise OSError(f"Failed to write visual diff PNG to {output_path}")

    return {
        "image": str(image_path),
        "output": str(output_path),
        "fp32_mb": round(fp32_mb, 2),
        "fp32_ms": round(fp32_ms, 2),
        "fp32_detections": len(fp32_dets),
        "int8_mb": round(int8_mb, 2),
        "int8_ms": round(int8_ms, 2),
        "int8_detections": len(int8_dets),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate side-by-side ONNX FP32 vs Static INT8 detection visual diff PNG."
    )
    parser.add_argument("--image", type=Path, default=DEFAULT_HOLDOUT_IMAGE)
    parser.add_argument("--fp32-model", type=Path, default=DEFAULT_FP32_MODEL)
    parser.add_argument("--int8-model", type=Path, default=DEFAULT_INT8_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PNG)
    parser.add_argument("--conf-thres", type=float, default=0.30)
    parser.add_argument("--iou-thres", type=float, default=0.45)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=20)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = generate_visual_diff(
        image_path=args.image,
        fp32_model=args.fp32_model,
        int8_model=args.int8_model,
        output_path=args.output,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
        warmup=args.warmup,
        runs=args.runs,
    )
    print(summary)


if __name__ == "__main__":
    main()

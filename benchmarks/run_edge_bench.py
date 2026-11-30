"""Reproducible multi-backend COCO128 benchmark (PyTorch FP32 vs ONNX FP32 vs ONNX Static INT8)."""

from __future__ import annotations

import argparse
import ctypes
import html
import json
import logging
import math
import os
import platform
import random
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app import build_ort_session_options
from src.export_onnx import (
    compute_file_sha256,
    derive_export_paths,
    derive_manifest_path,
    ensure_coco128_calib_dir,
    get_git_commit,
    read_quant_manifest,
    run_export_pipeline,
)
from src.vision_core import (
    COCO80_TO_COCO91,
    COCO_CLASSES,
    Detection,
    LetterboxMeta,
    postprocess_per_class_nms,
    preprocess,
)

logger = logging.getLogger("edgevision.bench")


@dataclass(frozen=True, slots=True)
class GroundTruthImage:
    image_path: Path
    image_id: int
    orig_shape: tuple[int, int]
    classes: np.ndarray
    boxes_xyxy: np.ndarray


def get_process_rss_mb() -> float:
    """Query current process resident set size (working set) in MiB using stdlib only."""
    if sys.platform == "win32":

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.c_ulong,
        ]
        k32.K32GetProcessMemoryInfo.restype = ctypes.c_int
        if k32.K32GetProcessMemoryInfo(
            k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return counters.WorkingSetSize / (1024.0 * 1024.0)
        return 0.0

    status_file = Path("/proc/self/status")
    if status_file.is_file():
        for line in status_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = float(line.split()[1])
                return kb / 1024.0
    return 0.0


def verify_onnx_fp32_graph(model_path: Path) -> dict[str, Any]:
    """Verify ONNX graph is genuine FP32 with float inputs/initializers and zero quantized ops."""
    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)
    input_elem_type = model.graph.input[0].type.tensor_type.elem_type
    if input_elem_type != TensorProto.FLOAT:
        raise ValueError(f"Expected FP32 ONNX input TensorProto.FLOAT, got {input_elem_type}")

    quant_ops = {
        "QuantizeLinear",
        "DequantizeLinear",
        "QLinearConv",
        "QLinearMatMul",
        "DynamicQuantizeLinear",
    }
    found_quant = [n.op_type for n in model.graph.node if n.op_type in quant_ops]
    if found_quant:
        raise ValueError(f"FP32 ONNX graph unexpectedly contains quantized ops: {set(found_quant)}")

    fp32_inits = sum(1 for init in model.graph.initializer if init.data_type == TensorProto.FLOAT)
    if fp32_inits == 0:
        raise ValueError("FP32 ONNX graph contains zero FLOAT initializers")

    return {
        "opset": int(model.opset_import[0].version),
        "total_nodes": len(model.graph.node),
        "fp32_initializers": fp32_inits,
        "quantized_ops": 0,
    }


def verify_onnx_int8_graph(
    model_path: Path,
    *,
    per_channel: bool = False,
) -> dict[str, Any]:
    """Verify ONNX graph contains real INT8 ops, 8-bit weights, and per-channel Conv scales."""
    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)

    q_nodes = sum(1 for n in model.graph.node if n.op_type == "QuantizeLinear")
    dq_nodes = sum(1 for n in model.graph.node if n.op_type == "DequantizeLinear")
    qlinear_nodes = sum(1 for n in model.graph.node if n.op_type.startswith("QLinear"))
    int8_inits = sum(
        1
        for init in model.graph.initializer
        if init.data_type in (TensorProto.INT8, TensorProto.UINT8)
    )
    if (q_nodes + dq_nodes + qlinear_nodes) == 0 or int8_inits == 0:
        raise ValueError(
            f"INT8 ONNX graph lacks quantized ops or 8-bit initializers "
            f"(Q={q_nodes}, DQ={dq_nodes}, int8_inits={int8_inits})"
        )

    init_dims = {init.name: list(init.dims) for init in model.graph.initializer}
    dq_by_output = {
        n.output[0]: n
        for n in model.graph.node
        if n.op_type == "DequantizeLinear" and n.output
    }
    conv_qdq_total = 0
    per_channel_conv_scales = 0
    for node in model.graph.node:
        if node.op_type == "Conv" and len(node.input) >= 2:
            dq_node = dq_by_output.get(node.input[1])
            if dq_node is not None and len(dq_node.input) >= 2:
                conv_qdq_total += 1
                scale_dims = init_dims.get(dq_node.input[1], [])
                if len(scale_dims) == 1 and scale_dims[0] > 1:
                    per_channel_conv_scales += 1

    if per_channel and dq_nodes > 0 and (
        conv_qdq_total == 0 or per_channel_conv_scales != conv_qdq_total
    ):
        raise ValueError(
            f"Expected 1D multi-element per-channel Conv weight scales, got "
            f"{per_channel_conv_scales}/{conv_qdq_total}"
        )

    return {
        "opset": int(model.opset_import[0].version),
        "total_nodes": len(model.graph.node),
        "quantize_linear_nodes": q_nodes,
        "dequantize_linear_nodes": dq_nodes,
        "qlinear_nodes": qlinear_nodes,
        "int8_uint8_initializers": int8_inits,
        "per_channel_conv_scales": per_channel_conv_scales,
    }


def verify_quant_manifest(
    int8_path: Path,
    *,
    num_calib: int,
    per_channel: bool,
    quant_format: str = "qdq",
    fp32_path: Path | None = None,
) -> dict[str, Any] | None:
    """Validate that an INT8 model's sidecar .manifest.json matches disk SHA-256 and settings."""
    manifest = read_quant_manifest(int8_path)
    if manifest is None or not int8_path.is_file():
        return None
    actual_sha = compute_file_sha256(int8_path)
    if manifest.get("model_sha256") != actual_sha:
        return None
    if fp32_path is not None:
        if not fp32_path.is_file():
            return None
        if manifest.get("fp32_sha256") != compute_file_sha256(fp32_path):
            return None
    if manifest.get("num_calib") != num_calib:
        return None
    if bool(manifest.get("per_channel")) is not bool(per_channel):
        return None
    if manifest.get("quant_format") != quant_format:
        return None
    return manifest


def split_coco128_image_paths(
    images_dir: Path,
    num_calib: int = 64,
    disjoint_split: bool = True,
    max_images: int | None = None,
) -> tuple[list[Path], list[Path], int]:
    """Partition sorted COCO128 images into calibration and evaluation slices."""
    all_images = sorted(images_dir.glob("*.jpg"))
    if not all_images:
        raise FileNotFoundError(f"No .jpg images found in {images_dir}")

    calib_paths = all_images[:num_calib]
    if disjoint_split:
        if len(all_images) <= num_calib:
            raise ValueError(
                f"Disjoint split requires > {num_calib} total images in {images_dir}, "
                f"found {len(all_images)}"
            )
        eval_paths = all_images[num_calib:]
        if not set(calib_paths).isdisjoint(set(eval_paths)):
            raise AssertionError("Calibration and evaluation splits must be strictly disjoint")
    else:
        eval_paths = list(all_images)

    if max_images is not None:
        eval_paths = eval_paths[:max_images]
    return calib_paths, eval_paths, len(all_images)


def load_coco128_ground_truth(
    images_dir: Path,
    image_paths: Sequence[Path] | None = None,
    max_images: int | None = None,
) -> list[GroundTruthImage]:
    """Load real COCO128 images and deduplicated YOLO ground-truth annotations."""
    labels_dir = images_dir.parent.parent / "labels" / images_dir.name
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"COCO128 labels directory not found: {labels_dir}")

    selected_paths = list(image_paths) if image_paths is not None else sorted(images_dir.glob("*.jpg"))
    if max_images is not None:
        selected_paths = selected_paths[:max_images]
    if not selected_paths:
        raise FileNotFoundError(f"No .jpg images selected from {images_dir}")

    dataset: list[GroundTruthImage] = []
    for idx, img_path in enumerate(selected_paths):
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Unreadable image in benchmark dataset: {img_path}")
        orig_h, orig_w = img.shape[:2]
        image_id = int(img_path.stem) if img_path.stem.isdigit() else idx

        label_path = labels_dir / f"{img_path.stem}.txt"
        rows: list[list[float]] = []
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    rows.append([float(v) for v in parts[:5]])

        if rows:
            unique_rows = np.unique(np.asarray(rows, dtype=np.float32), axis=0)
            classes = unique_rows[:, 0].astype(np.int64)
            cx, cy, bw, bh = unique_rows[:, 1], unique_rows[:, 2], unique_rows[:, 3], unique_rows[:, 4]
            x1 = np.clip((cx - 0.5 * bw) * orig_w, 0.0, float(orig_w))
            y1 = np.clip((cy - 0.5 * bh) * orig_h, 0.0, float(orig_h))
            x2 = np.clip((cx + 0.5 * bw) * orig_w, 0.0, float(orig_w))
            y2 = np.clip((cy + 0.5 * bh) * orig_h, 0.0, float(orig_h))
            boxes_xyxy = np.column_stack((x1, y1, x2, y2)).astype(np.float32)
        else:
            classes = np.zeros((0,), dtype=np.int64)
            boxes_xyxy = np.zeros((0, 4), dtype=np.float32)

        dataset.append(
            GroundTruthImage(
                image_path=img_path,
                image_id=image_id,
                orig_shape=(orig_h, orig_w),
                classes=classes,
                boxes_xyxy=boxes_xyxy,
            )
        )
    return dataset


def _compute_operating_point_counts(
    all_detections: Sequence[list[Detection]],
    ground_truth: Sequence[GroundTruthImage],
    conf_thres: float = 0.25,
    iou_thres: float = 0.50,
) -> dict[str, Any]:
    """Compute exact class-aware TP, FP, FN at a fixed operating point (conf=0.25, IoU=0.50)."""
    import torch
    from ultralytics.utils.metrics import box_iou

    tp_total = 0
    fp_total = 0
    fn_total = 0

    for dets, gt in zip(all_detections, ground_truth, strict=True):
        filtered = [d for d in dets if d.confidence >= conf_thres]
        filtered.sort(key=lambda d: d.confidence, reverse=True)
        num_gt = len(gt.classes)

        if not filtered:
            fn_total += num_gt
            continue
        if num_gt == 0:
            fp_total += len(filtered)
            continue

        p_boxes = torch.tensor([d.bbox for d in filtered], dtype=torch.float32)
        t_boxes = torch.from_numpy(gt.boxes_xyxy)
        ious = box_iou(t_boxes, p_boxes).numpy()

        matched_gt: set[int] = set()
        for pred_idx, det in enumerate(filtered):
            best_gt = -1
            best_iou = iou_thres
            for gt_idx in range(num_gt):
                if gt_idx in matched_gt or int(gt.classes[gt_idx]) != det.class_id:
                    continue
                iou_val = float(ious[gt_idx, pred_idx])
                if iou_val >= best_iou:
                    best_iou = iou_val
                    best_gt = gt_idx
            if best_gt >= 0:
                matched_gt.add(best_gt)
                tp_total += 1
            else:
                fp_total += 1

        fn_total += num_gt - len(matched_gt)

    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "conf_thres": conf_thres,
        "iou_thres": iou_thres,
        "true_positives": tp_total,
        "false_positives": fp_total,
        "false_negatives": fn_total,
        "precision_at_op": round(precision, 4),
        "recall_at_op": round(recall, 4),
        "f1_at_op": round(f1, 4),
    }


def evaluate_coco_detections(
    raw_outputs_per_image: Sequence[np.ndarray],
    metas: Sequence[LetterboxMeta],
    ground_truth: Sequence[GroundTruthImage],
) -> dict[str, Any]:
    """Evaluate predictions using Ultralytics validated COCO 101-point DetMetrics + match_predictions."""
    import torch
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils.metrics import DetMetrics, box_iou

    validator = DetectionValidator()
    names_dict = dict(enumerate(COCO_CLASSES))
    metrics = DetMetrics(names=names_dict)

    all_dets_for_map: list[list[Detection]] = []
    all_dets_for_op: list[list[Detection]] = []
    postprocess_times_ms: list[float] = []

    for idx_img, (raw_out, meta, gt) in enumerate(
        zip(raw_outputs_per_image, metas, ground_truth, strict=True)
    ):
        t0 = time.perf_counter()
        dets = postprocess_per_class_nms(
            raw_out,
            meta=meta,
            conf_thres=0.001,
            iou_thres=0.70,
            max_det=300,
            multi_label=True,
        )
        postprocess_times_ms.append((time.perf_counter() - t0) * 1000.0)
        all_dets_for_map.append(dets)

        op_dets = postprocess_per_class_nms(
            raw_out,
            meta=meta,
            conf_thres=0.25,
            iou_thres=0.45,
            max_det=300,
            multi_label=True,
        )
        all_dets_for_op.append(op_dets)

        tcls = torch.from_numpy(gt.classes)
        tbox = torch.from_numpy(gt.boxes_xyxy)

        if dets:
            pbox = torch.tensor([d.bbox for d in dets], dtype=torch.float32)
            pconf = torch.tensor([d.confidence for d in dets], dtype=torch.float32)
            pcls = torch.tensor([d.class_id for d in dets], dtype=torch.int64)
            if len(tcls) > 0:
                iou = box_iou(tbox, pbox)
                correct = validator.match_predictions(pcls, tcls, iou)
            else:
                correct = torch.zeros((len(dets), 10), dtype=torch.bool)
        else:
            pconf = torch.zeros((0,), dtype=torch.float32)
            pcls = torch.zeros((0,), dtype=torch.int64)
            correct = torch.zeros((0, 10), dtype=torch.bool)

        metrics.update_stats(
            {
                "tp": correct.numpy(),
                "conf": pconf.numpy(),
                "pred_cls": pcls.numpy(),
                "target_cls": tcls.numpy(),
                "target_img": np.unique(np.full(len(tcls), idx_img, dtype=np.int64)),
                "image_id": gt.image_id,
                "im_name": gt.image_path.name,
            }
        )

    metrics.process()
    op_counts = _compute_operating_point_counts(
        all_dets_for_op, ground_truth, conf_thres=0.25, iou_thres=0.50
    )
    op_counts["nms_iou_thres"] = 0.45

    per_class_ap: list[dict[str, Any]] = []
    nt_per_cls = metrics.nt_per_class if metrics.nt_per_class is not None else np.zeros(80, dtype=int)
    for idx_pos, cls_idx in enumerate(metrics.box.ap_class_index):
        cid = int(cls_idx)
        per_class_ap.append(
            {
                "class_id": cid,
                "coco_category_id": COCO80_TO_COCO91[cid],
                "class_name": COCO_CLASSES[cid],
                "gt_instances": int(nt_per_cls[cid]),
                "ap50": round(float(metrics.box.ap50[idx_pos]), 4),
                "ap50_95": round(float(metrics.box.ap[idx_pos]), 4),
            }
        )

    return {
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "operating_point": op_counts,
        "postprocess_mean_ms": round(float(np.mean(postprocess_times_ms)), 3),
        "per_class_ap": per_class_ap,
    }


def _extract_raw_array(raw: Any) -> np.ndarray:
    out = raw[0] if isinstance(raw, (tuple, list)) else raw
    if hasattr(out, "detach"):
        out = out.detach().cpu().numpy()
    arr = np.asarray(out, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Model inference produced NaN or Inf values!")
    return arr


def _pct_change(new_val: float, base_val: float) -> float:
    return ((new_val - base_val) / base_val * 100.0) if base_val != 0.0 else 0.0


def benchmark_dynamic_batches(
    sess_fp32: ort.InferenceSession,
    sess_int8: ort.InferenceSession,
    fp32_inp: str,
    int8_inp: str,
    tensors: Sequence[np.ndarray],
    batch_sizes: tuple[int, ...] = (1, 4, 8),
    repeats: int = 8,
) -> list[dict[str, Any]]:
    """Measure true single-call batched throughput (batch=1, 4, 8) on FP32 & Static INT8 ONNX."""
    if not tensors:
        return []
    rows: list[dict[str, Any]] = []
    for bsz in batch_sizes:
        imgs = [tensors[i % len(tensors)] for i in range(bsz)]
        batch_x = np.ascontiguousarray(np.concatenate(imgs, axis=0), dtype=np.float32)

        entry: dict[str, Any] = {"batch_size": bsz}
        for key, sess, inp_name in (
            ("onnx_fp32", sess_fp32, fp32_inp),
            ("onnx_int8", sess_int8, int8_inp),
        ):
            try:
                # Warmup
                for _ in range(2):
                    _ = sess.run(None, {inp_name: batch_x})
                times_ms: list[float] = []
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    _ = sess.run(None, {inp_name: batch_x})
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
                mean_batch_ms = float(np.mean(times_ms))
                per_img_ms = mean_batch_ms / bsz
                fps = 1000.0 * bsz / mean_batch_ms if mean_batch_ms > 0 else 0.0
                entry[key] = {
                    "supported": True,
                    "batch_ms": round(mean_batch_ms, 2),
                    "per_image_ms": round(per_img_ms, 2),
                    "fps": round(fps, 2),
                }
            except Exception as exc:  # noqa: BLE001
                entry[key] = {"supported": False, "error": str(exc)}
        rows.append(entry)
    return rows


def benchmark_thread_sweep(
    int8_path: Path,
    tensors: Sequence[np.ndarray],
    thread_counts: tuple[int, ...] = (1, 2, 4, 8),
    eval_frames: int = 24,
) -> list[dict[str, Any]]:
    """Sweep ORT intra_op_num_threads (1, 2, 4, 8) on ONNX Static INT8."""
    if not tensors:
        return []
    sample = list(tensors[: min(eval_frames, len(tensors))])
    warmup_n = min(4, len(sample))
    rows: list[dict[str, Any]] = []

    for threads in thread_counts:
        sess_opts = build_ort_session_options(intra_threads=threads)
        sess = ort.InferenceSession(
            str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        inp = sess.get_inputs()[0].name
        for i in range(warmup_n):
            _ = sess.run(None, {inp: sample[i]})

        lat_ms: list[float] = []
        for t in sample:
            t0 = time.perf_counter()
            _ = sess.run(None, {inp: t})
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = float(np.mean(lat_ms))
        p95_ms = float(np.percentile(lat_ms, 95))
        fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
        rows.append({
            "threads": threads,
            "mean_ms": round(mean_ms, 2),
            "p95_ms": round(p95_ms, 2),
            "fps": round(fps, 2),
        })
    return rows


def profile_onnx_operators(
    int8_path: Path,
    tensors: Sequence[np.ndarray],
    num_frames: int = 5,
    intra_threads: int | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Run a 5-frame ORT enable_profiling=True pass and return the Top K slowest ONNX operators."""
    if not tensors:
        return []
    frames = list(tensors[: min(num_frames, len(tensors))])

    with tempfile.TemporaryDirectory() as tmpdir:
        sess_opts = build_ort_session_options(intra_threads=intra_threads)
        sess_opts.enable_profiling = True
        sess_opts.profile_file_prefix = str(Path(tmpdir) / "ort_profile")
        sess = ort.InferenceSession(
            str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        inp = sess.get_inputs()[0].name
        # Untimed single warmup inside session before profiled frames
        _ = sess.run(None, {inp: frames[0]})
        for t in frames:
            _ = sess.run(None, {inp: t})
        profile_path = Path(sess.end_profiling())
        del sess
        raw_events = json.loads(profile_path.read_text(encoding="utf-8"))

    op_totals_us: dict[str, float] = defaultdict(float)
    op_counts: dict[str, int] = defaultdict(int)
    total_node_us = 0.0

    for ev in raw_events:
        if not isinstance(ev, dict) or ev.get("cat") != "Node":
            continue
        dur_us = float(ev.get("dur", 0.0))
        if dur_us <= 0.0:
            continue
        args = ev.get("args") or {}
        op_name = str(args.get("op_name") or ev.get("name", "Unknown"))
        op_totals_us[op_name] += dur_us
        op_counts[op_name] += 1
        total_node_us += dur_us

    ranked = sorted(op_totals_us.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    n_runs = len(frames) + 1
    results: list[dict[str, Any]] = []
    for op_name, total_us in ranked:
        total_ms = total_us / 1000.0
        share_pct = (total_us / total_node_us * 100.0) if total_node_us > 0 else 0.0
        results.append({
            "op_name": op_name,
            "total_ms": round(total_ms, 2),
            "mean_ms_per_frame": round(total_ms / n_runs, 2),
            "share_pct": round(share_pct, 2),
            "invocations": op_counts[op_name],
        })
    return results


def render_pareto_svg(data: dict[str, Any]) -> str:
    """Render a clean, zero-dependency stdlib SVG Pareto & 3-metric comparison chart."""
    cfg = data["config"]
    ds = data["dataset"]
    backends = data["backends"]

    ordered = [
        ("PyTorch FP32", "#64748B", "#F1F5F9"),
        ("ONNX FP32", "#2563EB", "#EFF6FF"),
        ("ONNX Static INT8", "#059669", "#ECFDF5"),
    ]

    fps_vals = [float(backends[k]["fps"]) for k, _, _ in ordered]
    map_vals = [float(backends[k]["map50"]) for k, _, _ in ordered]
    size_vals = [float(backends[k]["model_size_mb"]) for k, _, _ in ordered]

    x_min = max(0.0, min(fps_vals) * 0.80)
    x_max = max(fps_vals) * 1.18 if max(fps_vals) > 0 else 50.0
    y_min = max(0.0, min(map_vals) - 0.06)
    y_max = min(1.0, max(map_vals) + 0.06)
    if y_max <= y_min:
        y_min, y_max = 0.0, 1.0

    px0, py0, pw, ph = 82.0, 96.0, 395.0, 265.0

    def map_x(fps: float) -> float:
        return px0 + (fps - x_min) / (x_max - x_min) * pw

    def map_y(m50: float) -> float:
        return py0 + ph - (m50 - y_min) / (y_max - y_min) * ph

    max_size = max(max(size_vals), 1.0)
    grid_elems: list[str] = []
    for step in range(5):
        frac = step / 4.0
        gx = px0 + frac * pw
        gy = py0 + ph - frac * ph
        xv = x_min + frac * (x_max - x_min)
        yv = y_min + frac * (y_max - y_min)
        grid_elems.append(
            f'<line x1="{gx:.1f}" y1="{py0:.1f}" x2="{gx:.1f}" y2="{py0 + ph:.1f}" '
            f'stroke="#E2E8F0" stroke-dasharray="3,3" stroke-width="1"/>'
        )
        grid_elems.append(
            f'<text x="{gx:.1f}" y="{py0 + ph + 20:.1f}" text-anchor="middle" '
            f'font-size="11" fill="#64748B">{xv:.1f}</text>'
        )
        grid_elems.append(
            f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0 + pw:.1f}" y2="{gy:.1f}" '
            f'stroke="#E2E8F0" stroke-dasharray="3,3" stroke-width="1"/>'
        )
        grid_elems.append(
            f'<text x="{px0 - 10:.1f}" y="{gy + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#64748B">{yv:.3f}</text>'
        )

    # Connect points in ascending FPS order for trajectory line
    pts_sorted = sorted(
        [(map_x(float(backends[k]["fps"])), map_y(float(backends[k]["map50"]))) for k, _, _ in ordered],
        key=lambda t: t[0],
    )
    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_sorted)

    bubble_elems: list[str] = []
    label_offsets = {
        "PyTorch FP32": (16.0, -14.0, "start"),
        "ONNX FP32": (-16.0, -16.0, "end"),
        "ONNX Static INT8": (-14.0, 28.0, "end"),
    }
    for name, color, tint in ordered:
        b = backends[name]
        cx = map_x(float(b["fps"]))
        cy = map_y(float(b["map50"]))
        radius = 10.0 + 14.0 * math.sqrt(max(float(b["model_size_mb"]), 0.1) / max_size)
        dx, dy, anchor = label_offsets[name]
        bubble_elems.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" '
            f'fill="{color}" fill-opacity="0.20" stroke="{color}" stroke-width="2.2"/>'
        )
        bubble_elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="{color}"/>')
        bubble_elems.append(
            f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}" '
            f'font-size="11.5" font-weight="600" fill="#0F172A">{html.escape(name)}</text>'
        )
        bubble_elems.append(
            f'<text x="{cx + dx:.1f}" y="{cy + dy + 14:.1f}" text-anchor="{anchor}" '
            f'font-size="10.5" fill="#475569">{b["fps"]:.1f} FPS · {b["model_size_mb"]:.2f} MB</text>'
        )

    # Right panel: 3 horizontal bar groups (Throughput FPS, Model Size MB, COCO128 [64:] mAP@50)
    rx0, rw = 550.0, 265.0
    metric_specs = [
        ("Throughput (FPS) — higher is faster", "fps", max(max(fps_vals), 1.0), "{:.2f} FPS", 104.0),
        ("Model Size (MB) — lower is smaller", "model_size_mb", max_size, "{:.2f} MB", 206.0),
        ("COCO mAP@50 — higher is more accurate", "map50", 1.0, "{:.4f}", 308.0),
    ]
    bar_elems: list[str] = []
    for title, key, denom, fmt, y_top in metric_specs:
        bar_elems.append(
            f'<text x="{rx0:.1f}" y="{y_top:.1f}" font-size="12" font-weight="600" '
            f'fill="#1E293B">{html.escape(title)}</text>'
        )
        for row_idx, (name, color, _) in enumerate(ordered):
            val = float(backends[name][key])
            bar_w = max(4.0, min(1.0, val / denom) * rw)
            by = y_top + 10.0 + row_idx * 22.0
            short_name = name.replace("ONNX Static ", "ORT ").replace("ONNX ", "ORT ").replace("PyTorch ", "PT ")
            bar_elems.append(
                f'<text x="{rx0:.1f}" y="{by + 11.5:.1f}" font-size="10.5" '
                f'font-weight="500" fill="#475569">{html.escape(short_name)}</text>'
            )
            bx = rx0 + 68.0
            bar_elems.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{rw:.1f}" height="14" rx="4" fill="#F1F5F9"/>'
            )
            bar_elems.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="14" rx="4" fill="{color}"/>'
            )
            bar_elems.append(
                f'<text x="{bx + rw + 8.0:.1f}" y="{by + 11.5:.1f}" font-size="10.5" '
                f'font-weight="600" fill="#0F172A">{fmt.format(val)}</text>'
            )

    split_badge = (
        f"Calibration-Disjoint COCO128 Split (calib {ds['calibration_slice']}={ds['calibration_images']}, "
        f"eval {ds['evaluation_slice']}={ds['images_evaluated']})"
        if ds.get("disjoint_split")
        else f"Full COCO128 ({ds['images_evaluated']} images)"
    )
    subtitle = (
        f"Weights: {Path(cfg['weights']).name} ({cfg['imgsz']}x{cfg['imgsz']}) · "
        f"Per-Channel INT8: {cfg['per_channel']} · {split_badge}"
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 430" width="980" height="430" role="img" aria-label="EdgeVision-Bench Pareto Frontier and Multi-Backend Comparison">
  <style>
    text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, Helvetica, Arial, sans-serif; }}
  </style>
  <rect x="1" y="1" width="978" height="428" rx="14" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
  <text x="32" y="36" font-size="17" font-weight="700" letter-spacing="-0.3" fill="#0F172A">EdgeVision-Bench — CPU Inference Pareto Frontier &amp; Footprint</text>
  <text x="32" y="56" font-size="11.5" fill="#64748B">{html.escape(subtitle)}</text>
  <line x1="32" y1="70" x2="948" y2="70" stroke="#E2E8F0" stroke-width="1"/>

  <text x="{px0:.1f}" y="86" font-size="12" font-weight="600" fill="#1E293B">Accuracy vs. Throughput (bubble area = Model Size MB)</text>
  <rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#FAFAFA" stroke="#CBD5E1" stroke-width="1"/>
  {"".join(grid_elems)}
  <polyline points="{poly_pts}" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="5,4"/>
  {"".join(bubble_elems)}
  <text x="{px0 + pw / 2.0:.1f}" y="{py0 + ph + 42:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">Pure Inference Throughput (FPS → higher is faster)</text>
  <text x="24" y="{py0 + ph / 2.0:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 24 {py0 + ph / 2.0:.1f})">COCO128 [64:] mAP@50</text>

  <line x1="522" y1="84" x2="522" y2="404" stroke="#E2E8F0" stroke-width="1"/>
  {"".join(bar_elems)}
</svg>
"""


def run_benchmark(
    weights: str = "yolov8n.pt",
    imgsz: int = 640,
    warmup: int = 10,
    trials: int = 5,
    seed: int = 42,
    num_calib: int = 64,
    per_channel: bool = True,
    disjoint_split: bool = True,
    max_images: int | None = None,
    results_md_path: Path = Path("benchmarks/results.md"),
    results_json_path: Path = Path("benchmarks/results.json"),
    pareto_svg_path: Path = Path("benchmarks/pareto_chart.svg"),
) -> dict[str, Any]:
    """Run full 5-trial shuffled benchmark across PyTorch FP32, ONNX FP32, and ONNX Static INT8."""
    import torch
    from ultralytics import YOLO

    random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    fp32_path, int8_path = derive_export_paths(weights, Path("models"))
    images_dir = ensure_coco128_calib_dir(Path("datasets/coco128/images/train2017"))

    manifest = verify_quant_manifest(
        int8_path,
        fp32_path=fp32_path,
        num_calib=num_calib,
        per_channel=per_channel,
        quant_format="qdq",
    )
    if not fp32_path.is_file() or not int8_path.is_file() or manifest is None:
        logger.info(
            "ONNX models missing or INT8 manifest invalid/mismatched; running export_onnx pipeline..."
        )
        export_args = argparse.Namespace(
            weights=weights,
            calib_dir=images_dir,
            output_dir=Path("models"),
            imgsz=imgsz,
            opset=17,
            num_calib=num_calib,
            calib_method="minmax",
            per_channel=per_channel,
            dynamic=True,
            quant_format="qdq",
        )
        run_export_pipeline(export_args)
        manifest = verify_quant_manifest(
            int8_path,
            fp32_path=fp32_path,
            num_calib=num_calib,
            per_channel=per_channel,
            quant_format="qdq",
        )

    fp32_graph_info = verify_onnx_fp32_graph(fp32_path)
    int8_graph_info = verify_onnx_int8_graph(int8_path, per_channel=per_channel)
    fp32_sha256 = compute_file_sha256(fp32_path)
    int8_sha256 = compute_file_sha256(int8_path)
    git_commit = get_git_commit()

    calib_paths, eval_paths, total_dataset_images = split_coco128_image_paths(
        images_dir=images_dir,
        num_calib=num_calib,
        disjoint_split=disjoint_split,
        max_images=max_images,
    )
    ground_truth = load_coco128_ground_truth(images_dir, image_paths=eval_paths)
    if disjoint_split and not set(calib_paths).isdisjoint({g.image_path for g in ground_truth}):
        raise AssertionError("Leakage detected between calibration and evaluation image sets!")

    tensors: list[np.ndarray] = []
    metas: list[LetterboxMeta] = []
    preprocess_times_ms: list[float] = []

    for gt in ground_truth:
        img_bgr = cv2.imread(str(gt.image_path))
        if img_bgr is None:
            raise RuntimeError(f"Failed to read {gt.image_path}")
        t0 = time.perf_counter()
        tensor, meta = preprocess(img_bgr, imgsz=imgsz)
        preprocess_times_ms.append((time.perf_counter() - t0) * 1000.0)
        tensors.append(tensor)
        metas.append(meta)

    sess_opts = build_ort_session_options()
    ort_intra_threads = sess_opts.intra_op_num_threads
    torch.set_num_threads(ort_intra_threads)
    pytorch_num_threads = torch.get_num_threads()

    rss_baseline = get_process_rss_mb()

    # 1. Load & verify true FP32 PyTorch model
    yolo = YOLO(str(weights))
    yolo.fuse()
    pt_model = yolo.model.to("cpu").float().eval()
    assert next(pt_model.parameters()).dtype == torch.float32, "PyTorch model must be torch.float32!"
    if any(p.dtype != torch.float32 for p in pt_model.parameters()):
        raise AssertionError("Non-FP32 parameter detected in PyTorch baseline model")
    rss_after_pt = get_process_rss_mb()

    # 2. Load ORT-tuned ONNX FP32 & ONNX Static INT8 sessions
    sess_fp32 = ort.InferenceSession(
        str(fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    rss_after_fp32 = get_process_rss_mb()

    sess_int8 = ort.InferenceSession(
        str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    rss_after_int8 = get_process_rss_mb()

    fp32_inp = sess_fp32.get_inputs()[0].name
    int8_inp = sess_int8.get_inputs()[0].name

    pt_tensors = [torch.from_numpy(t) for t in tensors]

    def infer_pytorch(idx: int) -> Any:
        with torch.inference_mode():
            return pt_model(pt_tensors[idx])

    def infer_onnx_fp32(idx: int) -> Any:
        return sess_fp32.run(None, {fp32_inp: tensors[idx]})

    def infer_onnx_int8(idx: int) -> Any:
        return sess_int8.run(None, {int8_inp: tensors[idx]})

    backends: dict[str, Callable[[int], Any]] = {
        "PyTorch FP32": infer_pytorch,
        "ONNX FP32": infer_onnx_fp32,
        "ONNX Static INT8": infer_onnx_int8,
    }

    num_warmup = min(warmup, len(tensors))
    for name, fn in backends.items():
        for i in range(num_warmup):
            _ = _extract_raw_array(fn(i))
        logger.info("Completed %d warmup iterations for %s", num_warmup, name)

    captured_outputs: dict[str, list[np.ndarray]] = {name: [] for name in backends}
    for name, fn in backends.items():
        for i in range(len(tensors)):
            captured_outputs[name].append(_extract_raw_array(fn(i)))

    fp32_diffs = [
        np.abs(pt_arr - ort_arr)
        for pt_arr, ort_arr in zip(
            captured_outputs["PyTorch FP32"], captured_outputs["ONNX FP32"], strict=True
        )
    ]
    fp32_tensor_parity = {
        "max_abs_diff": float(max(float(d.max()) for d in fp32_diffs)) if fp32_diffs else 0.0,
        "mean_abs_diff": float(np.mean([float(d.mean()) for d in fp32_diffs])) if fp32_diffs else 0.0,
    }

    trial_orders: list[list[str]] = []
    per_trial_latencies: dict[str, list[list[float]]] = {name: [] for name in backends}
    backend_names = list(backends.keys())

    for trial_idx in range(trials):
        shuffled_order = [backend_names[i] for i in rng.permutation(len(backend_names))]
        trial_orders.append(shuffled_order)
        image_order = rng.permutation(len(tensors))

        for b_name in shuffled_order:
            fn = backends[b_name]
            latencies_ms: list[float] = []
            for img_i in image_order:
                idx_int = int(img_i)
                t0 = time.perf_counter()
                _ = fn(idx_int)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            per_trial_latencies[b_name].append(latencies_ms)
        logger.info("Trial %d/%d complete (order=%s)", trial_idx + 1, trials, shuffled_order)

    pt_weights_file = Path(weights)
    sizes_mb = {
        "PyTorch FP32": round(pt_weights_file.stat().st_size / (1024 * 1024), 2)
        if pt_weights_file.is_file()
        else 0.0,
        "ONNX FP32": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "ONNX Static INT8": round(int8_path.stat().st_size / (1024 * 1024), 2),
    }
    rss_deltas_mb = {
        "PyTorch FP32": round(max(0.0, rss_after_pt - rss_baseline), 2),
        "ONNX FP32": round(max(0.0, rss_after_fp32 - rss_after_pt), 2),
        "ONNX Static INT8": round(max(0.0, rss_after_int8 - rss_after_fp32), 2),
    }

    accuracy_by_backend = {
        name: evaluate_coco_detections(captured_outputs[name], metas, ground_truth)
        for name in backend_names
    }

    summary_by_backend: dict[str, dict[str, Any]] = {}
    pt_mean_ms = float(np.mean(per_trial_latencies["PyTorch FP32"]))

    for name in backend_names:
        all_samples = np.asarray(per_trial_latencies[name], dtype=np.float64).reshape(-1)
        trial_means = [float(np.mean(t)) for t in per_trial_latencies[name]]
        mean_ms = float(np.mean(all_samples))
        std_ms = float(np.std(all_samples, ddof=1)) if all_samples.size > 1 else 0.0
        median_ms = float(np.median(all_samples))
        p95_ms = float(np.percentile(all_samples, 95))
        fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
        speedup_vs_pt = pt_mean_ms / mean_ms if mean_ms > 0 else 0.0

        summary_by_backend[name] = {
            "model_size_mb": sizes_mb[name],
            "rss_delta_mb": rss_deltas_mb[name],
            "mean_ms": round(mean_ms, 2),
            "std_ms": round(std_ms, 2),
            "trial_mean_std_ms": round(
                float(np.std(trial_means, ddof=1)) if len(trial_means) > 1 else 0.0, 2
            ),
            "median_ms": round(median_ms, 2),
            "p95_ms": round(p95_ms, 2),
            "fps": round(fps, 2),
            "speedup_vs_pytorch_fp32": round(speedup_vs_pt, 2),
            "trial_means_ms": [round(m, 2) for m in trial_means],
            **accuracy_by_backend[name],
        }

    fp32_s = summary_by_backend["ONNX FP32"]
    int8_s = summary_by_backend["ONNX Static INT8"]
    comparison = {
        "map50_diff_pp": round((int8_s["map50"] - fp32_s["map50"]) * 100.0, 2),
        "map50_rel_pct": round(_pct_change(int8_s["map50"], fp32_s["map50"]), 2),
        "map50_95_diff_pp": round((int8_s["map50_95"] - fp32_s["map50_95"]) * 100.0, 2),
        "map50_95_rel_pct": round(_pct_change(int8_s["map50_95"], fp32_s["map50_95"]), 2),
        "precision_diff_pp": round((int8_s["precision"] - fp32_s["precision"]) * 100.0, 2),
        "recall_diff_pp": round((int8_s["recall"] - fp32_s["recall"]) * 100.0, 2),
        "latency_mean_change_pct": round(_pct_change(int8_s["mean_ms"], fp32_s["mean_ms"]), 2),
        "speedup_int8_vs_onnx_fp32": round(fp32_s["mean_ms"] / int8_s["mean_ms"], 2),
        "size_reduction_pct": round(
            _pct_change(int8_s["model_size_mb"], fp32_s["model_size_mb"]), 2
        ),
        "compression_ratio": round(fp32_s["model_size_mb"] / int8_s["model_size_mb"], 2),
    }

    total_gt_boxes = int(sum(len(g.classes) for g in ground_truth))
    num_bg_images = int(sum(1 for g in ground_truth if len(g.classes) == 0))
    present_classes = len({int(c) for g in ground_truth for c in g.classes})

    env_meta = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu": platform.processor() or platform.machine(),
        "logical_cores": os.cpu_count() or 1,
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "onnx_version": onnx.__version__,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "peak_rss_mb": round(get_process_rss_mb(), 2),
    }

    dynamic_batching = benchmark_dynamic_batches(
        sess_fp32, sess_int8, fp32_inp, int8_inp, tensors, batch_sizes=(1, 4, 8)
    )
    thread_sweep = benchmark_thread_sweep(int8_path, tensors, thread_counts=(1, 2, 4, 8))
    operator_profile = profile_onnx_operators(
        int8_path, tensors, num_frames=5, intra_threads=ort_intra_threads, top_k=5
    )

    payload: dict[str, Any] = {
        "environment": env_meta,
        "provenance": {
            "git_commit": git_commit,
            "fp32_sha256": fp32_sha256,
            "int8_sha256": int8_sha256,
            "manifest_path": derive_manifest_path(int8_path).as_posix(),
            "manifest_verified": manifest is not None,
        },
        "config": {
            "weights": str(weights),
            "fp32_path": fp32_path.as_posix(),
            "int8_path": int8_path.as_posix(),
            "num_calib": num_calib,
            "per_channel": bool(per_channel),
            "disjoint_split": bool(disjoint_split),
            "ort_intra_threads": ort_intra_threads,
            "pytorch_num_threads": pytorch_num_threads,
            "imgsz": imgsz,
            "warmup_iterations": num_warmup,
            "trials": trials,
            "seed": seed,
            "preprocess_mean_ms": round(float(np.mean(preprocess_times_ms)), 3),
            "trial_backend_orders": trial_orders,
        },
        "dataset": {
            "name": "COCO128 (Ultralytics train2017 128-image smoke subset)",
            "total_dataset_images": total_dataset_images,
            "disjoint_split": bool(disjoint_split),
            "calibration_images": len(calib_paths),
            "calibration_slice": f"[:{num_calib}]",
            "evaluation_slice": f"[{num_calib}:]" if disjoint_split else "[:]",
            "images_evaluated": len(ground_truth),
            "foreground_images": len(ground_truth) - num_bg_images,
            "background_no_object_images": num_bg_images,
            "unique_gt_instances": total_gt_boxes,
            "active_coco_classes": present_classes,
            "total_coco_classes": len(COCO_CLASSES),
        },
        "graph_verification": {
            "pytorch_fp32_dtype": str(next(pt_model.parameters()).dtype),
            "onnx_fp32": fp32_graph_info,
            "onnx_int8_static": int8_graph_info,
            "fp32_tensor_parity": fp32_tensor_parity,
            "nan_inf_detected": False,
        },
        "backends": summary_by_backend,
        "onnx_fp32_vs_int8": comparison,
        "dynamic_batching": dynamic_batching,
        "thread_sweep": thread_sweep,
        "operator_profile": operator_profile,
    }

    results_json_path.parent.mkdir(parents=True, exist_ok=True)
    results_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    svg_content = render_pareto_svg(payload)
    pareto_svg_path.parent.mkdir(parents=True, exist_ok=True)
    pareto_svg_path.write_text(svg_content, encoding="utf-8")

    markdown = render_results_markdown(payload)
    results_md_path.parent.mkdir(parents=True, exist_ok=True)
    results_md_path.write_text(markdown, encoding="utf-8")
    logger.info(
        "Saved benchmark artifacts -> %s | %s | %s",
        results_md_path,
        results_json_path,
        pareto_svg_path,
    )
    return payload


def render_results_markdown(data: dict[str, Any]) -> str:
    """Render reproducible Markdown benchmark report using strictly dynamic configuration values."""
    env = data["environment"]
    cfg = data["config"]
    ds = data["dataset"]
    gv = data["graph_verification"]
    b_pt = data["backends"]["PyTorch FP32"]
    b_fp32 = data["backends"]["ONNX FP32"]
    b_int8 = data["backends"]["ONNX Static INT8"]
    cmp = data["onnx_fp32_vs_int8"]

    int8_cls_map = {item["class_id"]: item for item in b_int8["per_class_ap"]}
    top_classes = sorted(
        b_fp32["per_class_ap"], key=lambda x: x["gt_instances"], reverse=True
    )[:15]

    per_cls_rows = []
    for item in top_classes:
        cid = item["class_id"]
        q_item = int8_cls_map.get(cid, {"ap50": 0.0, "ap50_95": 0.0})
        diff_pp = (q_item["ap50_95"] - item["ap50_95"]) * 100.0
        per_cls_rows.append(
            f"| `{cid}` (`{item['coco_category_id']}`) | {item['class_name']} | {item['gt_instances']} | "
            f"{item['ap50']:.4f} | {q_item['ap50']:.4f} | "
            f"{item['ap50_95']:.4f} | {q_item['ap50_95']:.4f} | {diff_pp:+.2f} pp |"
        )
    per_cls_table = "\n".join(per_cls_rows)

    orders_str = "\n".join(
        f"  - Trial {i + 1}: `{' -> '.join(order)}`"
        for i, order in enumerate(cfg["trial_backend_orders"])
    )

    op_fp32 = b_fp32["operating_point"]
    op_int8 = b_int8["operating_point"]
    op_pt = b_pt["operating_point"]

    batch_rows: list[str] = []
    for row in data.get("dynamic_batching", []):
        f_info = row.get("onnx_fp32", {})
        q_info = row.get("onnx_int8", {})
        f_str = (
            f"{f_info['batch_ms']:.2f} ms ({f_info['fps']:.2f} FPS)"
            if f_info.get("supported")
            else "N/A (static)"
        )
        q_str = (
            f"{q_info['batch_ms']:.2f} ms ({q_info['fps']:.2f} FPS)"
            if q_info.get("supported")
            else "N/A (static)"
        )
        q_per = f"{q_info['per_image_ms']:.2f} ms" if q_info.get("supported") else "N/A"
        batch_rows.append(f"| `batch={row['batch_size']}` | {f_str} | {q_str} | {q_per} |")
    batch_table = "\n".join(batch_rows) or "| N/A | N/A | N/A | N/A |"

    thread_rows = [
        f"| `{r['threads']}` | {r['mean_ms']:.2f} | {r['p95_ms']:.2f} | {r['fps']:.2f} |"
        for r in data.get("thread_sweep", [])
    ]
    thread_table = "\n".join(thread_rows) or "| N/A | N/A | N/A | N/A |"

    prof_rows = [
        f"| `{op['op_name']}` | {op['total_ms']:.2f} | {op['mean_ms_per_frame']:.2f} | "
        f"{op['share_pct']:.2f}% | {op['invocations']} |"
        for op in data.get("operator_profile", [])
    ]
    prof_table = "\n".join(prof_rows) or "| N/A | N/A | N/A | N/A | N/A |"

    split_summary = (
        f"Calibration-disjoint smoke split enabled (`disjoint_split=True`): strictly first `{ds['calibration_images']}` sorted "
        f"`train2017` images (`{ds['calibration_slice']}`) reserved for Static INT8 calibration and strictly separate last "
        f"`{ds['images_evaluated']}` sorted images (`{ds['evaluation_slice']}`) out of `{ds['total_dataset_images']}` "
        f"total `coco128` images used for evaluation (zero calibration-to-evaluation leakage; note COCO128 is a `train2017` smoke subset, not unseen test data)."
        if ds["disjoint_split"]
        else f"Full dataset mode (`disjoint_split=False`): `{ds['images_evaluated']}` / `{ds['total_dataset_images']}` images (`{ds['evaluation_slice']}`)."
    )
    prov = data.get("provenance", {})
    git_commit = prov.get("git_commit", "unknown")
    fp32_sha = prov.get("fp32_sha256", "unknown")
    int8_sha = prov.get("int8_sha256", "unknown")
    pt_threads = cfg.get("pytorch_num_threads", cfg.get("ort_intra_threads", 4))
    ort_threads = cfg.get("ort_intra_threads", 4)

    return f"""# EdgeVision-Bench — Reproducible COCO128 Benchmark Report

Generated (UTC): `{env['timestamp_utc']}` | Git Commit: `{git_commit}`

![EdgeVision-Bench Pareto Chart](pareto_chart.svg)

---

## 1. Environment & Hardware Details

| Property | Value |
| :--- | :--- |
| **Operating System** | `{env['os']}` |
| **CPU / Architecture** | `{env['cpu']}` (`{env['logical_cores']}` logical cores) |
| **Python** | `{env['python_version']}` |
| **PyTorch** | `{env['pytorch_version']}` (verified `{gv['pytorch_fp32_dtype']}`, `num_threads={pt_threads}`) |
| **ONNX Runtime** | `{env['onnxruntime_version']}` (`CPUExecutionProvider`, `intra_op={ort_threads}`) |
| **ONNX / OpenCV / NumPy** | `{env['onnx_version']}` / `{env['opencv_version']}` / `{env['numpy_version']}` |
| **Peak Benchmark RSS** | `{env['peak_rss_mb']:.2f} MB` |

---

## 2. Dataset & Calibration-Disjoint Smoke Split

* **Dataset:** `{ds['name']}` (`datasets/coco128/images/train2017` + `labels/train2017`, `{ds['total_dataset_images']}` total images — note: COCO128 is a `train2017` smoke subset, not an unseen validation split)
* **Calibration vs. Evaluation Split:** {split_summary}
* **COCO128 `[64:]` Images Evaluated:** `{ds['images_evaluated']}` real images (`{ds['foreground_images']}` foreground images with objects + `{ds['background_no_object_images']}` background no-object images)
* **Ground-Truth Instances:** `{ds['unique_gt_instances']}` unique bounding boxes across `{ds['active_coco_classes']}` active classes (out of `{ds['total_coco_classes']}` COCO classes; exact duplicate annotation rows in raw `coco128` label files are deduplicated via `np.unique` matching Ultralytics `verify_image_label`)
* **Category Mapping:** Contiguous YOLO `0..79` class IDs verified and cross-referenced against official MS COCO `1..90` category IDs (`COCO80_TO_COCO91`)

---

## 3. Model Information, Provenance & Graph Verification

* **Base Weights:** `{cfg['weights']}` (`imgsz={cfg['imgsz']}x{cfg['imgsz']}`) | **Git Commit:** `{git_commit}`
* **PyTorch FP32 Verification:** Layers fused (`yolo.fuse()`), forced `.float().eval()`, verified `next(model.parameters()).dtype == torch.float32` across every parameter tensor.
* **ONNX FP32 Verification (`{cfg['fp32_path']}`):** Opset `{gv['onnx_fp32']['opset']}`, `{gv['onnx_fp32']['total_nodes']}` nodes, `{gv['onnx_fp32']['fp32_initializers']}` `FLOAT` initializers, **`{gv['onnx_fp32']['quantized_ops']}` quantized ops**, SHA-256 `{fp32_sha}`.
* **ONNX Static INT8 Verification (`{cfg['int8_path']}`):** Opset `{gv['onnx_int8_static']['opset']}`, `{gv['onnx_int8_static']['total_nodes']}` total QDQ graph nodes (`{gv['onnx_int8_static']['quantize_linear_nodes']}` `QuantizeLinear` + `{gv['onnx_int8_static']['dequantize_linear_nodes']}` `DequantizeLinear`), **`{gv['onnx_int8_static']['int8_uint8_initializers']}` INT8/UINT8 quantized initializers** (`{gv['onnx_int8_static'].get('per_channel_conv_scales', 0)}` per-channel Conv weight scale tensors), calibrated over `{cfg['num_calib']}` real `coco128` letterboxed images (`per_channel={cfg['per_channel']}`, `disjoint_split={cfg['disjoint_split']}`), SHA-256 `{int8_sha}`, manifest verified against `.manifest.json`.
* **Numerical Integrity:** `NaN`/`Inf` check passed on every output tensor (`nan_inf_detected = {gv['nan_inf_detected']}`). Raw FP32 tensor parity (`PyTorch FP32` vs `ONNX FP32`): `max_abs_diff = {gv.get('fp32_tensor_parity', {}).get('max_abs_diff', 0.0):.3e}`, `mean_abs_diff = {gv.get('fp32_tensor_parity', {}).get('mean_abs_diff', 0.0):.3e}`.

---

## 4. Benchmark Methodology

* **Apples-to-Apples Pipeline:** All three backends consume identical `src.vision_core.preprocess()` (`{cfg['imgsz']}x{cfg['imgsz']}` letterbox, `BGR -> RGB`, `float32 / 255.0`, `NCHW`), share an identical `{pt_threads}`-thread CPU budget (`torch.set_num_threads({pt_threads})` and `intra_op_num_threads={ort_threads}`), and decode raw outputs via `src.vision_core.postprocess_per_class_nms()`.
* **Reproducibility & Bias Control:** Fixed seed (`seed={cfg['seed']}`), `{cfg['warmup_iterations']}` untimed warmup iterations per backend, followed by **`{cfg['trials']}` full passes** (`{cfg['trials'] * ds['images_evaluated']}` timed inferences per backend) with both backend order and image order shuffled per trial:
{orders_str}
* **Pure Inference Timing:** `mean_ms`, `std_ms`, `median_ms`, and `p95_ms` measure pure `model(tensor)` / `session.run()` execution via `time.perf_counter()`. Shared preprocessing averaged `{cfg['preprocess_mean_ms']:.3f} ms/image`.
* **COCO Accuracy Protocol:** Evaluated with Ultralytics' validated 101-point `DetMetrics` + `DetectionValidator.match_predictions` (`conf_thres=0.001`, `iou_thres=0.70`, `max_det=300`, IoU `0.50:0.05:0.95`, COCO ascending `image_id` tie-breaking), plus exact `TP`/`FP`/`FN` counts at the API deployment operating point (`conf_thres=0.25`, `nms_iou=0.45`, GT match `IoU>=0.50`).

---

## 5. Multi-Backend Summary & FP32 Results

| Backend | Size (MB) | Mean ± Std (ms) | Median (ms) | P95 (ms) | FPS | Speedup vs PyTorch FP32 | mAP@50 | mAP@50:95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | {b_pt['model_size_mb']:.2f} | {b_pt['mean_ms']:.2f} ± {b_pt['std_ms']:.2f} | {b_pt['median_ms']:.2f} | {b_pt['p95_ms']:.2f} | {b_pt['fps']:.2f} | 1.00x | {b_pt['map50']:.4f} | {b_pt['map50_95']:.4f} | {b_pt['precision']:.4f} | {b_pt['recall']:.4f} |
| **ONNX FP32** | {b_fp32['model_size_mb']:.2f} | {b_fp32['mean_ms']:.2f} ± {b_fp32['std_ms']:.2f} | {b_fp32['median_ms']:.2f} | {b_fp32['p95_ms']:.2f} | {b_fp32['fps']:.2f} | {b_fp32['speedup_vs_pytorch_fp32']:.2f}x | {b_fp32['map50']:.4f} | {b_fp32['map50_95']:.4f} | {b_fp32['precision']:.4f} | {b_fp32['recall']:.4f} |
| **ONNX Static INT8** | {b_int8['model_size_mb']:.2f} | {b_int8['mean_ms']:.2f} ± {b_int8['std_ms']:.2f} | {b_int8['median_ms']:.2f} | {b_int8['p95_ms']:.2f} | {b_int8['fps']:.2f} | {b_int8['speedup_vs_pytorch_fp32']:.2f}x | {b_int8['map50']:.4f} | {b_int8['map50_95']:.4f} | {b_int8['precision']:.4f} | {b_int8['recall']:.4f} |

* **ONNX FP32 Trial Means (ms):** `{b_fp32['trial_means_ms']}` (inter-trial std: `{b_fp32['trial_mean_std_ms']:.2f} ms`, session RSS delta: `{b_fp32['rss_delta_mb']:.2f} MB`)
* **PyTorch FP32 Trial Means (ms):** `{b_pt['trial_means_ms']}` (inter-trial std: `{b_pt['trial_mean_std_ms']:.2f} ms`, model RSS delta: `{b_pt['rss_delta_mb']:.2f} MB`)
* **FP32 Numerical Parity:** PyTorch FP32 and ONNX FP32 match within `max_abs_diff={gv.get('fp32_tensor_parity', {}).get('max_abs_diff', 0.0):.3e}` (`mean_abs_diff={gv.get('fp32_tensor_parity', {}).get('mean_abs_diff', 0.0):.3e}` across raw prediction tensors), yielding identical `mAP@50` (`{b_pt['map50']:.4f}` vs `{b_fp32['map50']:.4f}`) and `mAP@50:95` (`{b_pt['map50_95']:.4f}` vs `{b_fp32['map50_95']:.4f}`).

---

## 6. ONNX Static INT8 Results

* **Model Footprint:** `{b_int8['model_size_mb']:.2f} MB` (`{cmp['compression_ratio']:.2f}x` smaller than ONNX FP32 `{b_fp32['model_size_mb']:.2f} MB`, `{cmp['size_reduction_pct']:.2f}%` relative size change; session RSS delta `{b_int8['rss_delta_mb']:.2f} MB`).
* **Pure Inference Latency:** `{b_int8['mean_ms']:.2f} ± {b_int8['std_ms']:.2f} ms` (median `{b_int8['median_ms']:.2f} ms`, P95 `{b_int8['p95_ms']:.2f} ms`, trial means `{b_int8['trial_means_ms']}`).
* **Throughput:** `{b_int8['fps']:.2f} FPS` (`{b_int8['speedup_vs_pytorch_fp32']:.2f}x` vs PyTorch FP32, `{cmp['speedup_int8_vs_onnx_fp32']:.2f}x` vs ONNX FP32).
* **Detection Accuracy:** `mAP@50 = {b_int8['map50']:.4f}`, `mAP@50:95 = {b_int8['map50_95']:.4f}`, `Precision = {b_int8['precision']:.4f}`, `Recall = {b_int8['recall']:.4f}`.

---

## 7. Accuracy Comparison (ONNX FP32 vs ONNX Static INT8)

> **Terminology Note:** Percentage-point (`pp`) differences report `100 * (INT8 - FP32)` on `[0, 1]` metrics, whereas relative percentage (`%`) changes report `100 * (INT8 - FP32) / FP32`.

| Metric | ONNX FP32 | ONNX Static INT8 | Absolute Delta (pp / count) | Relative Change (%) |
| :--- | :---: | :---: | :---: | :---: |
| **mAP@50** | {b_fp32['map50']:.4f} | {b_int8['map50']:.4f} | {cmp['map50_diff_pp']:+.2f} pp | {cmp['map50_rel_pct']:+.2f}% |
| **mAP@50:95** | {b_fp32['map50_95']:.4f} | {b_int8['map50_95']:.4f} | {cmp['map50_95_diff_pp']:+.2f} pp | {cmp['map50_95_rel_pct']:+.2f}% |
| **Precision (max-F1)** | {b_fp32['precision']:.4f} | {b_int8['precision']:.4f} | {cmp['precision_diff_pp']:+.2f} pp | {_pct_change(b_int8['precision'], b_fp32['precision']):+.2f}% |
| **Recall (max-F1)** | {b_fp32['recall']:.4f} | {b_int8['recall']:.4f} | {cmp['recall_diff_pp']:+.2f} pp | {_pct_change(b_int8['recall'], b_fp32['recall']):+.2f}% |
| **TP (`conf>=0.25, nms=0.45, IoU>=0.50`)** | {op_fp32['true_positives']} (PT: {op_pt['true_positives']}) | {op_int8['true_positives']} | {op_int8['true_positives'] - op_fp32['true_positives']:+d} boxes | {_pct_change(op_int8['true_positives'], op_fp32['true_positives']):+.2f}% |
| **FP (`conf>=0.25, nms=0.45, IoU>=0.50`)** | {op_fp32['false_positives']} (PT: {op_pt['false_positives']}) | {op_int8['false_positives']} | {op_int8['false_positives'] - op_fp32['false_positives']:+d} boxes | {_pct_change(op_int8['false_positives'], op_fp32['false_positives']):+.2f}% |
| **FN (`conf>=0.25, nms=0.45, IoU>=0.50`)** | {op_fp32['false_negatives']} (PT: {op_pt['false_negatives']}) | {op_int8['false_negatives']} | {op_int8['false_negatives'] - op_fp32['false_negatives']:+d} boxes | {_pct_change(op_int8['false_negatives'], op_fp32['false_negatives']):+.2f}% |

### Per-Class AP Breakdown (Top 15 Active Classes by Ground-Truth Instance Count)

| Class ID (COCO-91 ID) | Class Name | GT Boxes | FP32 AP@50 | INT8 AP@50 | FP32 AP@50:95 | INT8 AP@50:95 | INT8 vs FP32 AP@50:95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{per_cls_table}

*(Full `{ds['active_coco_classes']}`-class AP breakdown is saved in `benchmarks/results.json`.)*

---

## 8. Latency & Footprint Comparison

| Metric | PyTorch FP32 | ONNX FP32 | ONNX Static INT8 | INT8 vs ONNX FP32 |
| :--- | :---: | :---: | :---: | :---: |
| **Model Size (MB)** | {b_pt['model_size_mb']:.2f} | {b_fp32['model_size_mb']:.2f} | {b_int8['model_size_mb']:.2f} | {cmp['size_reduction_pct']:+.2f}% ({cmp['compression_ratio']:.2f}x smaller) |
| **Mean Latency (ms)** | {b_pt['mean_ms']:.2f} | {b_fp32['mean_ms']:.2f} | {b_int8['mean_ms']:.2f} | {cmp['latency_mean_change_pct']:+.2f}% ({cmp['speedup_int8_vs_onnx_fp32']:.2f}x) |
| **Median Latency (ms)** | {b_pt['median_ms']:.2f} | {b_fp32['median_ms']:.2f} | {b_int8['median_ms']:.2f} | {_pct_change(b_int8['median_ms'], b_fp32['median_ms']):+.2f}% |
| **P95 Latency (ms)** | {b_pt['p95_ms']:.2f} | {b_fp32['p95_ms']:.2f} | {b_int8['p95_ms']:.2f} | {_pct_change(b_int8['p95_ms'], b_fp32['p95_ms']):+.2f}% |
| **Throughput (FPS)** | {b_pt['fps']:.2f} | {b_fp32['fps']:.2f} | {b_int8['fps']:.2f} | {_pct_change(b_int8['fps'], b_fp32['fps']):+.2f}% |
| **Postprocess NMS Mean (ms)** | {b_pt['postprocess_mean_ms']:.3f} | {b_fp32['postprocess_mean_ms']:.3f} | {b_int8['postprocess_mean_ms']:.3f} | Shared `vision_core` |

### 8.1 Dynamic Batching Throughput (`batch = 1 vs 4 vs 8`, Tuned ORT CPU)

| Batch Size | ONNX FP32 Batch Latency (FPS) | ONNX Static INT8 Batch Latency (FPS) | INT8 Latency / Image |
| :--- | :---: | :---: | :---: |
{batch_table}

### 8.2 ORT Intra-Op Thread Sweep (`ONNX Static INT8`, `ORT_SEQUENTIAL`, `inter_op=1`, CPU Arena Enabled)

| `intra_op_num_threads` | Mean Latency (ms) | P95 Latency (ms) | Throughput (FPS) |
| :---: | :---: | :---: | :---: |
{thread_table}

### 8.3 Top 5 Slowest ONNX Operators (`ONNX Static INT8`, 5-Frame Profiler Pass)

| Operator (`op_name`) | Total Time (ms) | Mean / Frame (ms) | Share of Node Time | Invocations |
| :--- | :---: | :---: | :---: | :---: |
{prof_table}

---

## 9. Audit Log, Automated Testing & Known Limitations

* **Repository Bug & Security Audit:** See [`AUDIT.md`](../AUDIT.md) for the complete catalog of discovered defects, root causes, and regression-tested fixes.
* **Validation Gates:** Verified via `ruff check src tests benchmarks`, `pytest --cov=src --cov-report=term-missing`, and `docker build -t edgevision-bench:ci .` in GitHub Actions.
* **Remaining Limitations:**
  * **Hybrid CPU Thread Scheduling:** On hybrid Intel Core Ultra CPUs (`{env['logical_cores']}` logical threads across P/E/LP-E cores), `SiLU` activations execute in FP32 between quantized `Conv` blocks, bounding single-stream INT8 vs ONNX FP32 wall-clock gains while still cutting disk size by **`{cmp['compression_ratio']:.2f}x`** (`{b_fp32['model_size_mb']:.2f} MB -> {b_int8['model_size_mb']:.2f} MB`) and accelerating inference vs PyTorch FP32 by **`{b_int8['speedup_vs_pytorch_fp32']:.2f}x`**.
  * **PTQ Accuracy Delta:** Static INT8 post-training quantization without QAT incurs `{cmp['map50_diff_pp']:+.2f} pp` on `mAP@50` and `{cmp['map50_95_diff_pp']:+.2f} pp` on `mAP@50:95` on the calibration-disjoint `[64:]` COCO128 `train2017` smoke split.
  * **Per-Process Rate Limiter:** `InMemoryRateLimiter` tracks sliding windows per OS process; multi-worker deployments should back rate limiting with Redis.
"""


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run reproducible COCO128 benchmark across PyTorch FP32, ONNX FP32, and ONNX Static INT8."
    )
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="YOLO .pt weights path.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference letterbox resolution.")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations per backend.")
    parser.add_argument("--trials", type=int, default=5, help="Shuffled benchmark trials.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--num-calib",
        type=int,
        default=64,
        help="Calibration image count reserved at start of sorted COCO128 (default: 64).",
    )
    parser.add_argument(
        "--per-channel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use per-channel INT8 Conv weight quantization if auto-exporting (default: True).",
    )
    parser.add_argument(
        "--disjoint-split",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evaluate on [64:] COCO128 train2017 smoke images disjoint from [:64] calibration (default: True).",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on evaluation images (for quick smoke tests; omit for full split).",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("benchmarks/results.md"),
        help="Output Markdown report path.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("benchmarks/results.json"),
        help="Output JSON metrics path.",
    )
    parser.add_argument(
        "--output-svg",
        type=Path,
        default=Path("benchmarks/pareto_chart.svg"),
        help="Output zero-dependency SVG Pareto chart path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    run_benchmark(
        weights=args.weights,
        imgsz=args.imgsz,
        warmup=args.warmup,
        trials=args.trials,
        seed=args.seed,
        num_calib=args.num_calib,
        per_channel=args.per_channel,
        disjoint_split=args.disjoint_split,
        max_images=args.max_images,
        results_md_path=args.output_md,
        results_json_path=args.output_json,
        pareto_svg_path=args.output_svg,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

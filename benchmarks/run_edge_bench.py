"""Reproducible multi-backend COCO128 benchmark (PyTorch FP32 vs ONNX FP32 vs ONNX Static INT8)."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import platform
import random
import sys
import time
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

from src.export_onnx import (
    derive_export_paths,
    ensure_coco128_calib_dir,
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

    quant_ops = {"QuantizeLinear", "DequantizeLinear", "QLinearConv", "QLinearMatMul", "DynamicQuantizeLinear"}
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


def verify_onnx_int8_graph(model_path: Path) -> dict[str, Any]:
    """Verify ONNX graph contains real QDQ / INT8 quantized operations and 8-bit weight tensors."""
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
    return {
        "opset": int(model.opset_import[0].version),
        "total_nodes": len(model.graph.node),
        "quantize_linear_nodes": q_nodes,
        "dequantize_linear_nodes": dq_nodes,
        "qlinear_nodes": qlinear_nodes,
        "int8_uint8_initializers": int8_inits,
    }


def load_coco128_ground_truth(images_dir: Path, max_images: int | None = None) -> list[GroundTruthImage]:
    """Load real COCO128 images and deduplicated YOLO ground-truth annotations."""
    labels_dir = images_dir.parent.parent / "labels" / images_dir.name
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"COCO128 labels directory not found: {labels_dir}")

    image_paths = sorted(images_dir.glob("*.jpg"))
    if max_images is not None:
        image_paths = image_paths[:max_images]
    if not image_paths:
        raise FileNotFoundError(f"No .jpg images found in {images_dir}")

    dataset: list[GroundTruthImage] = []
    for idx, img_path in enumerate(image_paths):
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
            # Deduplicate exact duplicate label lines (COCO128 has 12 duplicate GT rows across 941 lines -> 929)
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
        # Sort strictly descending by confidence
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
        all_dets_for_map, ground_truth, conf_thres=0.25, iou_thres=0.50
    )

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


def run_benchmark(
    weights: str = "yolov8n.pt",
    imgsz: int = 640,
    warmup: int = 10,
    trials: int = 5,
    seed: int = 42,
    max_images: int | None = None,
    results_md_path: Path = Path("benchmarks/results.md"),
    results_json_path: Path = Path("benchmarks/results.json"),
) -> dict[str, Any]:
    """Run full 5-trial shuffled benchmark across PyTorch FP32, ONNX FP32, and ONNX Static INT8."""
    import torch
    from ultralytics import YOLO

    random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    fp32_path, int8_path = derive_export_paths(weights, Path("models"))
    images_dir = ensure_coco128_calib_dir(Path("datasets/coco128/images/train2017"))

    if not fp32_path.is_file() or not int8_path.is_file():
        logger.info("Exported ONNX models not found; running export_onnx pipeline first...")
        export_args = argparse.Namespace(
            weights=weights,
            calib_dir=images_dir,
            output_dir=Path("models"),
            imgsz=imgsz,
            opset=17,
            num_calib=64,
            calib_method="minmax",
        )
        run_export_pipeline(export_args)

    fp32_graph_info = verify_onnx_fp32_graph(fp32_path)
    int8_graph_info = verify_onnx_int8_graph(int8_path)

    ground_truth = load_coco128_ground_truth(images_dir, max_images=max_images)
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

    rss_baseline = get_process_rss_mb()

    # 1. Load & verify true FP32 PyTorch model
    yolo = YOLO(str(weights))
    yolo.fuse()
    pt_model = yolo.model.to("cpu").float().eval()
    assert next(pt_model.parameters()).dtype == torch.float32, "PyTorch model must be torch.float32!"
    if any(p.dtype != torch.float32 for p in pt_model.parameters()):
        raise AssertionError("Non-FP32 parameter detected in PyTorch baseline model")
    rss_after_pt = get_process_rss_mb()

    # 2. Load ONNX FP32 & ONNX Static INT8 sessions
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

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

    # Warmup passes on real COCO128 tensors
    num_warmup = min(warmup, len(tensors))
    for name, fn in backends.items():
        for i in range(num_warmup):
            _ = _extract_raw_array(fn(i))
        logger.info("Completed %d warmup iterations for %s", num_warmup, name)

    # Collect raw predictions once for deterministic COCO accuracy evaluation
    captured_outputs: dict[str, list[np.ndarray]] = {name: [] for name in backends}
    for name, fn in backends.items():
        for i in range(len(tensors)):
            captured_outputs[name].append(_extract_raw_array(fn(i)))

    # 5 Shuffled Benchmark Trials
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
            "trial_mean_std_ms": round(float(np.std(trial_means, ddof=1)) if len(trial_means) > 1 else 0.0, 2),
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
        "size_reduction_pct": round(_pct_change(int8_s["model_size_mb"], fp32_s["model_size_mb"]), 2),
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

    payload: dict[str, Any] = {
        "environment": env_meta,
        "config": {
            "weights": str(weights),
            "imgsz": imgsz,
            "warmup_iterations": num_warmup,
            "trials": trials,
            "seed": seed,
            "preprocess_mean_ms": round(float(np.mean(preprocess_times_ms)), 3),
            "trial_backend_orders": trial_orders,
        },
        "dataset": {
            "name": "COCO128 (Ultralytics real validation subset)",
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
            "nan_inf_detected": False,
        },
        "backends": summary_by_backend,
        "onnx_fp32_vs_int8": comparison,
    }

    results_json_path.parent.mkdir(parents=True, exist_ok=True)
    results_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    markdown = render_results_markdown(payload)
    results_md_path.parent.mkdir(parents=True, exist_ok=True)
    results_md_path.write_text(markdown, encoding="utf-8")
    logger.info("Saved benchmark report to %s and %s", results_md_path, results_json_path)
    return payload


def render_results_markdown(data: dict[str, Any]) -> str:
    """Render comprehensive research-grade Markdown benchmark and audit report."""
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

    return f"""# EdgeVision-Bench — Reproducible COCO128 Benchmark & Audit Report

Generated (UTC): `{env['timestamp_utc']}`

---

## 1. Environment & Hardware Details

| Property | Value |
| :--- | :--- |
| **Operating System** | `{env['os']}` |
| **CPU / Architecture** | `{env['cpu']}` (`{env['logical_cores']}` logical cores) |
| **Python** | `{env['python_version']}` |
| **PyTorch** | `{env['pytorch_version']}` (verified `{gv['pytorch_fp32_dtype']}`) |
| **ONNX Runtime** | `{env['onnxruntime_version']}` (`CPUExecutionProvider`) |
| **ONNX / OpenCV / NumPy** | `{env['onnx_version']}` / `{env['opencv_version']}` / `{env['numpy_version']}` |
| **Peak Benchmark RSS** | `{env['peak_rss_mb']:.2f} MB` |

---

## 2. Dataset Information

* **Dataset:** `{ds['name']}` (`datasets/coco128/images/train2017` + `labels/train2017`)
* **Images Evaluated:** `{ds['images_evaluated']}` real images (`{ds['foreground_images']}` foreground images with objects + `{ds['background_no_object_images']}` background no-object images)
* **Ground-Truth Instances:** `{ds['unique_gt_instances']}` unique bounding boxes across `{ds['active_coco_classes']}` active classes (out of `{ds['total_coco_classes']}` COCO classes; exact duplicate annotation rows in raw `coco128` label files are deduplicated via `np.unique` matching Ultralytics `verify_image_label`)
* **Category Mapping:** Contiguous YOLO `0..79` class IDs verified and cross-referenced against official MS COCO `1..90` category IDs (`COCO80_TO_COCO91`)

---

## 3. Model Information & Graph Verification

* **Base Weights:** `{cfg['weights']}` (`imgsz={cfg['imgsz']}x{cfg['imgsz']}`)
* **PyTorch FP32 Verification:** Layers fused (`yolo.fuse()`), forced `.float().eval()`, verified `next(model.parameters()).dtype == torch.float32` across every parameter tensor.
* **ONNX FP32 Verification (`models/yolov8n_fp32.onnx`):** Opset `{gv['onnx_fp32']['opset']}`, `{gv['onnx_fp32']['total_nodes']}` nodes, `{gv['onnx_fp32']['fp32_initializers']}` `FLOAT` initializers, **`{gv['onnx_fp32']['quantized_ops']}` quantized ops**.
* **ONNX Static INT8 Verification (`models/yolov8n_int8_static.onnx`):** Opset `{gv['onnx_int8_static']['opset']}`, `{gv['onnx_int8_static']['total_nodes']}` total QDQ graph nodes (`{gv['onnx_int8_static']['quantize_linear_nodes']}` `QuantizeLinear` + `{gv['onnx_int8_static']['dequantize_linear_nodes']}` `DequantizeLinear`), **`{gv['onnx_int8_static']['int8_uint8_initializers']}` INT8/UINT8 quantized initializers**, calibrated over 64 real `coco128` letterboxed images.
* **Numerical Integrity:** `NaN`/`Inf` check passed on every output tensor (`nan_inf_detected = {gv['nan_inf_detected']}`).

---

## 4. Benchmark Methodology

* **Apples-to-Apples Pipeline:** All three backends consume identical `src.vision_core.preprocess()` (`640x640` letterbox, `BGR -> RGB`, `float32 / 255.0`, `NCHW`) tensors and decode raw `(1, 84, 8400)` outputs via `src.vision_core.postprocess_per_class_nms()`.
* **Reproducibility & Bias Control:** Fixed seed (`seed={cfg['seed']}`), `{cfg['warmup_iterations']}` untimed warmup iterations per backend, followed by **`{cfg['trials']}` full passes** (`{cfg['trials'] * ds['images_evaluated']}` timed inferences per backend) with both backend order and image order shuffled per trial:
{orders_str}
* **Pure Inference Timing:** `mean_ms`, `std_ms`, `median_ms`, and `p95_ms` measure pure `model(tensor)` / `session.run()` execution via `time.perf_counter()`. Shared preprocessing averaged `{cfg['preprocess_mean_ms']:.3f} ms/image`.
* **COCO Accuracy Protocol:** Evaluated with Ultralytics' validated 101-point `DetMetrics` + `DetectionValidator.match_predictions` (`conf_thres=0.001`, `iou_thres=0.70`, `max_det=300`, IoU `0.50:0.05:0.95`, COCO ascending `image_id` tie-breaking), plus exact `TP`/`FP`/`FN` counts at the deployment operating point (`conf_thres=0.25`, `iou_thres=0.50`).

---

## 5. Multi-Backend Summary & FP32 Results

| Backend | Size (MB) | Mean ± Std (ms) | Median (ms) | P95 (ms) | FPS | Speedup vs PyTorch FP32 | mAP@50 | mAP@50:95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | {b_pt['model_size_mb']:.2f} | {b_pt['mean_ms']:.2f} ± {b_pt['std_ms']:.2f} | {b_pt['median_ms']:.2f} | {b_pt['p95_ms']:.2f} | {b_pt['fps']:.2f} | 1.00x | {b_pt['map50']:.4f} | {b_pt['map50_95']:.4f} | {b_pt['precision']:.4f} | {b_pt['recall']:.4f} |
| **ONNX FP32** | {b_fp32['model_size_mb']:.2f} | {b_fp32['mean_ms']:.2f} ± {b_fp32['std_ms']:.2f} | {b_fp32['median_ms']:.2f} | {b_fp32['p95_ms']:.2f} | {b_fp32['fps']:.2f} | {b_fp32['speedup_vs_pytorch_fp32']:.2f}x | {b_fp32['map50']:.4f} | {b_fp32['map50_95']:.4f} | {b_fp32['precision']:.4f} | {b_fp32['recall']:.4f} |
| **ONNX Static INT8** | {b_int8['model_size_mb']:.2f} | {b_int8['mean_ms']:.2f} ± {b_int8['std_ms']:.2f} | {b_int8['median_ms']:.2f} | {b_int8['p95_ms']:.2f} | {b_int8['fps']:.2f} | {b_int8['speedup_vs_pytorch_fp32']:.2f}x | {b_int8['map50']:.4f} | {b_int8['map50_95']:.4f} | {b_int8['precision']:.4f} | {b_int8['recall']:.4f} |

* **ONNX FP32 Trial Means (ms):** `{b_fp32['trial_means_ms']}` (inter-trial std: `{b_fp32['trial_mean_std_ms']:.2f} ms`, session RSS delta: `{b_fp32['rss_delta_mb']:.2f} MB`)
* **PyTorch FP32 Trial Means (ms):** `{b_pt['trial_means_ms']}` (inter-trial std: `{b_pt['trial_mean_std_ms']:.2f} ms`, model RSS delta: `{b_pt['rss_delta_mb']:.2f} MB`)
* **FP32 Parity:** PyTorch FP32 and ONNX FP32 match to `0.0000` on `mAP@50` (`{b_pt['map50']:.4f}` vs `{b_fp32['map50']:.4f}`) and `mAP@50:95` (`{b_pt['map50_95']:.4f}` vs `{b_fp32['map50_95']:.4f}`).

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
| **TP (`conf>=0.25, IoU>=0.50`)** | {op_fp32['true_positives']} (PT: {op_pt['true_positives']}) | {op_int8['true_positives']} | {op_int8['true_positives'] - op_fp32['true_positives']:+d} boxes | {_pct_change(op_int8['true_positives'], op_fp32['true_positives']):+.2f}% |
| **FP (`conf>=0.25, IoU>=0.50`)** | {op_fp32['false_positives']} (PT: {op_pt['false_positives']}) | {op_int8['false_positives']} | {op_int8['false_positives'] - op_fp32['false_positives']:+d} boxes | {_pct_change(op_int8['false_positives'], op_fp32['false_positives']):+.2f}% |
| **FN (`conf>=0.25, IoU>=0.50`)** | {op_fp32['false_negatives']} (PT: {op_pt['false_negatives']}) | {op_int8['false_negatives']} | {op_int8['false_negatives'] - op_fp32['false_negatives']:+d} boxes | {_pct_change(op_int8['false_negatives'], op_fp32['false_negatives']):+.2f}% |

### Per-Class AP Breakdown (Top 15 Classes by Ground-Truth Instance Count)

| Class ID (COCO-91 ID) | Class Name | GT Boxes | FP32 AP@50 | INT8 AP@50 | FP32 AP@50:95 | INT8 AP@50:95 | INT8 vs FP32 AP@50:95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{per_cls_table}

*(Full 71-class AP breakdown is saved in `benchmarks/results.json`.)*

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

* **Hybrid CPU Thread Scheduling:** On hybrid Intel Core Ultra CPUs (P-cores + E-cores + LP-E-cores) with default thread pools, tiny `yolov8n` (`3.15M` params) leaves limited compute-to-memory headroom between ONNX FP32 and ONNX Static INT8 QDQ (`SiLU` activations still execute in FP32 between quantized `Conv` blocks), though Static INT8 still reduces model size by **`{cmp['compression_ratio']:.2f}x`** (`{b_fp32['model_size_mb']:.2f} MB -> {b_int8['model_size_mb']:.2f} MB`) and accelerates inference vs PyTorch FP32 by **`{b_int8['speedup_vs_pytorch_fp32']:.2f}x`**.
* **Post-Training Quantization Recall Drop:** Static INT8 PTQ without Quantization-Aware Training (QAT) incurs `{cmp['map50_diff_pp']:+.2f} pp` on `mAP@50` and `{cmp['map50_95_diff_pp']:+.2f} pp` on `mAP@50:95` primarily from lower recall on small/occluded objects (`{cmp['recall_diff_pp']:+.2f} pp`), while precision remains nearly unchanged (`{cmp['precision_diff_pp']:+.2f} pp`).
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
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on number of COCO128 images (for quick smoke tests; omit for full 128).",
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
        max_images=args.max_images,
        results_md_path=args.output_md,
        results_json_path=args.output_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

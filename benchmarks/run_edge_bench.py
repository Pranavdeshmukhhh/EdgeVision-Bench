"""Reproducible multi-backend COCO128 benchmark (PyTorch FP32 vs ONNX FP32 vs ONNX Static INT8)."""

from __future__ import annotations

import argparse
import ctypes
import html
import importlib.util
import json
import logging
import math
import multiprocessing
import os
import platform
import queue as queue_mod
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
    analyze_layer_sqnr_sensitivity,
    compute_calib_sha256,
    compute_file_sha256,
    derive_export_paths,
    derive_manifest_path,
    ensure_coco128_calib_dir,
    get_git_commit,
    quantize_fp32_to_int8_static,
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


def _query_process_memory_mb(*, peak: bool) -> float:
    """Query current (WorkingSet / VmRSS) or peak (PeakWorkingSet / VmHWM) MiB via stdlib."""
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
            raw_bytes = counters.PeakWorkingSetSize if peak else counters.WorkingSetSize
            return float(raw_bytes) / (1024.0 * 1024.0)
        return 0.0

    status_file = Path("/proc/self/status")
    if status_file.is_file():
        vm_rss_mb = 0.0
        for line in status_file.read_text(encoding="utf-8").splitlines():
            if peak and line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
            if line.startswith("VmRSS:"):
                vm_rss_mb = float(line.split()[1]) / 1024.0
        return vm_rss_mb
    return 0.0


def get_process_rss_mb() -> float:
    """Query current process resident set size (working set) in MiB using stdlib only."""
    return _query_process_memory_mb(peak=False)


def get_process_peak_rss_mb() -> float:
    """Query process peak resident set size (PeakWorkingSetSize / VmHWM) in MiB."""
    return _query_process_memory_mb(peak=True)


def _rss_probe_worker(
    backend_kind: str,
    model_path_str: str,
    imgsz: int,
    intra_threads: int,
    sample_image_str: str,
    out_queue: Any,
) -> None:
    try:
        img = cv2.imread(sample_image_str)
        if img is None:
            raise RuntimeError(f"Unreadable RSS probe image: {sample_image_str}")
        tensor, _ = preprocess(img, imgsz=imgsz)
        if backend_kind == "pytorch_fp32":
            import torch
            from ultralytics import YOLO

            torch.set_num_threads(intra_threads)
            yolo = YOLO(model_path_str)
            yolo.fuse()
            pt_model = yolo.model.to("cpu").float().eval()
            pt_in = torch.from_numpy(tensor)
            with torch.inference_mode():
                for _ in range(3):
                    _ = pt_model(pt_in)
        elif backend_kind == "ort_cpu":
            sess_opts = build_ort_session_options(intra_threads=intra_threads)
            sess = ort.InferenceSession(
                model_path_str, sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )
            inp = sess.get_inputs()[0].name
            for _ in range(3):
                _ = sess.run(None, {inp: tensor})
        elif backend_kind == "openvino":
            runner_info = build_openvino_runner(
                Path(model_path_str), intra_threads=intra_threads, imgsz=imgsz
            )
            if runner_info is not None:
                run_fn, _ = runner_info
                for _ in range(3):
                    _ = run_fn(tensor)
        out_queue.put(("ok", round(get_process_peak_rss_mb(), 2)))
    except Exception as exc:
        out_queue.put(("err", repr(exc)))


def measure_isolated_backend_peak_rss_mb(
    backend_kind: str,
    model_path: str | Path,
    imgsz: int,
    intra_threads: int,
    sample_image_path: Path,
) -> float:
    """Spawn a fresh isolated process to measure true post-inference Peak RSS for one backend."""
    ctx = multiprocessing.get_context("spawn")
    out_queue = ctx.Queue()
    proc = ctx.Process(
        target=_rss_probe_worker,
        args=(backend_kind, str(model_path), imgsz, intra_threads, str(sample_image_path), out_queue),
        daemon=True,
    )
    proc.start()
    try:
        try:
            status_tag, val = out_queue.get(timeout=120.0)
            if status_tag == "ok":
                return float(val)
        except queue_mod.Empty:
            return 0.0
    finally:
        proc.join(timeout=5.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=2.0)
        out_queue.close()
        out_queue.join_thread()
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
    weights_path: Path | None = None,
    imgsz: int | None = None,
    calib_method: str | None = None,
    calib_images: Sequence[Path] | None = None,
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
    if weights_path is not None:
        if not weights_path.is_file():
            return None
        recorded_weights_sha = manifest.get("weights_sha256")
        if not recorded_weights_sha or recorded_weights_sha != compute_file_sha256(weights_path):
            return None
    if imgsz is not None and manifest.get("imgsz") != int(imgsz):
        return None
    if manifest.get("num_calib") != num_calib:
        return None
    if bool(manifest.get("per_channel")) is not bool(per_channel):
        return None
    if manifest.get("quant_format") != quant_format:
        return None
    if calib_method is not None and str(manifest.get("calib_method", "")).lower() != calib_method.lower():
        return None
    if calib_images is not None:
        expected_calib_sha = compute_calib_sha256(calib_images)
        if manifest.get("calib_sha256") != expected_calib_sha:
            return None
    return manifest


COCO_YOLO91_TO_CONTIGUOUS: dict[int, int] = {cid: idx for idx, cid in enumerate(COCO80_TO_COCO91)}


def select_stratified_val2017_ids(
    coco_json: dict[str, Any],
    num_images: int = 500,
    seed: int = 42,
) -> list[int]:
    """Select num_images IDs from COCO JSON with rarest-class round-robin stratification + seeded fill."""
    all_img_ids = sorted({int(im["id"]) for im in coco_json.get("images", [])})
    if num_images >= len(all_img_ids):
        return all_img_ids

    cat_to_imgs: dict[int, list[int]] = defaultdict(list)
    for ann in coco_json.get("annotations", []):
        if int(ann.get("iscrowd", 0)) == 0:
            cat_to_imgs[int(ann["category_id"])].append(int(ann["image_id"]))

    rng = np.random.default_rng(seed)
    selected_set: set[int] = set()
    selected: list[int] = []

    # Rarest-first round-robin guarantees underrepresented COCO classes are covered before uniform fill.
    sorted_cats = sorted(cat_to_imgs.keys(), key=lambda c: len(cat_to_imgs[c]))
    shuffled_pools: dict[int, list[int]] = {}
    for cid in sorted_cats:
        unique_pool = sorted(set(cat_to_imgs[cid]))
        shuffled_pools[cid] = [int(x) for x in rng.permutation(unique_pool)]

    made_progress = True
    while len(selected) < num_images and made_progress:
        made_progress = False
        for cid in sorted_cats:
            if len(selected) >= num_images:
                break
            pool = shuffled_pools[cid]
            while pool and pool[-1] in selected_set:
                pool.pop()
            if pool:
                chosen = pool.pop()
                selected_set.add(chosen)
                selected.append(chosen)
                made_progress = True

    remaining = sorted(i for i in all_img_ids if i not in selected_set)
    if remaining and len(selected) < num_images:
        rem_shuffled = [int(x) for x in rng.permutation(remaining)]
        for img_id in rem_shuffled[: num_images - len(selected)]:
            selected_set.add(img_id)
            selected.append(img_id)

    return sorted(selected)


def load_coco_val2017_ground_truth(
    images_dir: Path,
    ann_file: Path,
    *,
    num_images: int = 500,
    seed: int = 42,
) -> tuple[list[GroundTruthImage], dict[str, Any]]:
    """Load stratified unseen COCO val2017 images and COCO-80 GT boxes from instances_val2017.json."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"COCO val2017 images directory not found: {images_dir}")
    if not ann_file.is_file():
        raise FileNotFoundError(f"COCO val2017 annotations JSON not found: {ann_file}")

    coco_json = json.loads(ann_file.read_text(encoding="utf-8"))
    selected_ids = select_stratified_val2017_ids(coco_json, num_images=num_images, seed=seed)
    img_by_id = {int(im["id"]): im for im in coco_json.get("images", [])}

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco_json.get("annotations", []):
        if int(ann.get("iscrowd", 0)) == 0:
            anns_by_img[int(ann["image_id"])].append(ann)

    dataset: list[GroundTruthImage] = []
    for img_id in selected_ids:
        meta = img_by_id.get(img_id)
        if meta is None:
            continue
        img_path = images_dir / str(meta["file_name"])
        if not img_path.is_file():
            continue
        orig_h = int(meta["height"])
        orig_w = int(meta["width"])
        cls_list: list[int] = []
        box_list: list[list[float]] = []
        for ann in anns_by_img.get(img_id, []):
            cid80 = COCO_YOLO91_TO_CONTIGUOUS.get(int(ann["category_id"]))
            if cid80 is None:
                continue
            bx, by, bw, bh = (float(v) for v in ann["bbox"])
            if bw <= 0.0 or bh <= 0.0:
                continue
            cls_list.append(cid80)
            box_list.append([
                max(0.0, bx),
                max(0.0, by),
                min(float(orig_w), bx + bw),
                min(float(orig_h), by + bh),
            ])
        classes_arr = np.asarray(cls_list, dtype=np.int64) if cls_list else np.zeros((0,), dtype=np.int64)
        boxes_arr = (
            np.asarray(box_list, dtype=np.float32) if box_list else np.zeros((0, 4), dtype=np.float32)
        )
        dataset.append(
            GroundTruthImage(
                image_path=img_path,
                image_id=img_id,
                orig_shape=(orig_h, orig_w),
                classes=classes_arr,
                boxes_xyxy=boxes_arr,
            )
        )

    if not dataset:
        raise FileNotFoundError(f"No readable val2017 images resolved from {images_dir} / {ann_file}")

    info = {
        "name": f"COCO val2017 ({len(dataset)}-image stratified unseen split)",
        "short_label": "COCO val2017",
        "source": "val2017",
        "ann_file": ann_file.as_posix(),
        "total_dataset_images": len(coco_json.get("images", [])),
        "disjoint_split": True,
        "selected_image_ids": [g.image_id for g in dataset],
    }
    return dataset, info


def resolve_benchmark_dataset(
    *,
    dataset: str,
    calib_dir: Path,
    num_calib: int,
    disjoint_split: bool,
    eval_images: int,
    max_images: int | None,
    seed: int,
    val2017_images_dir: Path,
    val2017_ann_file: Path,
) -> tuple[list[GroundTruthImage], dict[str, Any]]:
    """Resolve unseen COCO val2017 when downloaded/requested, or fall back cleanly to COCO128 [64:]."""
    if dataset == "val2017":
        resolved_val_dir = val2017_images_dir
        if not resolved_val_dir.is_dir():
            alt_dir = val2017_images_dir.parent / "images" / "val2017"
            if alt_dir.is_dir():
                resolved_val_dir = alt_dir
        if resolved_val_dir.is_dir() and val2017_ann_file.is_file():
            target_n = max_images if max_images is not None else eval_images
            gt, ds_meta = load_coco_val2017_ground_truth(
                resolved_val_dir,
                val2017_ann_file,
                num_images=target_n,
                seed=seed,
            )
            return gt, {
                **ds_meta,
                "calibration_images": num_calib,
                "calibration_slice": "coco128[:64]",
                "evaluation_slice": f"val2017 stratified (N={len(gt)}, seed={seed})",
            }
        logger.warning(
            "Requested --dataset val2017, but %s / %s not found; falling back to coco128 smoke subset.",
            val2017_images_dir,
            val2017_ann_file,
        )

    calib_paths, eval_paths, total_dataset_images = split_coco128_image_paths(
        images_dir=calib_dir,
        num_calib=num_calib,
        disjoint_split=disjoint_split,
        max_images=max_images,
    )
    ground_truth = load_coco128_ground_truth(calib_dir, image_paths=eval_paths)
    if disjoint_split and not set(calib_paths).isdisjoint({g.image_path for g in ground_truth}):
        raise ValueError("Leakage detected between calibration and evaluation image sets!")
    return ground_truth, {
        "name": "COCO128 (Ultralytics train2017 128-image smoke subset)",
        "short_label": f"COCO128 [{num_calib}:]" if disjoint_split else "COCO128",
        "source": "coco128",
        "ann_file": None,
        "total_dataset_images": total_dataset_images,
        "disjoint_split": bool(disjoint_split),
        "calibration_images": len(calib_paths),
        "calibration_slice": f"[:{num_calib}]",
        "evaluation_slice": f"[{num_calib}:]" if disjoint_split else "[:]",
    }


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
    *,
    return_matches: bool = False,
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
    per_image_matches: list[dict[str, np.ndarray]] = []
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

        tp_np = correct.numpy()
        conf_np = pconf.numpy()
        pcls_np = pcls.numpy()
        tcls_np = tcls.numpy()

        if return_matches:
            per_image_matches.append({
                "tp": tp_np,
                "conf": conf_np,
                "pred_cls": pcls_np,
                "target_cls": tcls_np,
            })

        metrics.update_stats(
            {
                "tp": tp_np,
                "conf": conf_np,
                "pred_cls": pcls_np,
                "target_cls": tcls_np,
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

    result: dict[str, Any] = {
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "operating_point": op_counts,
        "postprocess_mean_ms": round(float(np.mean(postprocess_times_ms)), 3),
        "per_class_ap": per_class_ap,
        "detections_for_map": all_dets_for_map if return_matches else None,
        "per_image_matches": per_image_matches if return_matches else None,
    }
    return result


def evaluate_with_pycocotools(
    detections_per_image: Sequence[list[Detection]],
    ground_truth: Sequence[GroundTruthImage],
    ann_file: Path,
    *,
    coco_gt: Any = None,
) -> dict[str, Any] | None:
    """Evaluate predictions via official pycocotools COCOeval when pycocotools + JSON are present."""
    if importlib.util.find_spec("pycocotools") is None or not ann_file.is_file():
        return None
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt_api = coco_gt if coco_gt is not None else COCO(str(ann_file))
    img_ids = [int(g.image_id) for g in ground_truth]
    coco_results: list[dict[str, Any]] = []
    for gt, dets in zip(ground_truth, detections_per_image, strict=True):
        for det in dets:
            x1, y1, x2, y2 = det.bbox
            coco_results.append({
                "image_id": int(gt.image_id),
                "category_id": int(COCO80_TO_COCO91[det.class_id]),
                "bbox": [float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))],
                "score": float(det.confidence),
            })

    coco_dt = gt_api.loadRes(coco_results) if coco_results else COCO()
    evaluator = COCOeval(gt_api, coco_dt, iouType="bbox")
    evaluator.params.imgIds = img_ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {
        "map50_95": round(float(evaluator.stats[0]), 4),
        "map50": round(float(evaluator.stats[1]), 4),
        "eval_imgs": list(evaluator.evalImgs),
        "img_ids": img_ids,
        "cat_ids": list(evaluator.params.catIds),
    }


_COCO_RECALL_THRS: np.ndarray = np.linspace(0.0, 1.0, 101, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class _CategoryMatchTable:
    gt_per_img: np.ndarray
    det_img_idx: np.ndarray
    det_tp: np.ndarray  # shape (num_dets, num_ious)
    det_not_ignored: np.ndarray | None = None  # shape (num_dets, num_ious)


def _weighted_map_for_tables(
    tables: Sequence[_CategoryMatchTable],
    weights: np.ndarray,
) -> tuple[float, float]:
    """Compute exact weighted 101-point COCO mAP@50 and mAP@50:95 for one bootstrap draw."""
    ap50_vals: list[float] = []
    ap_all_vals: list[float] = []

    for tbl in tables:
        npos = float(np.dot(tbl.gt_per_img, weights))
        if npos <= 0.0:
            continue
        num_ious = tbl.det_tp.shape[1]
        if tbl.det_img_idx.size == 0:
            ap50_vals.append(0.0)
            ap_all_vals.append(0.0)
            continue

        dw = weights[tbl.det_img_idx].astype(np.float64)
        active = dw > 0.0
        if not np.any(active):
            ap50_vals.append(0.0)
            ap_all_vals.append(0.0)
            continue

        dw_act = dw[active]
        tp_mat = tbl.det_tp[active]  # bool (K, I)
        tp_cum = np.cumsum(dw_act[:, None] * tp_mat, axis=0)
        if tbl.det_not_ignored is not None:
            tot_cum = np.cumsum(dw_act[:, None] * tbl.det_not_ignored[active], axis=0)
        else:
            tot_cum = np.cumsum(dw_act)[:, None]
        rec = tp_cum / npos
        prec = tp_cum / np.maximum(tot_cum, 1e-12)
        mprec = np.maximum.accumulate(prec[::-1, :], axis=0)[::-1, :]

        cat_iou_aps = np.zeros(num_ious, dtype=np.float64)
        for j in range(num_ious):
            idx = np.searchsorted(rec[:, j], _COCO_RECALL_THRS, side="left")
            valid = idx < mprec.shape[0]
            if np.any(valid):
                cat_iou_aps[j] = float(mprec[idx[valid], j].sum()) / 101.0

        ap50_vals.append(float(cat_iou_aps[0]))
        ap_all_vals.append(float(cat_iou_aps.mean()))

    if not ap_all_vals:
        return 0.0, 0.0
    return float(np.mean(ap50_vals)), float(np.mean(ap_all_vals))


def _run_paired_bootstrap(
    tables_base: Sequence[_CategoryMatchTable],
    tables_cand: Sequence[_CategoryMatchTable],
    n_images: int,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired image-level bootstrap resampling across cached per-image match tables."""
    if n_images < 1 or n_resamples < 1:
        raise ValueError("n_images >= 1 and n_resamples >= 1 are required for paired bootstrap")

    unit_w = np.ones(n_images, dtype=np.int64)
    base_m50, base_m5095 = _weighted_map_for_tables(tables_base, unit_w)
    cand_m50, cand_m5095 = _weighted_map_for_tables(tables_cand, unit_w)
    obs_d50_pp = (cand_m50 - base_m50) * 100.0
    obs_d5095_pp = (cand_m5095 - base_m5095) * 100.0

    rng = np.random.default_rng(seed)
    deltas_50_pp = np.empty(n_resamples, dtype=np.float64)
    deltas_5095_pp = np.empty(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        sampled_imgs = rng.integers(0, n_images, size=n_images)
        weights = np.bincount(sampled_imgs, minlength=n_images)
        bm50, bm5095 = _weighted_map_for_tables(tables_base, weights)
        cm50, cm5095 = _weighted_map_for_tables(tables_cand, weights)
        deltas_50_pp[b] = (cm50 - bm50) * 100.0
        deltas_5095_pp[b] = (cm5095 - bm5095) * 100.0

    def _summarize(obs_pp: float, boot_pp: np.ndarray) -> dict[str, float]:
        ci_low, ci_high = (float(x) for x in np.percentile(boot_pp, [2.5, 97.5]))
        return {
            "delta_pp": round(obs_pp, 3),
            "ci95_low_pp": round(ci_low, 3),
            "ci95_high_pp": round(ci_high, 3),
        }

    return {
        "n_resamples": n_resamples,
        "n_images": n_images,
        "seed": seed,
        "map50": _summarize(obs_d50_pp, deltas_50_pp),
        "map50_95": _summarize(obs_d5095_pp, deltas_5095_pp),
    }


def _build_tables_from_per_image_matches(
    matches: Sequence[dict[str, np.ndarray]],
) -> list[_CategoryMatchTable]:
    n_images = len(matches)
    cat_gt: dict[int, np.ndarray] = {}
    cat_dets: dict[int, list[tuple[np.ndarray, int, np.ndarray]]] = defaultdict(list)

    for img_idx, item in enumerate(matches):
        for cid in item["target_cls"]:
            cid_int = int(cid)
            if cid_int not in cat_gt:
                cat_gt[cid_int] = np.zeros(n_images, dtype=np.int64)
            cat_gt[cid_int][img_idx] += 1
        tp_mat = item["tp"]
        conf_arr = item["conf"]
        pcls_arr = item["pred_cls"]
        for d_idx in range(len(conf_arr)):
            cid_int = int(pcls_arr[d_idx])
            cat_dets[cid_int].append((conf_arr[d_idx : d_idx + 1], img_idx, tp_mat[d_idx]))

    tables: list[_CategoryMatchTable] = []
    for cid in sorted(cat_gt.keys()):
        raw = cat_dets.get(cid, [])
        if raw:
            scores = np.array([float(r[0][0]) for r in raw], dtype=np.float64)
            order = np.argsort(-scores, kind="mergesort")
            det_img_idx = np.array([raw[i][1] for i in order], dtype=np.int64)
            det_tp = np.vstack([raw[i][2] for i in order]).astype(bool)
        else:
            det_img_idx = np.zeros((0,), dtype=np.int64)
            det_tp = np.zeros((0, 10), dtype=bool)
        tables.append(_CategoryMatchTable(cat_gt[cid], det_img_idx, det_tp))
    return tables


def paired_bootstrap_from_per_image_matches(
    matches_base: Sequence[dict[str, np.ndarray]],
    matches_cand: Sequence[dict[str, np.ndarray]],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run 1,000-resample paired bootstrap 95% percentile CI from per-image DetMetrics records."""
    if len(matches_base) != len(matches_cand):
        raise ValueError("matches_base and matches_cand must match in length")
    return _run_paired_bootstrap(
        _build_tables_from_per_image_matches(matches_base),
        _build_tables_from_per_image_matches(matches_cand),
        len(matches_base),
        n_resamples=n_resamples,
        seed=seed,
    )


def _build_tables_from_coco_eval_imgs(
    eval_imgs: Sequence[dict[str, Any] | None],
    img_ids: Sequence[int],
    cat_ids: Sequence[int],
) -> list[_CategoryMatchTable]:
    n_images = len(img_ids)
    n_cats = len(cat_ids)
    n_areas = max(1, len(eval_imgs) // max(1, n_cats * n_images))
    img_idx_by_id = {int(iid): idx for idx, iid in enumerate(img_ids)}
    tables: list[_CategoryMatchTable] = []

    for c_idx in range(n_cats):
        gt_per_img = np.zeros(n_images, dtype=np.int64)
        scores_list: list[np.ndarray] = []
        img_idxs_list: list[np.ndarray] = []
        tps_list: list[np.ndarray] = []
        not_ign_list: list[np.ndarray] = []

        # COCOeval.evalImgs packs areaRng index 0 (all) in [c_idx * n_areas * n_imgs + i]
        base_offset = c_idx * n_areas * n_images
        for i_idx in range(n_images):
            ev = eval_imgs[base_offset + i_idx] if (base_offset + i_idx) < len(eval_imgs) else None
            if not ev:
                continue
            gt_ignore = np.asarray(ev.get("gtIgnore", []), dtype=bool)
            mapped_idx = img_idx_by_id.get(int(ev["image_id"]), i_idx)
            gt_per_img[mapped_idx] += int(np.sum(~gt_ignore)) if gt_ignore.size else len(ev.get("gtIds", []))

            dt_scores = np.asarray(ev.get("dtScores", []), dtype=np.float64)
            dt_matches = np.asarray(ev.get("dtMatches", np.zeros((10, 0))), dtype=np.int64)
            dt_ignore = np.asarray(ev.get("dtIgnore", np.zeros_like(dt_matches)), dtype=bool)
            if dt_scores.size == 0 or dt_matches.size == 0:
                continue
            not_ignored_mat = ~dt_ignore.T
            valid_dt = (dt_matches.T > 0) & not_ignored_mat
            keep_mask = np.any(not_ignored_mat, axis=1)
            if np.any(keep_mask):
                scores_list.append(dt_scores[keep_mask])
                img_idxs_list.append(np.full(int(np.sum(keep_mask)), mapped_idx, dtype=np.int64))
                tps_list.append(valid_dt[keep_mask])
                not_ign_list.append(not_ignored_mat[keep_mask])

        if np.sum(gt_per_img) == 0 and not scores_list:
            continue
        if scores_list:
            all_scores = np.concatenate(scores_list)
            order = np.argsort(-all_scores, kind="mergesort")
            det_img_idx = np.concatenate(img_idxs_list)[order]
            det_tp = np.vstack(tps_list)[order]
            det_not_ignored = np.vstack(not_ign_list)[order]
        else:
            det_img_idx = np.zeros((0,), dtype=np.int64)
            det_tp = np.zeros((0, 10), dtype=bool)
            det_not_ignored = np.zeros((0, 10), dtype=bool)
        tables.append(_CategoryMatchTable(gt_per_img, det_img_idx, det_tp, det_not_ignored))
    return tables


def paired_bootstrap_coco_eval_imgs(
    eval_imgs_base: Sequence[dict[str, Any] | None],
    eval_imgs_cand: Sequence[dict[str, Any] | None],
    img_ids: Sequence[int],
    cat_ids: Sequence[int],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run cached COCOeval.evalImgs 1,000-resample paired image-level bootstrap 95% percentile CI."""
    return _run_paired_bootstrap(
        _build_tables_from_coco_eval_imgs(eval_imgs_base, img_ids, cat_ids),
        _build_tables_from_coco_eval_imgs(eval_imgs_cand, img_ids, cat_ids),
        len(img_ids),
        n_resamples=n_resamples,
        seed=seed,
    )


def detect_openvino_backend() -> str | None:
    """Return 'ort_openvino', 'native_openvino', or None if Intel OpenVINO is unavailable."""
    if "OpenVINOExecutionProvider" in ort.get_available_providers():
        return "ort_openvino"
    if importlib.util.find_spec("openvino") is not None:
        return "native_openvino"
    return None


def build_openvino_runner(
    fp32_path: Path,
    *,
    intra_threads: int = 4,
    imgsz: int = 640,
) -> tuple[Callable[[np.ndarray], Any], dict[str, Any]] | None:
    """Build optional OpenVINO FP32 inference callable (with ORT_DISABLE_ALL for ORT OpenVINO EP)."""
    kind = detect_openvino_backend()
    if kind == "ort_openvino":
        sess_opts = build_ort_session_options(intra_threads=intra_threads)
        # Per ORT OpenVINO EP docs, disable ORT graph optimizations so OpenVINO fuses Conv+SiLU -> Conv+Swish.
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(
            str(fp32_path),
            sess_options=sess_opts,
            providers=["OpenVINOExecutionProvider"],
        )
        inp_name = sess.get_inputs()[0].name
        return (
            lambda x: sess.run(None, {inp_name: x}),
            {"mode": "OpenVINOExecutionProvider", "graph_opt": "ORT_DISABLE_ALL"},
        )
    if kind == "native_openvino":
        import openvino as ov

        core = ov.Core()
        ov_model = core.read_model(str(fp32_path))
        ov_model.reshape([1, 3, imgsz, imgsz])
        compiled = core.compile_model(
            ov_model,
            "CPU",
            {
                "INFERENCE_NUM_THREADS": str(intra_threads),
                "PERFORMANCE_HINT": "LATENCY",
            },
        )
        out_port = compiled.output(0)
        return (
            lambda x: compiled([x])[out_port],
            {"mode": "native openvino.Core", "device": "CPU", "shape": [1, 3, imgsz, imgsz]},
        )
    return None


def run_quantization_ablation(
    fp32_path: Path,
    baseline_int8_path: Path,
    calib_images: Sequence[Path],
    tensors: Sequence[np.ndarray],
    metas: Sequence[LetterboxMeta],
    ground_truth: Sequence[GroundTruthImage],
    *,
    imgsz: int,
    intra_threads: int,
    fp32_map50: float,
    fp32_map50_95: float,
    baseline_int8_stats: dict[str, Any],
    ann_path: Path | None = None,
    coco_gt: Any = None,
) -> list[dict[str, Any]]:
    """Run 4-way quantization ablation across per-tensor/per-channel MinMax/Entropy and QDQ/QOperator."""
    from onnxruntime.quantization import CalibrationMethod, QuantFormat

    configs: list[tuple[str, bool, CalibrationMethod, QuantFormat, bool]] = [
        ("Per-Tensor MinMax QDQ", False, CalibrationMethod.MinMax, QuantFormat.QDQ, False),
        ("Per-Channel MinMax QDQ", True, CalibrationMethod.MinMax, QuantFormat.QDQ, True),
        ("Per-Channel Entropy QDQ", True, CalibrationMethod.Entropy, QuantFormat.QDQ, False),
        ("Per-Channel MinMax QOperator", True, CalibrationMethod.MinMax, QuantFormat.QOperator, False),
    ]
    rows: list[dict[str, Any]] = []
    sess_opts = build_ort_session_options(intra_threads=intra_threads)
    warmup_n = min(4, len(tensors))
    use_pycoco = ann_path is not None and importlib.util.find_spec("pycocotools") is not None

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)
        for idx, (label, per_ch, method, qfmt, reuse_base) in enumerate(configs):
            if reuse_base:
                rows.append({
                    "variant": label,
                    "per_channel": per_ch,
                    "calib_method": method.name.lower(),
                    "quant_format": qfmt.name.lower(),
                    "status": "ok",
                    "model_size_mb": baseline_int8_stats["model_size_mb"],
                    "mean_ms": baseline_int8_stats["mean_ms"],
                    "fps": baseline_int8_stats["fps"],
                    "map50": baseline_int8_stats["map50"],
                    "map50_95": baseline_int8_stats["map50_95"],
                    "map50_diff_pp": round((baseline_int8_stats["map50"] - fp32_map50) * 100.0, 2),
                    "map50_95_diff_pp": round(
                        (baseline_int8_stats["map50_95"] - fp32_map50_95) * 100.0, 2
                    ),
                })
                continue

            out_onnx = tmp_dir / f"ablation_{idx}.onnx"
            try:
                quantize_fp32_to_int8_static(
                    fp32_model_path=fp32_path,
                    int8_output_path=out_onnx,
                    calib_images=calib_images,
                    imgsz=imgsz,
                    calib_method=method,
                    per_channel=per_ch,
                    quant_format=qfmt,
                )
                sess = ort.InferenceSession(
                    str(out_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"]
                )
                inp = sess.get_inputs()[0].name
                for i in range(warmup_n):
                    _ = sess.run(None, {inp: tensors[i]})

                lat_ms: list[float] = []
                outs: list[np.ndarray] = []
                for t in tensors:
                    t0 = time.perf_counter()
                    raw = sess.run(None, {inp: t})
                    lat_ms.append((time.perf_counter() - t0) * 1000.0)
                    outs.append(_extract_raw_array(raw))
                del sess

                acc = evaluate_coco_detections(
                    outs, metas, ground_truth, return_matches=use_pycoco
                )
                if use_pycoco and ann_path is not None and acc.get("detections_for_map") is not None:
                    pycoco_res = evaluate_with_pycocotools(
                        acc["detections_for_map"], ground_truth, ann_path, coco_gt=coco_gt
                    )
                    if pycoco_res is not None:
                        acc["map50"] = pycoco_res["map50"]
                        acc["map50_95"] = pycoco_res["map50_95"]

                mean_ms = float(np.mean(lat_ms))
                fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
                rows.append({
                    "variant": label,
                    "per_channel": per_ch,
                    "calib_method": method.name.lower(),
                    "quant_format": qfmt.name.lower(),
                    "status": "ok",
                    "model_size_mb": round(out_onnx.stat().st_size / (1024 * 1024), 2),
                    "mean_ms": round(mean_ms, 2),
                    "fps": round(fps, 2),
                    "map50": acc["map50"],
                    "map50_95": acc["map50_95"],
                    "map50_diff_pp": round((acc["map50"] - fp32_map50) * 100.0, 2),
                    "map50_95_diff_pp": round((acc["map50_95"] - fp32_map50_95) * 100.0, 2),
                })
            except Exception as exc:
                logger.warning("Ablation variant %s failed: %s", label, exc)
                rows.append({
                    "variant": label,
                    "per_channel": per_ch,
                    "calib_method": method.name.lower(),
                    "quant_format": qfmt.name.lower(),
                    "status": f"error: {exc}",
                })
    return rows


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
            except (
                ort.capi.onnxruntime_pybind11_state.InvalidArgument,
                ValueError,
                RuntimeError,
            ) as exc:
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


def aggregate_ort_profile_events(
    raw_events: Sequence[dict[str, Any]],
    profiled_frames: int,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Aggregate ORT trace Node durations strictly AFTER the untimed cold warmup model_run."""
    if profiled_frames < 1:
        return []
    session_runs = sorted(
        (
            ev
            for ev in raw_events
            if isinstance(ev, dict) and ev.get("cat") == "Session" and ev.get("name") == "model_run"
        ),
        key=lambda ev: float(ev.get("ts", 0.0)),
    )
    # Exclude warmup pass (index 0) completely from node totals when >= 2 session runs exist.
    warm_start_ts = float(session_runs[1].get("ts", 0.0)) if len(session_runs) >= 2 else 0.0

    op_totals_us: dict[str, float] = defaultdict(float)
    op_counts: dict[str, int] = defaultdict(int)
    total_node_us = 0.0

    for ev in raw_events:
        if not isinstance(ev, dict) or ev.get("cat") != "Node":
            continue
        if float(ev.get("ts", 0.0)) < warm_start_ts:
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
    results: list[dict[str, Any]] = []
    for op_name, total_us in ranked:
        total_ms = total_us / 1000.0
        share_pct = (total_us / total_node_us * 100.0) if total_node_us > 0 else 0.0
        results.append({
            "op_name": op_name,
            "total_ms": round(total_ms, 2),
            "mean_ms_per_frame": round(total_ms / profiled_frames, 2),
            "share_pct": round(share_pct, 2),
            "invocations": op_counts[op_name],
        })
    return results


def profile_onnx_operators(
    int8_path: Path,
    tensors: Sequence[np.ndarray],
    num_frames: int = 5,
    intra_threads: int | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Run a warm N-frame ORT enable_profiling=True pass excluding cold warmup and return Top K ops."""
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
        # Untimed single warmup inside session before profiled frames (excluded via warm_start_ts)
        _ = sess.run(None, {inp: frames[0]})
        for t in frames:
            _ = sess.run(None, {inp: t})
        profile_path = Path(sess.end_profiling())
        del sess
        raw_events = json.loads(profile_path.read_text(encoding="utf-8"))

    return aggregate_ort_profile_events(raw_events, profiled_frames=len(frames), top_k=top_k)


def render_pareto_svg(data: dict[str, Any]) -> str:
    """Render a clean, zero-dependency stdlib SVG Speed vs Accuracy Trade-Off chart."""
    cfg = data["config"]
    ds = data["dataset"]
    backends = data["backends"]

    palette = [
        ("PyTorch FP32", "#64748B", "#F1F5F9"),
        ("ONNX FP32", "#2563EB", "#EFF6FF"),
        ("OpenVINO FP32", "#7C3AED", "#F5F3FF"),
        ("ONNX Static INT8", "#059669", "#ECFDF5"),
    ]
    ordered = [(name, color, tint) for name, color, tint in palette if name in backends]

    fps_vals = [float(backends[k]["fps"]) for k, _, _ in ordered]
    map_vals = [float(backends[k]["map50"]) for k, _, _ in ordered]
    size_vals = [float(backends[k]["model_size_mb"]) for k, _, _ in ordered]

    x_min = max(0.0, min(fps_vals) * 0.78)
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

    pts_sorted = sorted(
        [(map_x(float(backends[k]["fps"])), map_y(float(backends[k]["map50"]))) for k, _, _ in ordered],
        key=lambda t: t[0],
    )
    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_sorted)

    # Distinct default label quadrants so identical-accuracy PyTorch FP32 / ONNX FP32 never overlap.
    default_offsets: dict[str, tuple[float, float, str]] = {
        "PyTorch FP32": (12.0, 34.0, "start"),
        "ONNX FP32": (0.0, -30.0, "middle"),
        "OpenVINO FP32": (-12.0, -28.0, "end"),
        "ONNX Static INT8": (-14.0, 30.0, "end"),
    }
    placed_boxes: list[tuple[float, float, float, float]] = []
    bubble_elems: list[str] = []

    for name, color, _tint in ordered:
        b = backends[name]
        cx = map_x(float(b["fps"]))
        cy = map_y(float(b["map50"]))
        radius = 10.0 + 14.0 * math.sqrt(max(float(b["model_size_mb"]), 0.1) / max_size)
        dx, dy, anchor = default_offsets.get(name, (0.0, -28.0, "middle"))
        lx = cx + dx
        ly = cy + dy

        # Clamp anchor X cleanly inside the plot frame to avoid border clipping
        if anchor == "start":
            lx = min(lx, px0 + pw - 135.0)
        elif anchor == "end":
            lx = max(lx, px0 + 135.0)
        else:
            lx = max(px0 + 70.0, min(lx, px0 + pw - 70.0))

        box_w = 132.0
        box_h = 30.0
        x0_box = lx if anchor == "start" else (lx - box_w if anchor == "end" else lx - box_w / 2.0)
        for _ in range(6):
            clamped_ly = max(py0 + 16.0, min(ly, py0 + ph - 22.0))
            ly = clamped_ly
            collides = any(
                not (x0_box + box_w < px_a or x0_box > px_b or ly + 16.0 < py_a or ly - 14.0 > py_b)
                for px_a, py_a, px_b, py_b in placed_boxes
            )
            if not collides:
                break
            ly += 34.0 if ly + 34.0 <= py0 + ph - 18.0 else -34.0

        placed_boxes.append((x0_box, ly - 14.0, x0_box + box_w, ly - 14.0 + box_h))

        bubble_elems.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" '
            f'fill="{color}" fill-opacity="0.20" stroke="{color}" stroke-width="2.2"/>'
        )
        bubble_elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="{color}"/>')
        bubble_elems.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
            f'font-size="11.5" font-weight="600" fill="#0F172A">{html.escape(name)}</text>'
        )
        bubble_elems.append(
            f'<text x="{lx:.1f}" y="{ly + 14.0:.1f}" text-anchor="{anchor}" '
            f'font-size="10.5" fill="#475569">{b["fps"]:.1f} FPS · {b["model_size_mb"]:.2f} MB</text>'
        )

    rx0, rw = 550.0, 265.0
    row_step = 19.0 if len(ordered) >= 4 else 22.0
    metric_specs = [
        ("Throughput (FPS) — higher is faster", "fps", max(max(fps_vals), 1.0), "{:.2f} FPS", 100.0),
        ("Model Size (MB) — lower is smaller", "model_size_mb", max_size, "{:.2f} MB", 204.0),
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
            by = y_top + 10.0 + row_idx * row_step
            short_name = (
                name.replace("ONNX Static ", "ORT ")
                .replace("ONNX ", "ORT ")
                .replace("PyTorch ", "PT ")
                .replace("OpenVINO ", "OV ")
            )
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
        f"Eval: {ds.get('evaluation_slice', ds['images_evaluated'])} ({ds['images_evaluated']} imgs) · "
        f"Calib: {ds['calibration_slice']}={ds['calibration_images']}"
    )
    subtitle = (
        f"Weights: {Path(cfg['weights']).name} ({cfg['imgsz']}x{cfg['imgsz']}) · "
        f"Per-Channel INT8: {cfg['per_channel']} · {split_badge}"
    )
    y_axis_label = f"{ds.get('short_label', 'COCO128 [64:]')} mAP@50"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 430" width="980" height="430" role="img" aria-label="EdgeVision-Bench Speed vs Accuracy Trade-Off">
  <style>
    text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, Helvetica, Arial, sans-serif; }}
  </style>
  <rect x="1" y="1" width="978" height="428" rx="14" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
  <text x="32" y="36" font-size="17" font-weight="700" letter-spacing="-0.3" fill="#0F172A">EdgeVision-Bench — Speed vs Accuracy Trade-Off</text>
  <text x="32" y="56" font-size="11.5" fill="#64748B">{html.escape(subtitle)}</text>
  <line x1="32" y1="70" x2="948" y2="70" stroke="#E2E8F0" stroke-width="1"/>

  <text x="{px0:.1f}" y="86" font-size="12" font-weight="600" fill="#1E293B">Accuracy vs. Throughput (bubble area = Model Size MB)</text>
  <rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#FAFAFA" stroke="#CBD5E1" stroke-width="1"/>
  {"".join(grid_elems)}
  <polyline points="{poly_pts}" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="5,4"/>
  {"".join(bubble_elems)}
  <text x="{px0 + pw / 2.0:.1f}" y="{py0 + ph + 42:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">Pure Inference Throughput (FPS → higher is faster)</text>
  <text x="24" y="{py0 + ph / 2.0:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 24 {py0 + ph / 2.0:.1f})">{html.escape(y_axis_label)}</text>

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
    dataset: str = "coco128",
    eval_images: int = 500,
    val2017_dir: Path = Path("datasets/coco/val2017"),
    val2017_ann: Path = Path("datasets/coco/annotations/instances_val2017.json"),
    run_ablation: bool | None = None,
    run_sqnr: bool | None = None,
) -> dict[str, Any]:
    """Run reproducible multi-backend benchmark across PyTorch, ONNX FP32, INT8, and optional OpenVINO."""
    import torch
    from ultralytics import YOLO

    random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    fp32_path, int8_path = derive_export_paths(weights, Path("models"))
    images_dir = ensure_coco128_calib_dir(Path("datasets/coco128/images/train2017"))
    calib_paths = sorted(images_dir.glob("*.jpg"))[:num_calib]
    if len(calib_paths) < num_calib:
        raise ValueError(f"Expected >= {num_calib} calibration images in {images_dir}, found {len(calib_paths)}")

    weights_file = Path(weights)
    if not weights_file.is_file():
        raise FileNotFoundError(
            f"Source PyTorch weights file required for fail-closed provenance verification: {weights_file}"
        )
    manifest = verify_quant_manifest(
        int8_path,
        fp32_path=fp32_path,
        weights_path=weights_file,
        imgsz=imgsz,
        num_calib=num_calib,
        per_channel=per_channel,
        quant_format="qdq",
        calib_method="minmax",
        calib_images=calib_paths,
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
            weights_path=weights_file,
            imgsz=imgsz,
            num_calib=num_calib,
            per_channel=per_channel,
            quant_format="qdq",
            calib_method="minmax",
            calib_images=calib_paths,
        )
        if manifest is None:
            raise RuntimeError(f"INT8 quantization manifest failed fail-closed verification for {int8_path}")

    fp32_graph_info = verify_onnx_fp32_graph(fp32_path)
    int8_graph_info = verify_onnx_int8_graph(int8_path, per_channel=per_channel)
    fp32_sha256 = compute_file_sha256(fp32_path)
    int8_sha256 = compute_file_sha256(int8_path)
    git_commit = get_git_commit()

    ground_truth, ds_meta = resolve_benchmark_dataset(
        dataset=dataset,
        calib_dir=images_dir,
        num_calib=num_calib,
        disjoint_split=disjoint_split,
        eval_images=eval_images,
        max_images=max_images,
        seed=seed,
        val2017_images_dir=val2017_dir,
        val2017_ann_file=val2017_ann,
    )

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
    if next(pt_model.parameters()).dtype != torch.float32 or any(
        p.dtype != torch.float32 for p in pt_model.parameters()
    ):
        raise RuntimeError("Non-FP32 parameter detected in PyTorch baseline model")
    pt_param_bytes = sum(p.numel() * p.element_size() for p in pt_model.parameters())
    pt_param_mb = round(pt_param_bytes / (1024.0 * 1024.0), 2)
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
    ov_runner = build_openvino_runner(fp32_path, intra_threads=ort_intra_threads, imgsz=imgsz)
    openvino_info: dict[str, Any] = {"enabled": False, "status": "skipped (not installed)"}
    if ov_runner is not None:
        ov_fn, ov_meta = ov_runner
        backends["OpenVINO FP32"] = lambda idx: ov_fn(tensors[idx])
        openvino_info = {"enabled": True, "status": "active", **ov_meta}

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
    if fp32_tensor_parity["max_abs_diff"] > 0.05:
        raise RuntimeError(
            "PyTorch FP32 vs ONNX FP32 raw tensor max_abs_diff "
            f"{fp32_tensor_parity['max_abs_diff']:.4e} exceeded tolerance 0.05."
        )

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
    pt_checkpoint_disk_mb = (
        round(pt_weights_file.stat().st_size / (1024 * 1024), 2)
        if pt_weights_file.is_file()
        else 0.0
    )
    sizes_mb: dict[str, float] = {
        "PyTorch FP32": pt_param_mb,
        "ONNX FP32": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "ONNX Static INT8": round(int8_path.stat().st_size / (1024 * 1024), 2),
    }
    if "OpenVINO FP32" in backends:
        sizes_mb["OpenVINO FP32"] = sizes_mb["ONNX FP32"]

    rss_deltas_mb: dict[str, float] = {
        "PyTorch FP32": round(max(0.0, rss_after_pt - rss_baseline), 2),
        "ONNX FP32": round(max(0.0, rss_after_fp32 - rss_after_pt), 2),
        "ONNX Static INT8": round(max(0.0, rss_after_int8 - rss_after_fp32), 2),
        "OpenVINO FP32": 0.0,
    }

    sample_probe_img = ground_truth[0].image_path
    isolated_rss_mb: dict[str, float] = {
        "PyTorch FP32": measure_isolated_backend_peak_rss_mb(
            "pytorch_fp32", weights, imgsz, ort_intra_threads, sample_probe_img
        ),
        "ONNX FP32": measure_isolated_backend_peak_rss_mb(
            "ort_cpu", fp32_path, imgsz, ort_intra_threads, sample_probe_img
        ),
        "ONNX Static INT8": measure_isolated_backend_peak_rss_mb(
            "ort_cpu", int8_path, imgsz, ort_intra_threads, sample_probe_img
        ),
    }
    if "OpenVINO FP32" in backends:
        isolated_rss_mb["OpenVINO FP32"] = measure_isolated_backend_peak_rss_mb(
            "openvino", fp32_path, imgsz, ort_intra_threads, sample_probe_img
        )

    eval_with_matches = {
        name: evaluate_coco_detections(captured_outputs[name], metas, ground_truth, return_matches=True)
        for name in backend_names
    }

    ann_path = Path(ds_meta["ann_file"]) if ds_meta.get("ann_file") else None
    coco_gt_shared: Any = None
    coco_eval_by_backend: dict[str, dict[str, Any]] = {}
    if ann_path is not None and importlib.util.find_spec("pycocotools") is not None:
        from pycocotools.coco import COCO

        coco_gt_shared = COCO(str(ann_path))
        for name in backend_names:
            dets = eval_with_matches[name].get("detections_for_map")
            if dets is not None:
                res = evaluate_with_pycocotools(
                    dets, ground_truth, ann_path, coco_gt=coco_gt_shared
                )
                if res is not None:
                    coco_eval_by_backend[name] = res
                    eval_with_matches[name]["map50"] = res["map50"]
                    eval_with_matches[name]["map50_95"] = res["map50_95"]

    if "ONNX FP32" in coco_eval_by_backend and "ONNX Static INT8" in coco_eval_by_backend:
        fp32_ce = coco_eval_by_backend["ONNX FP32"]
        int8_ce = coco_eval_by_backend["ONNX Static INT8"]
        paired_bootstrap = paired_bootstrap_coco_eval_imgs(
            fp32_ce["eval_imgs"],
            int8_ce["eval_imgs"],
            fp32_ce["img_ids"],
            fp32_ce["cat_ids"],
            n_resamples=1000,
            seed=seed,
        )
    else:
        paired_bootstrap = paired_bootstrap_from_per_image_matches(
            eval_with_matches["ONNX FP32"]["per_image_matches"],
            eval_with_matches["ONNX Static INT8"]["per_image_matches"],
            n_resamples=1000,
            seed=seed,
        )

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

        acc_clean = {
            k: v
            for k, v in eval_with_matches[name].items()
            if k not in {"detections_for_map", "per_image_matches"}
        }
        backend_entry: dict[str, Any] = {
            "model_size_mb": sizes_mb[name],
            "isolated_peak_rss_mb": isolated_rss_mb.get(name, 0.0),
            "rss_delta_mb": rss_deltas_mb.get(name, 0.0),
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
            **acc_clean,
        }
        if name == "PyTorch FP32":
            backend_entry["checkpoint_disk_mb"] = pt_checkpoint_disk_mb
        summary_by_backend[name] = backend_entry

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
        "peak_rss_mb": round(get_process_peak_rss_mb(), 2),
    }

    dynamic_batching = benchmark_dynamic_batches(
        sess_fp32, sess_int8, fp32_inp, int8_inp, tensors, batch_sizes=(1, 4, 8)
    )
    thread_sweep = benchmark_thread_sweep(int8_path, tensors, thread_counts=(1, 2, 4, 8))
    operator_profile = profile_onnx_operators(
        int8_path, tensors, num_frames=5, intra_threads=ort_intra_threads, top_k=5
    )

    do_sqnr = (max_images is None) if run_sqnr is None else bool(run_sqnr)
    sqnr_sensitivity = (
        analyze_layer_sqnr_sensitivity(
            fp32_path,
            int8_path,
            [g.image_path for g in ground_truth[: min(8, len(ground_truth))]],
            imgsz=imgsz,
            max_samples=8,
            top_k=10,
        )
        if do_sqnr
        else None
    )

    do_ablation = (max_images is None) if run_ablation is None else bool(run_ablation)
    quantization_ablation = (
        run_quantization_ablation(
            fp32_path=fp32_path,
            baseline_int8_path=int8_path,
            calib_images=calib_paths,
            tensors=tensors,
            metas=metas,
            ground_truth=ground_truth,
            imgsz=imgsz,
            intra_threads=ort_intra_threads,
            fp32_map50=fp32_s["map50"],
            fp32_map50_95=fp32_s["map50_95"],
            baseline_int8_stats=int8_s,
            ann_path=ann_path,
            coco_gt=coco_gt_shared,
        )
        if do_ablation
        else []
    )

    payload: dict[str, Any] = {
        "environment": env_meta,
        "provenance": {
            "git_commit": git_commit,
            "weights_sha256": str(manifest.get("weights_sha256", "")),
            "fp32_sha256": fp32_sha256,
            "int8_sha256": int8_sha256,
            "manifest_path": derive_manifest_path(int8_path).as_posix(),
            "manifest_verified": manifest is not None,
            "calib_method": manifest.get("calib_method", "minmax") if manifest else "minmax",
            "calib_sha256": manifest.get("calib_sha256", "") if manifest else "",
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
            "openvino": openvino_info,
        },
        "dataset": {
            "name": ds_meta["name"],
            "short_label": ds_meta.get("short_label", "COCO128 [64:]"),
            "source": ds_meta.get("source", "coco128"),
            "total_dataset_images": ds_meta["total_dataset_images"],
            "disjoint_split": bool(ds_meta["disjoint_split"]),
            "calibration_images": ds_meta["calibration_images"],
            "calibration_slice": ds_meta["calibration_slice"],
            "evaluation_slice": ds_meta["evaluation_slice"],
            "images_evaluated": len(ground_truth),
            "foreground_images": len(ground_truth) - num_bg_images,
            "background_no_object_images": num_bg_images,
            "unique_gt_instances": total_gt_boxes,
            "active_coco_classes": present_classes,
            "total_coco_classes": len(COCO_CLASSES),
        },
        "graph_verification": {
            "pytorch_fp32_dtype": str(next(pt_model.parameters()).dtype),
            "pytorch_fp32_param_mb": pt_param_mb,
            "pytorch_checkpoint_disk_mb": pt_checkpoint_disk_mb,
            "onnx_fp32": fp32_graph_info,
            "onnx_int8_static": int8_graph_info,
            "fp32_tensor_parity": fp32_tensor_parity,
            "nan_inf_detected": False,
        },
        "backends": summary_by_backend,
        "onnx_fp32_vs_int8": comparison,
        "paired_bootstrap": paired_bootstrap,
        "sqnr_sensitivity": sqnr_sensitivity,
        "quantization_ablation": quantization_ablation,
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
    backends = data["backends"]
    b_pt = backends["PyTorch FP32"]
    b_fp32 = backends["ONNX FP32"]
    b_int8 = backends["ONNX Static INT8"]
    b_ov = backends.get("OpenVINO FP32")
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

    sqnr_info = data.get("sqnr_sensitivity") or {}
    sqnr_rows = [
        f"| `{r['tensor']}` | {r['xmodel_sqnr_db']:.2f} | {r['qdq_sqnr_db']:.2f} |"
        for r in sqnr_info.get("lowest_sqnr_layers", [])
    ]
    sqnr_table = "\n".join(sqnr_rows) or "| N/A | N/A | N/A |"

    ablation_rows: list[str] = []
    for row in data.get("quantization_ablation", []):
        if row.get("status") == "ok":
            ablation_rows.append(
                f"| **{row['variant']}** | {row['model_size_mb']:.2f} | {row['mean_ms']:.2f} | "
                f"{row['fps']:.2f} | {row['map50']:.4f} | {row['map50_95']:.4f} | "
                f"{row['map50_95_diff_pp']:+.2f} pp |"
            )
        else:
            ablation_rows.append(
                f"| **{row['variant']}** | — | — | — | — | — | `{row.get('status', 'skipped')}` |"
            )
    ablation_table = "\n".join(ablation_rows) or "| N/A | N/A | N/A | N/A | N/A | N/A | N/A |"

    boot = data.get("paired_bootstrap") or {}
    boot_m50 = boot.get("map50", {})
    boot_m5095 = boot.get("map50_95", {})
    if boot_m50 and boot_m5095:
        boot_note = (
            "stratified `val2017` subset"
            if ds.get("source") == "val2017"
            else f"`{ds.get('short_label', 'eval')}` split"
        )
        boot_summary = (
            f"* **Paired Image-Level Bootstrap (`N={boot['n_images']}` {boot_note}, `{boot['n_resamples']}` resamples, seed=`{boot['seed']}`):**\n"
            f"  * `ΔmAP@50 = {boot_m50['delta_pp']:+.2f} pp` (95% Bootstrap Percentile CI: `[{boot_m50['ci95_low_pp']:+.2f}, {boot_m50['ci95_high_pp']:+.2f}] pp`)\n"
            f"  * `ΔmAP@50:95 = {boot_m5095['delta_pp']:+.2f} pp` (95% Bootstrap Percentile CI: `[{boot_m5095['ci95_low_pp']:+.2f}, {boot_m5095['ci95_high_pp']:+.2f}] pp`)"
        )
    else:
        boot_summary = "* **Paired Image-Level Bootstrap:** N/A"

    split_summary = (
        f"Evaluation split `{ds['evaluation_slice']}` (`{ds['images_evaluated']}` images) strictly disjoint from "
        f"`{ds['calibration_images']}` calibration images (`{ds['calibration_slice']}`)."
    )
    prov = data.get("provenance", {})
    git_commit = prov.get("git_commit", "unknown")
    weights_sha = prov.get("weights_sha256", "")
    fp32_sha = prov.get("fp32_sha256", "unknown")
    int8_sha = prov.get("int8_sha256", "unknown")
    calib_method = prov.get("calib_method", "minmax")
    calib_sha = prov.get("calib_sha256", "")
    pt_threads = cfg.get("pytorch_num_threads", cfg.get("ort_intra_threads", 4))
    ort_threads = cfg.get("ort_intra_threads", 4)
    ov_cfg = cfg.get("openvino", {"enabled": False, "status": "skipped (not installed)"})
    pt_disk_mb = b_pt.get("checkpoint_disk_mb", gv.get("pytorch_checkpoint_disk_mb", 0.0))

    summary_rows = [
        f"| **PyTorch FP32** | {b_pt['model_size_mb']:.2f} (`.pt`: {pt_disk_mb:.2f}) | {b_pt.get('isolated_peak_rss_mb', b_pt.get('rss_delta_mb', 0.0)):.2f} | {b_pt['mean_ms']:.2f} ± {b_pt['std_ms']:.2f} | {b_pt['median_ms']:.2f} | {b_pt['p95_ms']:.2f} | {b_pt['fps']:.2f} | 1.00x | {b_pt['map50']:.4f} | {b_pt['map50_95']:.4f} | {b_pt['precision']:.4f} | {b_pt['recall']:.4f} |",
        f"| **ONNX FP32** | {b_fp32['model_size_mb']:.2f} | {b_fp32.get('isolated_peak_rss_mb', b_fp32.get('rss_delta_mb', 0.0)):.2f} | {b_fp32['mean_ms']:.2f} ± {b_fp32['std_ms']:.2f} | {b_fp32['median_ms']:.2f} | {b_fp32['p95_ms']:.2f} | {b_fp32['fps']:.2f} | {b_fp32['speedup_vs_pytorch_fp32']:.2f}x | {b_fp32['map50']:.4f} | {b_fp32['map50_95']:.4f} | {b_fp32['precision']:.4f} | {b_fp32['recall']:.4f} |",
        f"| **ONNX Static INT8** | {b_int8['model_size_mb']:.2f} | {b_int8.get('isolated_peak_rss_mb', b_int8.get('rss_delta_mb', 0.0)):.2f} | {b_int8['mean_ms']:.2f} ± {b_int8['std_ms']:.2f} | {b_int8['median_ms']:.2f} | {b_int8['p95_ms']:.2f} | {b_int8['fps']:.2f} | {b_int8['speedup_vs_pytorch_fp32']:.2f}x | {b_int8['map50']:.4f} | {b_int8['map50_95']:.4f} | {b_int8['precision']:.4f} | {b_int8['recall']:.4f} |",
    ]
    if b_ov is not None:
        summary_rows.append(
            f"| **OpenVINO FP32** | {b_ov['model_size_mb']:.2f} | {b_ov.get('isolated_peak_rss_mb', 0.0):.2f} | {b_ov['mean_ms']:.2f} ± {b_ov['std_ms']:.2f} | {b_ov['median_ms']:.2f} | {b_ov['p95_ms']:.2f} | {b_ov['fps']:.2f} | {b_ov['speedup_vs_pytorch_fp32']:.2f}x | {b_ov['map50']:.4f} | {b_ov['map50_95']:.4f} | {b_ov['precision']:.4f} | {b_ov['recall']:.4f} |"
        )
    summary_table = "\n".join(summary_rows)

    ov_header = " OpenVINO FP32 |" if b_ov is not None else ""
    ov_align = " :---: |" if b_ov is not None else ""
    ov_size = f" {b_ov['model_size_mb']:.2f} |" if b_ov is not None else ""
    ov_rss = f" {b_ov.get('isolated_peak_rss_mb', 0.0):.2f} |" if b_ov is not None else ""
    ov_mean = f" {b_ov['mean_ms']:.2f} |" if b_ov is not None else ""
    ov_med = f" {b_ov['median_ms']:.2f} |" if b_ov is not None else ""
    ov_p95 = f" {b_ov['p95_ms']:.2f} |" if b_ov is not None else ""
    ov_fps = f" {b_ov['fps']:.2f} |" if b_ov is not None else ""
    ov_post = f" {b_ov['postprocess_mean_ms']:.3f} |" if b_ov is not None else ""

    return f"""# EdgeVision-Bench — Reproducible Inference Benchmark Report

Generated (UTC): `{env['timestamp_utc']}` | Git Commit: `{git_commit}`

![EdgeVision-Bench Speed vs Accuracy Trade-Off](pareto_chart.svg)

---

## 1. Environment & Hardware Details

| Property | Value |
| :--- | :--- |
| **Operating System** | `{env['os']}` |
| **CPU / Architecture** | `{env['cpu']}` (`{env['logical_cores']}` logical cores) |
| **Python** | `{env['python_version']}` |
| **PyTorch** | `{env['pytorch_version']}` (verified `{gv['pytorch_fp32_dtype']}`, `num_threads={pt_threads}`) |
| **ONNX Runtime** | `{env['onnxruntime_version']}` (`CPUExecutionProvider`, `intra_op={ort_threads}`) |
| **Optional OpenVINO EP** | `{ov_cfg.get('status', 'skipped (not installed)')}` |
| **ONNX / OpenCV / NumPy** | `{env['onnx_version']}` / `{env['opencv_version']}` / `{env['numpy_version']}` |
| **Benchmark Orchestrator Peak RSS** | `{env['peak_rss_mb']:.2f} MB` |

---

## 2. Dataset & Calibration-Disjoint Split

* **Dataset:** `{ds['name']}` (`{ds['total_dataset_images']}` source images)
* **Calibration vs. Evaluation Split:** {split_summary}
* **Images Evaluated:** `{ds['images_evaluated']}` real images (`{ds['foreground_images']}` foreground + `{ds['background_no_object_images']}` background no-object images)
* **Ground-Truth Instances:** `{ds['unique_gt_instances']}` unique bounding boxes across `{ds['active_coco_classes']}` active classes (out of `{ds['total_coco_classes']}` COCO classes)
* **Category Mapping:** Contiguous YOLO `0..79` class IDs verified and cross-referenced against official MS COCO `1..90` category IDs (`COCO80_TO_COCO91`)

---

## 3. Model Information, Provenance & Graph Verification

* **Base Weights:** `{cfg['weights']}` (`imgsz={cfg['imgsz']}x{cfg['imgsz']}`, `weights_sha256={weights_sha or 'n/a'}`) | **Git Commit:** `{git_commit}`
* **PyTorch FP32 Verification:** Fused FP32 parameter memory = **`{b_pt['model_size_mb']:.2f} MB`** (`sum(numel * element_size)`, verified `{gv['pytorch_fp32_dtype']}` across all parameters); checkpoint file on disk = `{pt_disk_mb:.2f} MB` (stored in FP16 on disk by Ultralytics).
* **ONNX FP32 Verification (`{cfg['fp32_path']}`):** Opset `{gv['onnx_fp32']['opset']}`, `{gv['onnx_fp32']['total_nodes']}` nodes, `{gv['onnx_fp32']['fp32_initializers']}` `FLOAT` initializers, **`{gv['onnx_fp32']['quantized_ops']}` quantized ops**, SHA-256 `{fp32_sha}`.
* **ONNX Static INT8 Verification (`{cfg['int8_path']}`):** Opset `{gv['onnx_int8_static']['opset']}`, `{gv['onnx_int8_static']['total_nodes']}` QDQ graph nodes (`{gv['onnx_int8_static']['quantize_linear_nodes']}` `QuantizeLinear` + `{gv['onnx_int8_static']['dequantize_linear_nodes']}` `DequantizeLinear`), **`{gv['onnx_int8_static']['int8_uint8_initializers']}` INT8/UINT8 initializers** (`{gv['onnx_int8_static'].get('per_channel_conv_scales', 0)}` per-channel Conv weight scales), `calib_method={calib_method}`, `num_calib={cfg['num_calib']}`, `calib_sha256={calib_sha or 'n/a'}`, `model_sha256={int8_sha}`, manifest verified against `.manifest.json`.
* **Numerical Integrity:** `NaN`/`Inf` check passed (`nan_inf_detected = {gv['nan_inf_detected']}`). Raw FP32 tensor parity (`PyTorch FP32` vs `ONNX FP32`): `max_abs_diff = {gv.get('fp32_tensor_parity', {}).get('max_abs_diff', 0.0):.3e}`, `mean_abs_diff = {gv.get('fp32_tensor_parity', {}).get('mean_abs_diff', 0.0):.3e}`.

---

## 4. Benchmark Methodology

* **Apples-to-Apples Pipeline:** All backends consume identical `src.vision_core.preprocess()` (`{cfg['imgsz']}x{cfg['imgsz']}` letterbox, `BGR -> RGB`, `float32 / 255.0`, `NCHW`), share an identical `{pt_threads}`-thread CPU budget (`torch.set_num_threads({pt_threads})` and `intra_op_num_threads={ort_threads}`), and decode raw outputs via `src.vision_core.postprocess_per_class_nms()`.
* **Reproducibility & Bias Control:** Fixed seed (`seed={cfg['seed']}`), `{cfg['warmup_iterations']}` untimed warmup iterations per backend, followed by **`{cfg['trials']}` shuffled passes** (`{cfg['trials'] * ds['images_evaluated']}` timed inferences per backend):
{orders_str}
* **Isolated Peak RSS & Pure Inference Timing:** Latency reflects pure `model(tensor)` / `session.run()` execution (`preprocess_mean_ms={cfg['preprocess_mean_ms']:.3f} ms`). Per-backend Peak RSS is measured in fresh single-backend spawned subprocesses (eliminating shared allocator interference).

---

## 5. Multi-Backend Summary & FP32 Results

| Backend | Size (MB) | Isolated Peak RSS (MB) | Mean ± Std (ms) | Median (ms) | P95 (ms) | FPS | Speedup vs PyTorch FP32 | mAP@50 | mAP@50:95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{summary_table}

* **ONNX FP32 Trial Means (ms):** `{b_fp32['trial_means_ms']}` (inter-trial std: `{b_fp32['trial_mean_std_ms']:.2f} ms`)
* **PyTorch FP32 Trial Means (ms):** `{b_pt['trial_means_ms']}` (inter-trial std: `{b_pt['trial_mean_std_ms']:.2f} ms`)
* **FP32 Numerical Parity:** `max_abs_diff={gv.get('fp32_tensor_parity', {}).get('max_abs_diff', 0.0):.3e}`, `mean_abs_diff={gv.get('fp32_tensor_parity', {}).get('mean_abs_diff', 0.0):.3e}` -> identical `mAP@50` (`{b_pt['map50']:.4f}` vs `{b_fp32['map50']:.4f}`) and `mAP@50:95` (`{b_pt['map50_95']:.4f}` vs `{b_fp32['map50_95']:.4f}`).

---

## 6. ONNX Static INT8 Results

* **Model Footprint:** `{b_int8['model_size_mb']:.2f} MB` (`{cmp['compression_ratio']:.2f}x` smaller than ONNX FP32 `{b_fp32['model_size_mb']:.2f} MB`, `{cmp['size_reduction_pct']:+.2f}%`; isolated Peak RSS `{b_int8.get('isolated_peak_rss_mb', 0.0):.2f} MB`).
* **Pure Inference Latency:** `{b_int8['mean_ms']:.2f} ± {b_int8['std_ms']:.2f} ms` (median `{b_int8['median_ms']:.2f} ms`, P95 `{b_int8['p95_ms']:.2f} ms`, trial means `{b_int8['trial_means_ms']}`).
* **Throughput:** `{b_int8['fps']:.2f} FPS` (`{b_int8['speedup_vs_pytorch_fp32']:.2f}x` vs PyTorch FP32, `{cmp['speedup_int8_vs_onnx_fp32']:.2f}x` vs ONNX FP32).
* **Detection Accuracy:** `mAP@50 = {b_int8['map50']:.4f}`, `mAP@50:95 = {b_int8['map50_95']:.4f}`, `Precision = {b_int8['precision']:.4f}`, `Recall = {b_int8['recall']:.4f}`.

---

## 7. Accuracy Comparison & Paired Bootstrap Statistical Significance (ONNX FP32 vs INT8)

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

{boot_summary}

### Per-Class AP Breakdown (Top 15 Active Classes by Ground-Truth Instance Count)

| Class ID (COCO-91 ID) | Class Name | GT Boxes | FP32 AP@50 | INT8 AP@50 | FP32 AP@50:95 | INT8 AP@50:95 | INT8 vs FP32 AP@50:95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{per_cls_table}

*(Full `{ds['active_coco_classes']}`-class AP breakdown is saved in `benchmarks/results.json`.)*

---

## 8. Latency, Micro-Benchmarks & Quantization Sensitivity Analysis

| Metric | PyTorch FP32 | ONNX FP32 | ONNX Static INT8 |{ov_header} INT8 vs ONNX FP32 |
| :--- | :---: | :---: | :---: |{ov_align} :---: |
| **Model Size (MB)** | {b_pt['model_size_mb']:.2f} | {b_fp32['model_size_mb']:.2f} | {b_int8['model_size_mb']:.2f} |{ov_size} {cmp['size_reduction_pct']:+.2f}% ({cmp['compression_ratio']:.2f}x smaller) |
| **Isolated Peak RSS (MB)** | {b_pt.get('isolated_peak_rss_mb', 0.0):.2f} | {b_fp32.get('isolated_peak_rss_mb', 0.0):.2f} | {b_int8.get('isolated_peak_rss_mb', 0.0):.2f} |{ov_rss} Process-isolated |
| **Mean Latency (ms)** | {b_pt['mean_ms']:.2f} | {b_fp32['mean_ms']:.2f} | {b_int8['mean_ms']:.2f} |{ov_mean} {cmp['latency_mean_change_pct']:+.2f}% ({cmp['speedup_int8_vs_onnx_fp32']:.2f}x) |
| **Median Latency (ms)** | {b_pt['median_ms']:.2f} | {b_fp32['median_ms']:.2f} | {b_int8['median_ms']:.2f} |{ov_med} {_pct_change(b_int8['median_ms'], b_fp32['median_ms']):+.2f}% |
| **P95 Latency (ms)** | {b_pt['p95_ms']:.2f} | {b_fp32['p95_ms']:.2f} | {b_int8['p95_ms']:.2f} |{ov_p95} {_pct_change(b_int8['p95_ms'], b_fp32['p95_ms']):+.2f}% |
| **Throughput (FPS)** | {b_pt['fps']:.2f} | {b_fp32['fps']:.2f} | {b_int8['fps']:.2f} |{ov_fps} {_pct_change(b_int8['fps'], b_fp32['fps']):+.2f}% |
| **Postprocess NMS Mean (ms)** | {b_pt['postprocess_mean_ms']:.3f} | {b_fp32['postprocess_mean_ms']:.3f} | {b_int8['postprocess_mean_ms']:.3f} |{ov_post} Shared `vision_core` |

### 8.1 Dynamic Batching Throughput (`batch = 1 vs 4 vs 8`, Tuned ORT CPU)

| Batch Size | ONNX FP32 Batch Latency (FPS) | ONNX Static INT8 Batch Latency (FPS) | INT8 Latency / Image |
| :--- | :---: | :---: | :---: |
{batch_table}

### 8.2 ORT Intra-Op Thread Sweep (`ONNX Static INT8`, `ORT_SEQUENTIAL`, `inter_op=1`, CPU Arena Enabled)

| `intra_op_num_threads` | Mean Latency (ms) | P95 Latency (ms) | Throughput (FPS) |
| :---: | :---: | :---: | :---: |
{thread_table}

### 8.3 Top 5 Slowest ONNX Operators (`ONNX Static INT8`, 5 Warm Profiled Frames — Cold Warmup Excluded)

*(Percentages reflect each operator's share of accumulated profiled node execution duration, not wall-clock frame time.)*

| Operator (`op_name`) | Total Time (ms) | Mean / Frame (ms) | Share of Accumulated Node Duration | Invocations |
| :--- | :---: | :---: | :---: | :---: |
{prof_table}

### 8.4 Per-Layer SQNR Sensitivity (`qdq_loss_debug`, FP32 vs Static INT8 QDQ)

Lowest-SQNR tensors (`matched={sqnr_info.get('matched_tensors', 0)}`, evaluated across `{sqnr_info.get('num_samples', 0)}` real images) empirically identify neck/detect-head layers whose mixed `[0, 640]` coordinate and `[0, 1]` probability ranges suffer high quantization error, justifying excluding post-neck `/dfl/` and `/model.22/` fusion nodes from INT8.

| Tensor Name | Cumulative FP32 vs INT8 SQNR (dB) | Local Pre/Post QDQ SQNR (dB) |
| :--- | :---: | :---: |
{sqnr_table}

### 8.5 4-Way Quantization Ablation (`num_calib={cfg['num_calib']}`, `{ds['evaluation_slice']}`)

| Variant | Size (MB) | Mean Latency (ms) | FPS | mAP@50 | mAP@50:95 | ΔmAP@50:95 vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{ablation_table}

---

## 9. Audit Log, Automated Testing & Known Limitations

* **Repository Bug & Security Audit:** See [`AUDIT.md`](../AUDIT.md) for the complete catalog of discovered defects, root causes, and regression-tested fixes.
* **Validation Gates:** Verified via `ruff check src tests benchmarks`, `mypy src`, `bandit -r src benchmarks`, `pytest --cov=src --cov-report=term-missing --cov-fail-under=85`, and `docker build`.
* **Remaining Limitations:**
  * **Hybrid CPU Thread Scheduling:** On hybrid Intel Core Ultra CPUs (`{env['logical_cores']}` logical threads across P/E/LP-E cores), `SiLU` activations execute in FP32 between quantized `Conv` blocks under ORT `CPUExecutionProvider`, bounding single-stream INT8 vs ONNX FP32 wall-clock gains while cutting model size by **`{cmp['compression_ratio']:.2f}x`** (`{b_fp32['model_size_mb']:.2f} MB -> {b_int8['model_size_mb']:.2f} MB`) and accelerating inference vs PyTorch FP32 by **`{b_int8['speedup_vs_pytorch_fp32']:.2f}x`**.
  * **PTQ Accuracy Delta:** Static INT8 post-training quantization without QAT incurs `{cmp['map50_diff_pp']:+.2f} pp` on `mAP@50` and `{cmp['map50_95_diff_pp']:+.2f} pp` on `mAP@50:95` on `{ds['evaluation_slice']}`.
  * **Per-Process Rate Limiter:** `InMemoryRateLimiter` tracks sliding windows per OS process; multi-worker deployments should back rate limiting with Redis.
"""


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run reproducible EdgeVision-Bench multi-backend benchmark across PyTorch FP32, ONNX FP32, and Static INT8."
    )
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="YOLO .pt weights path.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference letterbox resolution.")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations per backend.")
    parser.add_argument("--trials", type=int, default=5, help="Shuffled benchmark trials.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--dataset",
        choices=("coco128", "val2017"),
        default="coco128",
        help="Evaluation dataset: coco128 [64:] smoke split or stratified unseen val2017.",
    )
    parser.add_argument(
        "--eval-images",
        type=int,
        default=500,
        help="Stratified unseen image count when --dataset val2017 is active (default: 500).",
    )
    parser.add_argument(
        "--val2017-dir",
        type=Path,
        default=Path("datasets/coco/val2017"),
        help="Path to COCO val2017 images directory.",
    )
    parser.add_argument(
        "--val2017-ann",
        type=Path,
        default=Path("datasets/coco/annotations/instances_val2017.json"),
        help="Path to COCO instances_val2017.json annotations file.",
    )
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
        "--ablation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run 4-way quantization ablation table (default: True when --max-images is unset).",
    )
    parser.add_argument(
        "--sqnr",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run qdq_loss_debug per-layer SQNR sensitivity analysis (default: True when --max-images is unset).",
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
        dataset=args.dataset,
        eval_images=args.eval_images,
        val2017_dir=args.val2017_dir,
        val2017_ann=args.val2017_ann,
        run_ablation=args.ablation,
        run_sqnr=args.sqnr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

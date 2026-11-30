"""Dynamic YOLOv8 ONNX Opset-17 exporter and Static INT8 QDQ quantizer."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import math
import shutil
import tempfile
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    qdq_loss_debug,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from src.vision_core import preprocess

logger = logging.getLogger("edgevision.export")

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
MIN_CALIB_IMAGES: int = 32
DEFAULT_CALIB_DIR: Path = Path("datasets/coco128/images/train2017")


def derive_export_paths(
    weights: str | Path,
    output_dir: str | Path = "models",
) -> tuple[Path, Path]:
    """Derive FP32 and Static INT8 ONNX output paths dynamically from the --weights stem."""
    name = Path(weights).name.strip()
    stem = Path(weights).stem.strip()
    if not name or not stem or name in {".", ".."} or stem.startswith("."):
        raise ValueError(f"Cannot derive valid model stem from weights={weights!r}")
    out_dir = Path(output_dir)
    return (
        out_dir / f"{stem}_fp32.onnx",
        out_dir / f"{stem}_int8_static.onnx",
    )


def collect_calibration_images(
    calib_dir: str | Path,
    max_images: int = 64,
    min_images: int = MIN_CALIB_IMAGES,
) -> list[Path]:
    """Collect and validate real calibration image paths from calib_dir."""
    directory = Path(calib_dir)
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(f"Calibration directory does not exist: {directory}")

    images = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(images) < min_images:
        raise ValueError(
            f"Static INT8 calibration requires at least {min_images} real images, "
            f"found {len(images)} in {directory}"
        )
    return images[: max(max_images, min_images)]


def derive_manifest_path(int8_output_path: Path) -> Path:
    """Return the JSON provenance sidecar path paired with an exported INT8 ONNX model."""
    return int8_output_path.with_suffix(".manifest.json")


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming 64 KiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_calib_sha256(image_paths: Sequence[Path | str]) -> str:
    """Compute deterministic hex SHA-256 over sorted calibration image filenames and raw bytes."""
    digest = hashlib.sha256()
    resolved = sorted((Path(p) for p in image_paths), key=lambda p: p.name)
    for img_path in resolved:
        digest.update(img_path.name.encode("utf-8"))
        digest.update(b"\x00")
        with img_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65_536), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _resolve_git_dirs(root: Path) -> tuple[Path, Path] | None:
    dot_git = root / ".git"
    if dot_git.is_dir():
        return dot_git, dot_git
    if dot_git.is_file():
        line = dot_git.read_text(encoding="utf-8", errors="ignore").strip()
        if line.startswith("gitdir:"):
            raw_gitdir = line[len("gitdir:") :].strip()
            git_dir = Path(raw_gitdir)
            if not git_dir.is_absolute():
                git_dir = (root / git_dir).resolve()
            commondir_file = git_dir / "commondir"
            common_dir = git_dir
            if commondir_file.is_file():
                raw_common = commondir_file.read_text(encoding="utf-8", errors="ignore").strip()
                if raw_common:
                    cpath = Path(raw_common)
                    common_dir = cpath if cpath.is_absolute() else (git_dir / cpath).resolve()
            return git_dir, common_dir
    return None


def get_git_commit(repo_root: Path | None = None) -> str:
    """Read current git commit SHA from .git directory or worktree gitdir file without subprocess."""
    root = repo_root or Path(__file__).resolve().parent.parent
    dirs = _resolve_git_dirs(root)
    if dirs is None:
        return "unknown"
    git_dir, common_dir = dirs
    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return "unknown"
    head_text = head_file.read_text(encoding="utf-8", errors="ignore").strip()
    if not head_text:
        return "unknown"
    if head_text.startswith("ref: "):
        ref_rel = head_text[5:].strip()
        for base_dir in (git_dir, common_dir):
            ref_file = base_dir / ref_rel
            if ref_file.is_file():
                sha = ref_file.read_text(encoding="utf-8", errors="ignore").strip()
                if sha:
                    return sha
            packed_refs = base_dir / "packed-refs"
            if packed_refs.is_file():
                for line in packed_refs.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not line or line.startswith(("#", "^")):
                        continue
                    parts = line.split(" ", 1)
                    if len(parts) == 2 and parts[1].strip() == ref_rel:
                        return parts[0].strip()
        return "unknown"
    return head_text


def _get_ultralytics_version() -> str:
    try:
        return importlib.metadata.version("ultralytics")
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def write_quant_manifest(
    int8_output_path: Path,
    *,
    fp32_model_path: Path,
    weights: str | Path,
    calib_images: Sequence[Path | str],
    per_channel: bool,
    quant_format: QuantFormat,
    imgsz: int = 640,
    num_calib: int | None = None,
    calib_method: str = "minmax",
    calib_sha256: str | None = None,
) -> Path:
    """Write sidecar provenance manifest alongside an exported Static INT8 ONNX model."""
    manifest_path = derive_manifest_path(int8_output_path)
    calib_paths = [Path(p) for p in calib_images]
    calib_names = [p.name for p in calib_paths]
    if calib_sha256 is not None:
        resolved_calib_sha = calib_sha256
    elif calib_paths and all(p.is_file() for p in calib_paths):
        resolved_calib_sha = compute_calib_sha256(calib_paths)
    else:
        resolved_calib_sha = ""

    weights_file = Path(weights)
    if not weights_file.is_file():
        raise FileNotFoundError(
            f"Cannot write quantization manifest: source weights file not found at {weights_file}"
        )

    payload: dict[str, Any] = {
        "model_sha256": compute_file_sha256(int8_output_path),
        "fp32_sha256": compute_file_sha256(fp32_model_path) if fp32_model_path.is_file() else "",
        "weights": str(weights),
        "weights_sha256": compute_file_sha256(weights_file),
        "imgsz": int(imgsz),
        "num_calib": int(num_calib) if num_calib is not None else len(calib_names),
        "calib_method": calib_method.lower(),
        "calib_sha256": resolved_calib_sha,
        "calib_files": calib_names,
        "per_channel": bool(per_channel),
        "quant_format": quant_format.name.lower(),
        "ultralytics_version": _get_ultralytics_version(),
        "git_commit": get_git_commit(),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path


def read_quant_manifest(int8_output_path: Path) -> dict[str, Any] | None:
    """Load sidecar quantization manifest JSON if present and structurally valid."""
    manifest_path = derive_manifest_path(int8_output_path)
    if not manifest_path.is_file():
        return None
    try:
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def ensure_coco128_calib_dir(calib_dir: str | Path) -> Path:
    """Resolve calib_dir, recovering or downloading coco128 when default path is missing or incomplete."""
    target = Path(calib_dir)
    if target.exists() and not target.is_dir():
        raise NotADirectoryError(f"Calibration path is not a directory: {target}")
    if target.is_dir():
        count = sum(1 for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if count >= MIN_CALIB_IMAGES:
            return target
        if target.resolve() != DEFAULT_CALIB_DIR.resolve():
            raise ValueError(
                f"Custom calibration directory requires >= {MIN_CALIB_IMAGES} images, "
                f"found {count} in {target}"
            )

    if target.resolve() != DEFAULT_CALIB_DIR.resolve():
        raise FileNotFoundError(f"Custom calibration directory not found: {target}")

    local_root = Path("datasets/coco128")
    if local_root.exists():
        logger.warning(
            "Incomplete default calibration cache at %s; clearing before fresh download.",
            local_root,
        )
        shutil.rmtree(local_root)

    try:
        from ultralytics.data.utils import check_det_dataset
    except ImportError as exc:
        raise ImportError(
            "ultralytics is required to auto-download coco128; install requirements-bench.txt"
        ) from exc

    info = check_det_dataset("coco128.yaml")
    downloaded_images = Path(info["train"])
    downloaded_root = downloaded_images.parent.parent
    if downloaded_root.resolve() != local_root.resolve():
        local_root.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(downloaded_root, local_root, dirs_exist_ok=True)

    resolved = target if target.is_dir() else downloaded_images
    recovered_count = (
        sum(1 for p in resolved.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if resolved.is_dir()
        else 0
    )
    if recovered_count < MIN_CALIB_IMAGES:
        raise RuntimeError(
            f"COCO128 calibration recovery left only {recovered_count} images (< {MIN_CALIB_IMAGES}) in {resolved}"
        )
    return resolved


class LetterboxCalibrationDataReader(CalibrationDataReader):
    """Feeds real images through shared vision_core.preprocess() for Static INT8 calibration."""

    def __init__(
        self,
        image_paths: Sequence[Path],
        input_name: str,
        imgsz: int = 640,
        min_images: int = MIN_CALIB_IMAGES,
    ) -> None:
        if len(image_paths) < min_images:
            raise ValueError(
                f"CalibrationDataReader requires >= {min_images} images, got {len(image_paths)}"
            )
        self.image_paths: list[Path] = [Path(p) for p in image_paths]
        self.input_name = input_name
        self.imgsz = imgsz
        self._index = 0
        self.samples_fed = 0
        self.fed_files: list[str] = []
        self.fed_paths: list[Path] = []

    def get_next(self) -> dict[str, np.ndarray] | None:
        while self._index < len(self.image_paths):
            img_path = self.image_paths[self._index]
            self._index += 1
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                logger.warning("Skipping unreadable calibration image: %s", img_path)
                continue
            tensor, _ = preprocess(img_bgr, imgsz=self.imgsz)
            self.samples_fed += 1
            self.fed_files.append(img_path.name)
            self.fed_paths.append(img_path)
            return {self.input_name: tensor}
        return None

    def rewind(self) -> None:
        self._index = 0
        self.samples_fed = 0
        self.fed_files = []
        self.fed_paths = []


def _find_sensitive_head_nodes(model_path: Path) -> list[str]:
    """Identify post-neck coordinate/score fusion nodes whose mixed [0,640] vs [0,1] scale breaks INT8."""
    model = onnx.load(str(model_path))
    non_conv_head_ops = {
        "Concat", "Split", "Sub", "Add", "Mul", "Div", "Sigmoid", "Softmax", "Reshape", "Transpose"
    }
    excluded: list[str] = []
    for node in model.graph.node:
        name = node.name or ""
        if "/dfl/" in name or ("/model.22/" in name and node.op_type in non_conv_head_ops):
            excluded.append(name)
    return excluded


def export_fp32_onnx(
    weights: str | Path,
    fp32_output_path: Path,
    imgsz: int = 640,
    opset: int = 17,
    dynamic: bool = True,
) -> Path:
    """Export PyTorch YOLO weights to verified Opset-17 FP32 ONNX (dynamic batch axis by default)."""
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "ultralytics and torch are required for ONNX export; install requirements-bench.txt"
        ) from exc

    fp32_output_path.parent.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(str(weights))
    if dynamic:
        # Export batch-axis-only dynamic graph (['batch', 3, imgsz, imgsz]) so spatial 640x640 stays static.
        yolo.fuse()
        raw_model: Any = yolo.model
        pt_model = raw_model.to("cpu").float().eval()
        for mod in pt_model.modules():
            if hasattr(mod, "export"):
                mod.export = True
                mod.format = "onnx"
            if hasattr(mod, "dynamic"):
                mod.dynamic = False
        dummy = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32)
        with torch.inference_mode():
            _ = pt_model(dummy)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            torch.onnx.export(
                pt_model,
                (dummy,),
                str(fp32_output_path),
                opset_version=opset,
                input_names=["images"],
                output_names=["output0"],
                dynamic_axes={"images": {0: "batch"}, "output0": {0: "batch"}},
                dynamo=False,
            )
    else:
        exported = yolo.export(
            format="onnx", imgsz=imgsz, opset=opset, simplify=False, dynamic=False
        )
        exported_path = Path(exported)
        if exported_path.resolve() != fp32_output_path.resolve():
            shutil.move(str(exported_path), str(fp32_output_path))

    onnx_model = onnx.load(str(fp32_output_path))
    onnx.checker.check_model(onnx_model)
    logger.info(
        "Verified FP32 ONNX graph (%s, opset=%d, dynamic_batch=%s, %.2f MB)",
        fp32_output_path,
        opset,
        dynamic,
        fp32_output_path.stat().st_size / (1024 * 1024),
    )
    return fp32_output_path


def quantize_fp32_to_int8_static(
    fp32_model_path: Path,
    int8_output_path: Path,
    calib_images: Sequence[Path],
    imgsz: int = 640,
    calib_method: CalibrationMethod = CalibrationMethod.MinMax,
    min_images: int = MIN_CALIB_IMAGES,
    per_channel: bool = True,
    quant_format: QuantFormat = QuantFormat.QDQ,
    stats_out: dict[str, Any] | None = None,
) -> Path:
    """Preprocess FP32 ONNX graph and run Static INT8 quantization with real calibration images."""
    int8_output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        preproc_path = Path(tmpdir) / f"{fp32_model_path.stem}_preproc.onnx"
        try:
            quant_pre_process(
                input_model=str(fp32_model_path),
                output_model_path=str(preproc_path),
                skip_symbolic_shape=False,
            )
        except Exception as exc:
            # ORT SymbolicShapeInference raises bare Exception on symbolic batch or Resize/Split ops
            logger.info("Retrying quant_pre_process with skip_symbolic_shape=True (%s)", exc)
            quant_pre_process(
                input_model=str(fp32_model_path),
                output_model_path=str(preproc_path),
                skip_symbolic_shape=True,
            )

        sess = ort.InferenceSession(str(preproc_path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        del sess

        reader = LetterboxCalibrationDataReader(
            image_paths=calib_images,
            input_name=input_name,
            imgsz=imgsz,
            min_images=min_images,
        )
        excluded_nodes = _find_sensitive_head_nodes(preproc_path)

        quantize_static(
            model_input=str(preproc_path),
            model_output=str(int8_output_path),
            calibration_data_reader=reader,
            quant_format=quant_format,
            op_types_to_quantize=[
                "Conv",
                "MatMul",
                "Gemm",
                "MaxPool",
                "Concat",
                "Split",
                "Resize",
                "Add",
            ],
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=per_channel,
            calibrate_method=calib_method,
            nodes_to_exclude=excluded_nodes,
            extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
        )

        if reader.samples_fed < min_images:
            raise RuntimeError(
                f"Calibration fed only {reader.samples_fed} readable images (< {min_images})"
            )
        if stats_out is not None:
            stats_out["samples_fed"] = reader.samples_fed
            stats_out["calib_files"] = list(reader.fed_files)
            stats_out["calib_paths"] = list(reader.fed_paths)

    onnx.checker.check_model(onnx.load(str(int8_output_path)))
    logger.info(
        "Verified Static INT8 %s ONNX graph (%s, %d calib images, %.2f MB)",
        quant_format.name,
        int8_output_path,
        reader.samples_fed,
        int8_output_path.stat().st_size / (1024 * 1024),
    )
    return int8_output_path


def analyze_layer_sqnr_sensitivity(
    fp32_model_path: Path,
    int8_qdq_model_path: Path,
    sample_images: Sequence[Path],
    *,
    imgsz: int = 640,
    max_samples: int = 8,
    top_k: int = 10,
) -> dict[str, Any]:
    """Rank lowest-SQNR (most quantization-sensitive) intermediate tensors in dB via qdq_loss_debug."""
    selected = [Path(p) for p in sample_images[: max(1, max_samples)]]
    if not selected:
        raise ValueError("analyze_layer_sqnr_sensitivity requires at least one sample image")

    fp32_raw = onnx.load(str(fp32_model_path))
    if not fp32_raw.graph.input:
        raise ValueError(f"FP32 model {fp32_model_path} has no graph inputs")
    input_name = str(fp32_raw.graph.input[0].name)
    del fp32_raw

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        fp32_aug = tmp_path / "fp32_aug.onnx"
        int8_aug = tmp_path / "int8_aug.onnx"
        qdq_loss_debug.modify_model_output_intermediate_tensors(fp32_model_path, fp32_aug)
        qdq_loss_debug.modify_model_output_intermediate_tensors(int8_qdq_model_path, int8_aug)

        fp32_reader = LetterboxCalibrationDataReader(
            selected, input_name=input_name, imgsz=imgsz, min_images=1
        )
        qdq_reader = LetterboxCalibrationDataReader(
            selected, input_name=input_name, imgsz=imgsz, min_images=1
        )
        float_acts = qdq_loss_debug.collect_activations(
            str(fp32_aug),
            fp32_reader,
            execution_providers=["CPUExecutionProvider"],
        )
        qdq_acts = qdq_loss_debug.collect_activations(
            str(int8_aug),
            qdq_reader,
            execution_providers=["CPUExecutionProvider"],
        )

    raw_matched = qdq_loss_debug.create_activation_matching(qdq_acts, float_acts)
    matched = {
        name: entry
        for name, entry in raw_matched.items()
        if "pre_qdq" in entry and "post_qdq" in entry and entry.get("float")
    }
    errors = qdq_loss_debug.compute_activation_error(matched)

    def _safe_sqnr(val: Any) -> float:
        num = float(val)
        return num if math.isfinite(num) else 999.0

    ranked = sorted(
        errors.items(),
        key=lambda kv: (
            _safe_sqnr(kv[1].get("xmodel_err", 999.0)),
            _safe_sqnr(kv[1].get("qdq_err", 999.0)),
            kv[0],
        ),
    )
    lowest = [
        {
            "tensor": name,
            "xmodel_sqnr_db": round(_safe_sqnr(vals.get("xmodel_err", 999.0)), 2),
            "qdq_sqnr_db": round(_safe_sqnr(vals.get("qdq_err", 999.0)), 2),
        }
        for name, vals in ranked[:top_k]
    ]
    if lowest:
        logger.info(
            "Top lowest-SQNR sensitive tensors (FP32 vs INT8 dB): %s",
            ", ".join(f"{r['tensor']}={r['xmodel_sqnr_db']:.2f}dB" for r in lowest[:5]),
        )
    return {
        "num_samples": len(selected),
        "matched_tensors": len(errors),
        "lowest_sqnr_layers": lowest,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export YOLOv8 FP32 ONNX (opset=17) and calibrate Static INT8 QDQ ONNX."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolov8n.pt",
        help="Path or Ultralytics name of YOLO .pt weights (default: yolov8n.pt).",
    )
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=DEFAULT_CALIB_DIR,
        help="Directory of real calibration images (>=32 images, default: coco128 train2017).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models"),
        help="Output directory for <stem>_fp32.onnx and <stem>_int8_static.onnx.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Square letterbox resolution.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    parser.add_argument(
        "--num-calib",
        type=int,
        default=64,
        help="Number of calibration images to feed (>=32, default: 64).",
    )
    parser.add_argument(
        "--calib-method",
        choices=("minmax", "entropy"),
        default="minmax",
        help="Static calibration range estimator.",
    )
    parser.add_argument(
        "--per-channel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable per-channel INT8 weight quantization on Conv layers (default: True).",
    )
    parser.add_argument(
        "--dynamic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export ONNX graph with dynamic batch axis 0 (default: True).",
    )
    parser.add_argument(
        "--quant-format",
        choices=("qdq", "qoperator"),
        default="qdq",
        help="ONNX Runtime static quantization format: qdq (default) or fused qoperator.",
    )
    return parser


def run_export_pipeline(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.num_calib < MIN_CALIB_IMAGES:
        raise ValueError(f"--num-calib must be >= {MIN_CALIB_IMAGES}, got {args.num_calib}")

    fp32_path, int8_path = derive_export_paths(args.weights, args.output_dir)
    calib_dir = ensure_coco128_calib_dir(args.calib_dir)
    calib_images = collect_calibration_images(calib_dir, max_images=args.num_calib)

    export_fp32_onnx(
        weights=args.weights,
        fp32_output_path=fp32_path,
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=getattr(args, "dynamic", True),
    )
    method = (
        CalibrationMethod.Entropy
        if args.calib_method == "entropy"
        else CalibrationMethod.MinMax
    )
    per_channel = getattr(args, "per_channel", True)
    qfmt = (
        QuantFormat.QOperator
        if getattr(args, "quant_format", "qdq") == "qoperator"
        else QuantFormat.QDQ
    )
    quant_stats: dict[str, Any] = {}
    quantize_fp32_to_int8_static(
        fp32_model_path=fp32_path,
        int8_output_path=int8_path,
        calib_images=calib_images,
        imgsz=args.imgsz,
        calib_method=method,
        per_channel=per_channel,
        quant_format=qfmt,
        stats_out=quant_stats,
    )
    fed_paths = quant_stats.get("calib_paths", calib_images)
    samples_fed = quant_stats.get("samples_fed", len(fed_paths))
    write_quant_manifest(
        int8_path,
        fp32_model_path=fp32_path,
        weights=args.weights,
        calib_images=fed_paths,
        per_channel=per_channel,
        quant_format=qfmt,
        imgsz=args.imgsz,
        num_calib=samples_fed,
        calib_method=args.calib_method,
    )
    return fp32_path, int8_path


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    fp32_path, int8_path = run_export_pipeline(args)
    logger.info("Export complete -> FP32: %s | INT8: %s", fp32_path, int8_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

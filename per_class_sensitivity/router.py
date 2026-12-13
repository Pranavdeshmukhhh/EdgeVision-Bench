"""FastAPI integration. Resolves and warms the comparison pair only on first use."""

import hashlib
import json
import os
import threading
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from .analyzer import analyze
from .schemas import Analysis, AnalysisRequest, Backend, ClassAP, Comparison, Frame, Summary

if TYPE_CHECKING:
    from src.app import ONNXVisionEngine, PrometheusMetrics

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = "/api/v1/benchmarks/summary"
ANALYZE = "/api/v1/sensitivity/analyze"
COMPARE = "/api/v1/infer/compare"
PROTECTED = frozenset({SUMMARY, ANALYZE, COMPARE})


@lru_cache(maxsize=1)
def benchmark_summary() -> Summary:
    data = json.loads((ROOT / "benchmarks/results.json").read_text(encoding="utf-8"))
    models = data["backends"]
    base = {c["coco_category_id"]: c for c in models["ONNX FP32"]["per_class_ap"]}
    classes = []
    for row in models["ONNX Static INT8"]["per_class_ap"]:
        category = row["coco_category_id"]
        left, right = base[category]["ap50_95"], row["ap50_95"]
        classes.append(
            ClassAP(
                category_id=category,
                name=row["class_name"],
                support=row["gt_instances"],
                fp32_ap=left,
                int8_ap=right,
                delta_map_pp=round((right - left) * 100, 4),
            )
        )
    comparison = data["onnx_fp32_vs_int8"]
    ci = data["paired_bootstrap"]["map50_95"]
    return Summary(
        dataset=data["dataset"]["short_label"],
        images=data["dataset"]["images_evaluated"],
        openvino="2026.5",
        compression=comparison["compression_ratio"],
        delta_map_pp=comparison["map50_95_diff_pp"],
        ci95_pp=[round(ci[key], 2) for key in ("ci95_low_pp", "ci95_high_pp")],
        models=[
            Backend(name=name, **{k: model[k] for k in Backend.model_fields if k != "name"})
            for name, model in models.items()
        ],
        classes=classes,
    )


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify(fp: Path, quant: Path) -> None:
    try:
        manifest = json.loads(quant.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("per_channel") is not True
            or manifest.get("quant_format") != "qdq"
            or manifest.get("fp32_sha256") != _digest(fp)
            or manifest.get("model_sha256") != _digest(quant)
            or fp.resolve() == quant.resolve()
        ):
            raise ValueError("mismatched graph pair")
    except (OSError, ValueError) as exc:
        raise HTTPException(
            503, "Export matching FP32 + per-channel INT8 QDQ models and manifest."
        ) from exc


def make_router(
    engine: Callable[[], "ONNXVisionEngine"],
    factory: Callable[[Path], "ONNXVisionEngine"],
    decode: Callable[[UploadFile], np.ndarray],
    metrics: "PrometheusMetrics",
) -> APIRouter:
    router = APIRouter(tags=["Astra"])
    lock = threading.Lock()
    pair: tuple[ONNXVisionEngine, ONNXVisionEngine] | None = None

    def resolve() -> tuple["ONNXVisionEngine", "ONNXVisionEngine"]:
        nonlocal pair
        with lock:
            if pair is None:
                quant = engine()
                fp = Path(
                    os.getenv(
                        "EDGEVISION_FP32_MODEL_PATH",
                        str(quant.model_path.with_name("yolov8n_fp32.onnx")),
                    )
                )
                _verify(fp, quant.model_path)
                base = factory(fp)
                base.warmup()
                pair = (base, quant)
            return pair

    @router.get(SUMMARY)
    def summary() -> Summary:
        return benchmark_summary()

    @router.post(ANALYZE)
    def sensitivity(payload: AnalysisRequest) -> Analysis:
        return analyze(payload)

    @router.post(COMPARE)
    def compare(
        file: Annotated[UploadFile, File()],
        conf_thres: Annotated[float, Query(ge=0.05, le=1)] = 0.25,
        iou_thres: Annotated[float, Query(ge=0, le=1)] = 0.45,
    ) -> Comparison:
        image = decode(file)
        fp, quant = resolve()

        def run(model: "ONNXVisionEngine") -> Frame:
            frame = Frame.model_validate(model.predict_bgr(image, conf_thres, iou_thres))
            metrics.record_inference_ms(frame.model, frame.inference_ms)
            metrics.observe_inference_duration(frame.model, frame.inference_ms / 1000)
            metrics.record_queue_wait_ms(frame.model, frame.queue_wait_ms)
            return frame

        return Comparison(fp32=run(fp), int8=run(quant))

    return router

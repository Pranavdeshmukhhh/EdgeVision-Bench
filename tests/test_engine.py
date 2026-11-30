"""Deterministic unit, security, regression, and ONNX Runtime tests for EdgeVision-Bench."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import json
import re
import struct
import sys
import threading
import time
import types
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import httpx
import numpy as np
import onnx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
from onnxruntime.quantization import QuantFormat

from benchmarks.generate_visual_diff import (
    HEADER_HEIGHT_PX,
    class_color_bgr,
    compose_side_by_side,
    draw_detections_panel,
)
from benchmarks.load_test import (
    build_arg_parser as load_build_arg_parser,
)
from benchmarks.load_test import (
    render_load_test_markdown,
    summarize_latencies,
)
from benchmarks.run_edge_bench import (
    aggregate_ort_profile_events,
    detect_openvino_backend,
    get_process_rss_mb,
    load_coco_val2017_ground_truth,
    paired_bootstrap_coco_eval_imgs,
    paired_bootstrap_from_per_image_matches,
    render_pareto_svg,
    render_results_markdown,
    run_benchmark,
    select_stratified_val2017_ids,
    split_coco128_image_paths,
    verify_onnx_fp32_graph,
    verify_onnx_int8_graph,
    verify_quant_manifest,
)
from src import export_onnx
from src.app import (
    ALLOW_UNAUTHENTICATED_ENV_VAR,
    API_KEY_ENV_VAR,
    DISABLE_DOCS_ENV_VAR,
    INTRA_THREADS_ENV_VAR,
    MAX_BATCH_CONTENT_LENGTH,
    MAX_BATCH_IMAGE_PIXELS,
    MAX_BATCH_SIZE,
    MAX_CONCURRENT_INFERENCES_ENV_VAR,
    MAX_IMAGE_PIXELS,
    MAX_SINGLE_CONTENT_LENGTH,
    MAX_UPLOAD_BYTES,
    MICROBATCH_ENV_VAR,
    MODEL_PATH_ENV_VAR,
    DynamicBatcher,
    InMemoryRateLimiter,
    ONNXVisionEngine,
    PrometheusMetrics,
    RateLimiter,
    _EarlyContentLengthGuardMiddleware,
    _inspect_image_dimensions,
    build_ort_session_options,
    create_app,
    sanitize_filename,
)
from src.export_onnx import (
    LetterboxCalibrationDataReader,
    analyze_layer_sqnr_sensitivity,
    build_arg_parser,
    collect_calibration_images,
    derive_export_paths,
    derive_manifest_path,
    ensure_coco128_calib_dir,
    quantize_fp32_to_int8_static,
    read_quant_manifest,
)
from src.vision_core import (
    COCO80_TO_COCO91,
    COCO_CLASSES,
    postprocess_batch_per_class_nms,
    postprocess_per_class_nms,
    preprocess,
    preprocess_batch,
)


def _encode_image(image_bgr: np.ndarray, ext: str = ".jpg") -> bytes:
    ok, buf = cv2.imencode(ext, image_bgr)
    assert ok, "Failed to encode synthetic image"
    return buf.tobytes()


def _build_deterministic_yolo_onnx(
    model_path: Path,
    imgsz: int = 64,
    dynamic_batch: bool = False,
) -> Path:
    """Build a valid Opset-17 ONNX model emitting deterministic YOLOv8 (B, 84, 6) predictions."""
    pred = np.zeros((1, 84, 6), dtype=np.float32)
    # Anchor 0: person (class 0), high confidence
    pred[0, :4, 0] = [32.0, 32.0, 24.0, 24.0]
    pred[0, 4 + 0, 0] = 0.92
    # Anchor 1: duplicate person (class 0) at exact same box -> must be suppressed by NMS
    pred[0, :4, 1] = [32.0, 32.0, 24.0, 24.0]
    pred[0, 4 + 0, 1] = 0.55
    # Anchor 2: bicycle (class 1) at exact same overlapping box -> must be RETAINED by per-class NMS
    pred[0, :4, 2] = [32.0, 32.0, 24.0, 24.0]
    pred[0, 4 + 1, 2] = 0.87
    # Anchor 3: below confidence threshold -> discarded
    pred[0, :4, 3] = [16.0, 16.0, 10.0, 10.0]
    pred[0, 4 + 2, 3] = 0.05

    zero_scale = helper.make_tensor("zero_scale", TensorProto.FLOAT, [1], [0.0])
    base_pred = helper.make_tensor(
        "base_pred", TensorProto.FLOAT, list(pred.shape), pred.flatten().tolist()
    )

    # Collapse C, H, W (axes 1, 2, 3) per batch element so output stays (B, 1, 1) * 0 + (1, 84, 6) -> (B, 84, 6)
    reduce_node = helper.make_node(
        "ReduceMean",
        inputs=["images"],
        outputs=["input_mean"],
        axes=[1, 2, 3],
        keepdims=1,
    )
    mul_node = helper.make_node(
        "Mul",
        inputs=["input_mean", "zero_scale"],
        outputs=["zeroed"],
    )
    reshape_shape = helper.make_tensor("reshape_shape", TensorProto.INT64, [3], [-1, 1, 1])
    reshape_node = helper.make_node(
        "Reshape",
        inputs=["zeroed", "reshape_shape"],
        outputs=["zeroed_3d"],
    )
    add_node = helper.make_node(
        "Add",
        inputs=["zeroed_3d", "base_pred"],
        outputs=["output0"],
    )

    b_dim: int | str = "batch" if dynamic_batch else 1
    graph = helper.make_graph(
        nodes=[reduce_node, mul_node, reshape_node, add_node],
        name="deterministic_yolov8_test",
        inputs=[helper.make_tensor_value_info("images", TensorProto.FLOAT, [b_dim, 3, imgsz, imgsz])],
        outputs=[helper.make_tensor_value_info("output0", TensorProto.FLOAT, [b_dim, 84, 6])],
        initializer=[zero_scale, base_pred, reshape_shape],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.checker.check_model(model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(model_path))
    return model_path


def _build_quantizable_conv_onnx(model_path: Path, imgsz: int = 32) -> Path:
    """Build a small Conv ONNX model to test QDQ static quantization without PyTorch."""
    rng = np.random.default_rng(42)
    weights = rng.normal(0.0, 0.1, size=(4, 3, 3, 3)).astype(np.float32)
    bias = np.zeros((4,), dtype=np.float32)

    w_init = helper.make_tensor("conv_w", TensorProto.FLOAT, list(weights.shape), weights.flatten().tolist())
    b_init = helper.make_tensor("conv_b", TensorProto.FLOAT, [4], bias.tolist())
    conv_node = helper.make_node(
        "Conv",
        inputs=["images", "conv_w", "conv_b"],
        outputs=["output0"],
        kernel_shape=[3, 3],
        pads=[1, 1, 1, 1],
    )
    graph = helper.make_graph(
        nodes=[conv_node],
        name="tiny_conv_quant_test",
        inputs=[helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, imgsz, imgsz])],
        outputs=[helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4, imgsz, imgsz])],
        initializer=[w_init, b_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(model_path))
    return model_path


@pytest.fixture(autouse=True)
def _default_test_auth_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Opt existing non-auth unit tests into explicit local unauthenticated mode by default."""
    monkeypatch.setenv(ALLOW_UNAUTHENTICATED_ENV_VAR, "1")


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def deterministic_onnx_path(tmp_path: Path) -> Path:
    return _build_deterministic_yolo_onnx(tmp_path / "det_yolo.onnx", imgsz=64)


@pytest.fixture
def sample_jpg_bytes(rng: np.random.Generator) -> bytes:
    img = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    return _encode_image(img, ".jpg")


# ---------------------------------------------------------------------------
# 1. Core Preprocessing, Coordinate Restoration & Per-Class NMS Tests
# ---------------------------------------------------------------------------


def test_coco_metadata_integrity() -> None:
    assert len(COCO_CLASSES) == 80
    assert len(COCO80_TO_COCO91) == 80
    assert COCO_CLASSES[0] == "person"
    assert COCO_CLASSES[79] == "toothbrush"
    assert COCO80_TO_COCO91[0] == 1
    assert COCO80_TO_COCO91[79] == 90


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 3),       # Minimal 1x1 image
        (1, 2000, 3),    # Bug #1 regression: extreme banner aspect ratio
        (2000, 1, 3),    # Extreme vertical strip
        (335, 500, 3),   # Odd padding dimensions
        (1080, 1920, 3), # Large HD frame
    ],
)
def test_preprocess_shapes_and_channel_order(shape: tuple[int, int, int]) -> None:
    img = np.zeros(shape, dtype=np.uint8)
    img[:, :, 2] = 255  # Pure Red in BGR
    tensor, meta = preprocess(img, imgsz=640)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0
    assert meta.orig_shape == (shape[0], shape[1])
    assert meta.input_shape == (640, 640)


@pytest.mark.parametrize(
    "bad_input",
    [
        np.zeros((64, 64), dtype=np.uint8),
        np.zeros((64, 64, 4), dtype=np.uint8),
        np.zeros((64, 64, 3), dtype=np.float32),
        np.zeros((0, 64, 3), dtype=np.uint8),
    ],
)
def test_preprocess_rejects_invalid_arrays(bad_input: np.ndarray) -> None:
    with pytest.raises(ValueError):
        preprocess(bad_input, imgsz=640)


@pytest.mark.parametrize(
    "bad_imgsz",
    [0, -64, True, False, (True, 640), (640.5, 640), (640, 640.0), ("640", 640), (640,), "640"],
)
def test_preprocess_rejects_invalid_imgsz_including_bool(bad_imgsz: object) -> None:
    # Bug #2 regression: bool subclasses int in Python and must be rejected
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        preprocess(img, imgsz=bad_imgsz)  # type: ignore[arg-type]


def test_per_class_nms_retains_overlapping_different_classes() -> None:
    """Two identical overlapping boxes of different classes must BOTH survive NMS."""
    raw = np.zeros((1, 84, 3), dtype=np.float32)
    # Identical coordinates [cx=200, cy=200, w=100, h=100]
    raw[0, :4, 0] = [200.0, 200.0, 100.0, 100.0]
    raw[0, 4 + 0, 0] = 0.95  # person
    raw[0, :4, 1] = [200.0, 200.0, 100.0, 100.0]
    raw[0, 4 + 1, 1] = 0.90  # bicycle (100% IoU with person, distinct class -> keep)
    raw[0, :4, 2] = [202.0, 202.0, 100.0, 100.0]
    raw[0, 4 + 0, 2] = 0.60  # duplicate person (high IoU, same class -> suppress)

    dets = postprocess_per_class_nms(raw, conf_thres=0.25, iou_thres=0.45)
    assert len(dets) == 2
    assert [(d.class_id, d.class_name) for d in dets] == [(0, "person"), (1, "bicycle")]
    assert np.allclose(dets[0].bbox, (150.0, 150.0, 250.0, 250.0))


def test_postprocess_filters_nan_inf_and_empty_cases() -> None:
    # Bug #3 regression: NaN / Inf coordinates must never leak into Detection or break JSON
    raw = np.zeros((1, 84, 4), dtype=np.float32)
    raw[0, :4, 0] = [np.nan, 100.0, 50.0, 50.0]
    raw[0, 4, 0] = 0.95
    raw[0, :4, 1] = [100.0, 100.0, np.inf, 50.0]
    raw[0, 4, 1] = 0.92
    raw[0, :4, 2] = [100.0, 100.0, 50.0, 50.0]
    raw[0, 4, 2] = np.nan
    raw[0, :4, 3] = [120.0, 120.0, 40.0, 40.0]
    raw[0, 4 + 2, 3] = 0.88  # Only valid finite box (car)

    dets = postprocess_per_class_nms(raw, conf_thres=0.25, iou_thres=0.45)
    assert len(dets) == 1
    assert dets[0].class_name == "car"
    encoded = json.dumps([d.to_dict() for d in dets], allow_nan=False)
    assert "car" in encoded

    # Empty anchors & all-zero no-object output
    assert postprocess_per_class_nms(np.zeros((1, 84, 0), dtype=np.float32)) == []
    assert postprocess_per_class_nms(np.zeros((1, 84, 20), dtype=np.float32)) == []
    # Single-class / multi_label=False branch
    single_cls = np.zeros((1, 5, 2), dtype=np.float32)
    single_cls[0, :4, 0] = [50.0, 50.0, 20.0, 20.0]
    single_cls[0, 4, 0] = 0.8
    dets_single = postprocess_per_class_nms(
        single_cls, class_names=("person",), multi_label=False
    )
    assert len(dets_single) == 1


# ---------------------------------------------------------------------------
# 2. Dynamic Export Naming & Calibration Pipeline Tests
# ---------------------------------------------------------------------------


def test_dynamic_weights_filename_derivation() -> None:
    fp32_s, int8_s = derive_export_paths("yolov8s.pt")
    assert fp32_s == Path("models/yolov8s_fp32.onnx")
    assert int8_s == Path("models/yolov8s_int8_static.onnx")

    fp32_custom, int8_custom = derive_export_paths("/opt/weights/yolov8m_custom.pt", "artifacts")
    assert fp32_custom == Path("artifacts/yolov8m_custom_fp32.onnx")
    assert int8_custom == Path("artifacts/yolov8m_custom_int8_static.onnx")

    args = build_arg_parser().parse_args(["--weights", "yolov8s.pt", "--num-calib", "32"])
    assert derive_export_paths(args.weights, args.output_dir) == (
        Path("models/yolov8s_fp32.onnx"),
        Path("models/yolov8s_int8_static.onnx"),
    )

    # Bug #4a regression: reject dotfile / traversal stems
    for invalid in ("", ".", "..", ".pt", "models/.."):
        with pytest.raises(ValueError):
            derive_export_paths(invalid)


def test_calibration_reader_and_qdq_quantization(tmp_path: Path, rng: np.random.Generator) -> None:
    calib_dir = tmp_path / "calib_imgs"
    calib_dir.mkdir()
    for i in range(32):
        img = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(calib_dir / f"img_{i:03d}.jpg"), img)

    # Bug #4b regression: passing a file path raises NotADirectoryError
    sample_file = calib_dir / "img_000.jpg"
    with pytest.raises(NotADirectoryError):
        ensure_coco128_calib_dir(sample_file)

    collected = collect_calibration_images(calib_dir, max_images=32)
    assert len(collected) == 32

    with pytest.raises(ValueError):
        LetterboxCalibrationDataReader(collected[:10], input_name="images", imgsz=32)

    fp32_conv = _build_quantizable_conv_onnx(tmp_path / "conv_fp32.onnx", imgsz=32)
    int8_conv = tmp_path / "conv_int8_static.onnx"
    quantize_fp32_to_int8_static(fp32_conv, int8_conv, collected, imgsz=32, min_images=32)

    assert int8_conv.is_file()
    fp32_info = verify_onnx_fp32_graph(fp32_conv)
    int8_info = verify_onnx_int8_graph(int8_conv)
    assert fp32_info["quantized_ops"] == 0
    assert int8_info["int8_uint8_initializers"] >= 1


def test_export_cli_main_and_reader_rewind(
    tmp_path: Path,
    rng: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calib_dir = tmp_path / "calib_cli"
    calib_dir.mkdir()
    for i in range(32):
        img = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
        cv2.imwrite(str(calib_dir / f"c_{i:03d}.jpg"), img)
    # Include one corrupt image to verify graceful warning + skip
    (calib_dir / "corrupt.jpg").write_bytes(b"not-a-jpg")

    imgs = collect_calibration_images(calib_dir, max_images=33)
    reader = LetterboxCalibrationDataReader(imgs, input_name="images", imgsz=32, min_images=32)
    first_batch = reader.get_next()
    assert first_batch is not None and first_batch["images"].shape == (1, 3, 32, 32)
    reader.rewind()
    assert reader.samples_fed == 0

    out_dir = tmp_path / "out_models"

    def _fake_export_fp32(
        weights: str | Path,
        fp32_output_path: Path,
        imgsz: int = 32,
        opset: int = 17,
        dynamic: bool = True,
    ) -> Path:
        return _build_quantizable_conv_onnx(fp32_output_path, imgsz=imgsz)

    monkeypatch.setattr("src.export_onnx.export_fp32_onnx", _fake_export_fp32)
    weights_file = tmp_path / "yolov8s.pt"
    weights_file.write_bytes(b"pt-weights-entropy")
    rc = export_onnx.main([
        "--weights", str(weights_file),
        "--calib-dir", str(calib_dir),
        "--output-dir", str(out_dir),
        "--imgsz", "32",
        "--num-calib", "33",
        "--calib-method", "entropy",
    ])
    assert rc == 0
    assert (out_dir / "yolov8s_fp32.onnx").is_file()
    assert (out_dir / "yolov8s_int8_static.onnx").is_file()
    assert get_process_rss_mb() > 0.0


# ---------------------------------------------------------------------------
# 3. Deterministic ONNX Runtime & FastAPI Security / Endpoint Tests
# ---------------------------------------------------------------------------


def test_deterministic_onnx_runtime_engine(
    deterministic_onnx_path: Path,
    rng: np.random.Generator,
) -> None:
    engine = ONNXVisionEngine(deterministic_onnx_path)
    img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    out = engine.predict_bgr(img, conf_thres=0.25, iou_thres=0.45)

    assert out["model"] == "det_yolo.onnx"
    assert out["count"] == 2
    classes = [(d["class_id"], d["class_name"]) for d in out["detections"]]
    assert classes == [(0, "person"), (1, "bicycle")]
    for key in ("preprocess_ms", "inference_ms", "postprocess_ms", "total_ms"):
        assert out[key] >= 0.0


def test_endpoints_are_plain_synchronous_functions(deterministic_onnx_path: Path) -> None:
    app = create_app(model_path=deterministic_onnx_path)
    checked = 0
    for route in app.routes:
        if getattr(route, "path", None) in {
            "/health",
            "/livez",
            "/readyz",
            "/metrics",
            "/detect",
            "/detect/batch",
        }:
            assert not inspect.iscoroutinefunction(route.endpoint)
            checked += 1
    assert checked == 6


def test_health_detect_and_batch_endpoints(
    deterministic_onnx_path: Path,
    sample_jpg_bytes: bytes,
) -> None:
    app = create_app(model_path=deterministic_onnx_path)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "model_loaded": True,
        "model": "det_yolo.onnx",
        "providers": ["CPUExecutionProvider"],
        "dynamic_batch": False,
    }

    resp = client.post("/detect", files={"file": ("frame.jpg", sample_jpg_bytes, "image/jpeg")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert body["image_shape"] == [120, 160]
    for k in ("preprocess_ms", "inference_ms", "postprocess_ms", "total_ms"):
        assert isinstance(body[k], float) and body[k] >= 0.0

    batch_files = [
        ("files", (f"img_{i}.jpg", sample_jpg_bytes, "image/jpeg")) for i in range(3)
    ]
    batch_resp = client.post("/detect/batch", files=batch_files)
    assert batch_resp.status_code == 200
    bjson = batch_resp.json()
    assert bjson["batch_size"] == 3
    assert len(bjson["results"]) == 3
    assert bjson["total_ms"] >= 0.0

    # Exceeding MAX_BATCH_SIZE (8) -> HTTP 400
    too_many = [
        ("files", (f"img_{i}.jpg", sample_jpg_bytes, "image/jpeg"))
        for i in range(MAX_BATCH_SIZE + 1)
    ]
    assert client.post("/detect/batch", files=too_many).status_code == 400


def test_upload_size_limit_413_and_invalid_image_400(
    deterministic_onnx_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(model_path=deterministic_onnx_path)
    client = TestClient(app)

    oversized = b"0" * (MAX_UPLOAD_BYTES + 1)
    resp_413 = client.post("/detect", files={"file": ("big.bin", oversized, "image/jpeg")})
    assert resp_413.status_code == 413

    resp_empty = client.post("/detect", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert resp_empty.status_code == 400

    # Magic bytes check rejects non-image payload with HTTP 415 before cv2.imdecode
    resp_not_img = client.post("/detect", files={"file": ("bad.jpg", b"%PDF-1.7-fake", "image/jpeg")})
    assert resp_not_img.status_code == 415

    # Corrupt payload that DOES start with JPEG magic bytes still hits cv2.imdecode -> HTTP 400
    resp_corrupt = client.post(
        "/detect", files={"file": ("bad.jpg", b"\xff\xd8\xff\xe0corrupt", "image/jpeg")}
    )
    assert resp_corrupt.status_code == 400

    # Bug #5 regression: oversized pixel count rejected with HTTP 413
    monkeypatch.setattr("src.app.MAX_IMAGE_PIXELS", 1000)
    big_dim_png = _encode_image(np.zeros((64, 64, 3), dtype=np.uint8), ".png")
    assert len(big_dim_png) < MAX_UPLOAD_BYTES
    resp_dim = client.post("/detect", files={"file": ("bomb.png", big_dim_png, "image/png")})
    assert resp_dim.status_code == 413
    assert MAX_IMAGE_PIXELS == 16_777_216


def test_early_content_length_precheck_413(deterministic_onnx_path: Path) -> None:
    """Oversized Content-Length headers must return HTTP 413 BEFORE multipart body spooling."""
    app = create_app(model_path=deterministic_onnx_path)
    client = TestClient(app)

    # Send non-multipart garbage body with oversized Content-Length header; if multipart spooling
    # ran first, Starlette/python-multipart would return 400 malformed body instead of 413!
    r_single = client.post(
        "/detect",
        content=b"unparsed",
        headers={
            "Content-Type": "multipart/form-data; boundary=xyz",
            "Content-Length": str(MAX_SINGLE_CONTENT_LENGTH + 1),
        },
    )
    assert r_single.status_code == 413
    assert "Content-Length" in r_single.json()["detail"]

    r_batch = client.post(
        "/detect/batch",
        content=b"unparsed",
        headers={
            "Content-Type": "multipart/form-data; boundary=xyz",
            "Content-Length": str(MAX_BATCH_CONTENT_LENGTH + 1),
        },
    )
    assert r_batch.status_code == 413

    r_bad_cl = client.post(
        "/detect",
        content=b"abc",
        headers={"Content-Length": "not-an-int"},
    )
    assert r_bad_cl.status_code == 400


def test_per_channel_cli_disjoint_split_and_svg_report(
    tmp_path: Path,
    rng: np.random.Generator,
) -> None:
    # 1. Verify --per-channel (default True) and --no-per-channel
    default_args = build_arg_parser().parse_args([])
    assert default_args.per_channel is True
    no_pc_args = build_arg_parser().parse_args(["--no-per-channel"])
    assert no_pc_args.per_channel is False

    # 2. Verify strictly disjoint [:N] vs [N:] dataset partitioning
    img_dir = tmp_path / "coco_split"
    img_dir.mkdir()
    for i in range(10):
        img = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
        cv2.imwrite(str(img_dir / f"{i:04d}.jpg"), img)

    calib_p, eval_p, total_n = split_coco128_image_paths(img_dir, num_calib=5, disjoint_split=True)
    assert total_n == 10
    assert len(calib_p) == 5 and len(eval_p) == 5
    assert set(calib_p).isdisjoint(set(eval_p))
    assert [p.name for p in calib_p] == [f"{i:04d}.jpg" for i in range(5)]
    assert [p.name for p in eval_p] == [f"{i:04d}.jpg" for i in range(5, 10)]

    _, full_p, _ = split_coco128_image_paths(img_dir, num_calib=5, disjoint_split=False)
    assert len(full_p) == 10

    # 3. Verify dynamic model path rendering (yolov8s, zero hardcoded yolov8n) & stdlib SVG chart
    dummy_backend = {
        "model_size_mb": 22.5,
        "rss_delta_mb": 12.0,
        "mean_ms": 40.0,
        "std_ms": 2.0,
        "trial_mean_std_ms": 0.5,
        "median_ms": 39.5,
        "p95_ms": 44.0,
        "fps": 25.0,
        "speedup_vs_pytorch_fp32": 1.5,
        "trial_means_ms": [40.0, 40.0],
        "map50": 0.68,
        "map50_95": 0.50,
        "precision": 0.72,
        "recall": 0.61,
        "postprocess_mean_ms": 2.1,
        "operating_point": {
            "true_positives": 100,
            "false_positives": 20,
            "false_negatives": 30,
        },
        "per_class_ap": [
            {
                "class_id": 0,
                "coco_category_id": 1,
                "class_name": "person",
                "gt_instances": 50,
                "ap50": 0.80,
                "ap50_95": 0.60,
            }
        ],
    }
    sample_payload = {
        "environment": {
            "timestamp_utc": "2026-11-29T00:00:00+00:00",
            "os": "Linux",
            "cpu": "x86_64",
            "logical_cores": 8,
            "python_version": "3.12.10",
            "pytorch_version": "2.15.0",
            "onnxruntime_version": "1.26.0",
            "onnx_version": "1.23.2",
            "opencv_version": "4.13.0",
            "numpy_version": "2.5.3",
            "peak_rss_mb": 512.0,
        },
        "config": {
            "weights": "yolov8s.pt",
            "fp32_path": "models/yolov8s_fp32.onnx",
            "int8_path": "models/yolov8s_int8_static.onnx",
            "num_calib": 64,
            "per_channel": True,
            "disjoint_split": True,
            "imgsz": 640,
            "warmup_iterations": 5,
            "trials": 2,
            "seed": 42,
            "preprocess_mean_ms": 3.0,
            "trial_backend_orders": [["PyTorch FP32", "ONNX FP32", "ONNX Static INT8"]],
        },
        "dataset": {
            "name": "COCO128",
            "total_dataset_images": 128,
            "disjoint_split": True,
            "calibration_images": 64,
            "calibration_slice": "[:64]",
            "evaluation_slice": "[64:]",
            "images_evaluated": 64,
            "foreground_images": 63,
            "background_no_object_images": 1,
            "unique_gt_instances": 450,
            "active_coco_classes": 60,
            "total_coco_classes": 80,
        },
        "graph_verification": {
            "pytorch_fp32_dtype": "torch.float32",
            "onnx_fp32": {"opset": 17, "total_nodes": 200, "fp32_initializers": 100, "quantized_ops": 0},
            "onnx_int8_static": {
                "opset": 17,
                "total_nodes": 500,
                "quantize_linear_nodes": 120,
                "dequantize_linear_nodes": 200,
                "qlinear_nodes": 0,
                "int8_uint8_initializers": 190,
            },
            "nan_inf_detected": False,
        },
        "backends": {
            "PyTorch FP32": dummy_backend,
            "ONNX FP32": dummy_backend,
            "ONNX Static INT8": dummy_backend,
        },
        "onnx_fp32_vs_int8": {
            "map50_diff_pp": -1.2,
            "map50_rel_pct": -1.76,
            "map50_95_diff_pp": -1.5,
            "map50_95_rel_pct": -3.0,
            "precision_diff_pp": -0.2,
            "recall_diff_pp": -1.8,
            "latency_mean_change_pct": -8.0,
            "speedup_int8_vs_onnx_fp32": 1.09,
            "size_reduction_pct": -72.0,
            "compression_ratio": 3.55,
        },
    }
    md_text = render_results_markdown(sample_payload)
    assert "models/yolov8s_fp32.onnx" in md_text
    assert "models/yolov8s_int8_static.onnx" in md_text
    assert "yolov8n" not in md_text
    assert "AUDIT.md" in md_text

    svg_text = render_pareto_svg(sample_payload)
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    assert "ONNX Static INT8" in svg_text


def test_api_key_authentication_401(
    deterministic_onnx_path: Path,
    sample_jpg_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(model_path=deterministic_onnx_path)
    client = TestClient(app)

    monkeypatch.setenv(API_KEY_ENV_VAR, "edge-secret-2026")
    r_missing = client.post("/detect", files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")})
    assert r_missing.status_code == 401

    r_wrong = client.post(
        "/detect",
        headers={"X-API-Key": "wrong-key"},
        files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")},
    )
    assert r_wrong.status_code == 401

    r_ok = client.post(
        "/detect",
        headers={"X-API-Key": "edge-secret-2026"},
        files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")},
    )
    assert r_ok.status_code == 200


def test_rate_limiter_429(
    deterministic_onnx_path: Path,
    sample_jpg_bytes: bytes,
) -> None:
    limiter = InMemoryRateLimiter(max_requests=60, window_seconds=60.0)
    app = create_app(model_path=deterministic_onnx_path, rate_limiter=limiter)
    client = TestClient(app)

    for _ in range(60):
        r = client.post("/detect", files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")})
        assert r.status_code == 200

    r_limited = client.post("/detect", files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")})
    assert r_limited.status_code == 429
    assert "retry-after" in r_limited.headers


def test_missing_model_handling(
    tmp_path: Path,
    sample_jpg_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(FileNotFoundError):
        create_app(model_path=tmp_path / "does_not_exist.onnx")

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(MODEL_PATH_ENV_VAR, raising=False)
    app = create_app(model_path=None)
    client = TestClient(app)
    assert client.get("/health").json()["model_loaded"] is False
    assert (
        client.post("/detect", files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")}).status_code
        == 503
    )


@pytest.mark.skipif(
    not (
        Path("models/yolov8n_fp32.onnx").is_file()
        and Path("models/yolov8n_int8_static.onnx").is_file()
    ),
    reason="Exported YOLOv8n ONNX models are gitignored and only present in benchmark environments.",
)
def test_exported_fp32_and_int8_smoke(rng: np.random.Generator) -> None:
    fp32_meta = verify_onnx_fp32_graph(Path("models/yolov8n_fp32.onnx"))
    int8_meta = verify_onnx_int8_graph(Path("models/yolov8n_int8_static.onnx"))
    assert fp32_meta["quantized_ops"] == 0
    assert int8_meta["quantize_linear_nodes"] > 0
    assert int8_meta["int8_uint8_initializers"] > 0

    frame = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    for model_file in ("models/yolov8n_fp32.onnx", "models/yolov8n_int8_static.onnx"):
        eng = ONNXVisionEngine(model_file)
        res = eng.predict_bgr(frame, conf_thres=0.25, iou_thres=0.45)
        assert res["inference_ms"] > 0.0
    assert get_process_rss_mb() > 0.0


@pytest.mark.skipif(
    not (
        Path("yolov8n.pt").is_file()
        and Path("models/yolov8n_fp32.onnx").is_file()
        and Path("models/yolov8n_int8_static.onnx").is_file()
        and Path("datasets/coco128/images/train2017").is_dir()
    ),
    reason="Full benchmark smoke test requires local yolov8n weights, ONNX graphs, and coco128.",
)
def test_benchmark_pipeline_smoke(tmp_path: Path) -> None:
    md_out = tmp_path / "smoke_results.md"
    json_out = tmp_path / "smoke_results.json"
    svg_out = tmp_path / "smoke_pareto.svg"
    data = run_benchmark(
        weights="yolov8n.pt",
        imgsz=640,
        warmup=1,
        trials=2,
        seed=42,
        max_images=4,
        results_md_path=md_out,
        results_json_path=json_out,
        pareto_svg_path=svg_out,
    )
    assert md_out.is_file() and json_out.is_file() and svg_out.is_file()
    assert data["environment"]["peak_rss_mb"] > 0.0
    assert data["backends"]["ONNX FP32"]["map50"] >= 0.0
    assert data["backends"]["ONNX Static INT8"]["map50"] >= 0.0


def test_magic_byte_415_formats_and_filename_sanitization(
    deterministic_onnx_path: Path,
    rng: np.random.Generator,
) -> None:
    assert sanitize_filename("../../etc/passwd\x00.jpg") == "passwd_.jpg"
    assert sanitize_filename("../../dir/test\x07file.png") == "test_file.png"
    assert sanitize_filename(r"C:\evil\..\frame (1).png") == "frame_1_.png"
    assert sanitize_filename("..") == "upload.bin"

    app = create_app(model_path=deterministic_onnx_path)
    client = TestClient(app)

    # Unsupported formats -> 415
    for bad_name, bad_bytes in (
        ("doc.pdf", b"%PDF-1.4\n..."),
        ("icon.svg", b"<svg xmlns='http://www.w3.org/2000/svg'></svg>"),
        ("script.txt", b"#!/bin/sh\nrm -rf /"),
    ):
        r = client.post("/detect", files={"file": (bad_name, bad_bytes, "application/octet-stream")})
        assert r.status_code == 415

    # Valid PNG, BMP, & WEBP accepted (200)
    frame = rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
    for ext, mime in ((".png", "image/png"), (".bmp", "image/bmp"), (".webp", "image/webp")):
        payload = _encode_image(frame, ext)
        r_ok = client.post("/detect", files={"file": (f"../../ok{ext}", payload, mime)})
        assert r_ok.status_code == 200

    # Batch preserves sanitized filenames
    png_bytes = _encode_image(frame, ".png")
    r_batch = client.post(
        "/detect/batch",
        files=[("files", ("../../dir/test@file!.png", png_bytes, "image/png"))],
    )
    assert r_batch.status_code == 200
    assert r_batch.json()["results"][0]["filename"] == "test_file_.png"


def test_security_headers_request_id_docs_lock_and_metrics(
    deterministic_onnx_path: Path,
    sample_jpg_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(InMemoryRateLimiter(), RateLimiter)
    monkeypatch.setenv(INTRA_THREADS_ENV_VAR, "2")
    opts = build_ort_session_options()
    assert opts.intra_op_num_threads == 2
    assert opts.inter_op_num_threads == 1

    monkeypatch.setenv(DISABLE_DOCS_ENV_VAR, "1")
    app = create_app(model_path=deterministic_onnx_path)
    client = TestClient(app)

    # Docs disabled in prod lock mode
    for doc_path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(doc_path).status_code == 404

    # Security headers + UUIDv4 X-Request-ID echo & invalid ID regeneration
    valid_uuid = str(uuid.uuid4())
    r_echo = client.get("/health", headers={"X-Request-ID": valid_uuid})
    assert r_echo.status_code == 200
    assert r_echo.headers["x-request-id"] == valid_uuid
    assert r_echo.headers["x-content-type-options"] == "nosniff"
    assert r_echo.headers["x-frame-options"] == "DENY"
    assert r_echo.headers["cache-control"] == "no-store"
    assert r_echo.headers["content-security-policy"] == "default-src 'none'"

    r_regen = client.post(
        "/detect",
        headers={"X-Request-ID": "bad\ninjection"},
        files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")},
    )
    assert r_regen.status_code == 200
    assert uuid.UUID(r_regen.headers["x-request-id"], version=4)
    assert r_regen.headers["x-request-id"] != "bad\ninjection"

    # Trigger one 415 rejection and verify /metrics reports Prometheus counters
    r_415 = client.post("/detect", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r_415.status_code == 415

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert r_metrics.headers["content-type"].startswith("text/plain")
    m_text = r_metrics.text
    assert "edgevision_requests_total" in m_text
    assert "edgevision_rejected_total" in m_text
    assert 'reason="unsupported_media_type"' in m_text
    assert "edgevision_inference_ms_total" in m_text


def test_dynamic_batch_single_call_and_static_fallback(
    tmp_path: Path,
    rng: np.random.Generator,
    sample_jpg_bytes: bytes,
) -> None:
    frames = [rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8) for _ in range(3)]
    batch_t, metas = preprocess_batch(frames, imgsz=64)
    assert batch_t.shape == (3, 3, 64, 64) and len(metas) == 3

    # 1. Dynamic batch ONNX model executes in ONE session.run() call for 3 images
    dyn_path = _build_deterministic_yolo_onnx(tmp_path / "dyn_yolo.onnx", imgsz=64, dynamic_batch=True)
    dyn_engine = ONNXVisionEngine(dyn_path)
    assert dyn_engine.supports_dynamic_batch is True

    run_calls = 0
    orig_session = dyn_engine.session

    class _CountingSession:
        def __getattr__(self, name: str) -> object:
            return getattr(orig_session, name)

        def run(self, output_names: object, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            nonlocal run_calls
            run_calls += 1
            return orig_session.run(output_names, input_feed)

    dyn_engine.session = _CountingSession()  # type: ignore[assignment]
    batch_res = dyn_engine.predict_batch_bgr(frames)
    assert run_calls == 1
    assert batch_res["batched_execution"] is True
    assert batch_res["batch_size"] == 3
    assert all(item["count"] == 2 for item in batch_res["items"])

    # Verify batch postprocessor directly as well
    raw_b = orig_session.run(None, {dyn_engine.input_name: batch_t})[0]
    decoded = postprocess_batch_per_class_nms(raw_b, metas)
    assert len(decoded) == 3 and all(len(d) == 2 for d in decoded)

    # 2. Static batch=1 ONNX model falls back cleanly via FastAPI /detect/batch
    static_path = _build_deterministic_yolo_onnx(tmp_path / "static_yolo.onnx", imgsz=64, dynamic_batch=False)
    app_static = create_app(model_path=static_path)
    client_static = TestClient(app_static)
    assert client_static.get("/health").json()["dynamic_batch"] is False
    r_static = client_static.post(
        "/detect/batch",
        files=[("files", (f"img_{i}.jpg", sample_jpg_bytes, "image/jpeg")) for i in range(3)],
    )
    assert r_static.status_code == 200
    assert r_static.json()["batched_execution"] is False
    assert r_static.json()["batch_size"] == 3


def test_blob_from_image_preprocess_parity(rng: np.random.Generator) -> None:
    """Verify fused cv2.dnn.blobFromImage matches reference RGB/transpose/float32 within 1e-6."""
    img = rng.integers(0, 256, size=(335, 500, 3), dtype=np.uint8)
    tensor, meta = preprocess(img, imgsz=640)

    # Reconstruct reference padded frame using identical letterbox geometry
    s = meta.scale
    new_w, new_h = round(500 * s), round(335 * s)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_l, pad_t = meta.pad
    pad_r = 640 - new_w - pad_l
    pad_b = 640 - new_h - pad_t
    padded = cv2.copyMakeBorder(
        resized, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    ref = np.ascontiguousarray(
        (np.transpose(rgb, (2, 0, 1)).astype(np.float32) * (1.0 / 255.0))[np.newaxis, ...],
        dtype=np.float32,
    )
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert float(np.max(np.abs(tensor - ref))) <= 1e-6


def test_chunked_body_413_abort(
    deterministic_onnx_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streamed Transfer-Encoding: chunked payloads without Content-Length abort with HTTP 413."""
    monkeypatch.setitem(_EarlyContentLengthGuardMiddleware._PATH_LIMITS, "/detect", 256)
    app = create_app(model_path=deterministic_onnx_path)
    client = TestClient(app, raise_server_exceptions=False)

    def _chunk_stream():
        for _ in range(6):
            yield b"A" * 100  # 600 bytes > 256 limit, chunked (no Content-Length)

    resp = client.post(
        "/detect",
        content=_chunk_stream(),
        headers={"Content-Type": "multipart/form-data; boundary=chunkedboundary"},
    )
    assert resp.status_code == 413
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert uuid.UUID(resp.headers["x-request-id"], version=4)
    assert 'reason="payload_too_large"' in client.get("/metrics").text


def test_predecode_header_bomb_413_and_dimension_parsers(
    deterministic_onnx_path: Path,
    rng: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fake <100-byte PNG IHDR declaring 50000x50000 must return 413 BEFORE cv2.imdecode() runs."""
    # 1. Verify header dimension parser on real PNG, BMP, JPEG, WEBP (lossy + lossless)
    img = rng.integers(0, 256, size=(123, 234, 3), dtype=np.uint8)
    for ext, fmt, params in (
        (".png", "png", []),
        (".bmp", "bmp", []),
        (".jpg", "jpeg", []),
        (".webp", "webp", [cv2.IMWRITE_WEBP_QUALITY, 80]),
        (".webp", "webp", [cv2.IMWRITE_WEBP_QUALITY, 101]),
    ):
        ok, buf = cv2.imencode(ext, img, params)
        assert ok
        assert _inspect_image_dimensions(buf.tobytes(), fmt) == (234, 123)

    # 2. Craft 33-byte fake PNG claiming 50000 x 50000 (2.5 billion pixels >> MAX_IMAGE_PIXELS)
    fake_ihdr = (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">IIBBBBB", 50_000, 50_000, 8, 2, 0, 0, 0)
        + b"\x00\x00\x00\x00"
    )
    assert len(fake_ihdr) < 100

    def _forbid_imdecode(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("cv2.imdecode must NOT be called on oversized header bomb")

    monkeypatch.setattr("src.app.cv2.imdecode", _forbid_imdecode)
    app = create_app(model_path=deterministic_onnx_path)
    client = TestClient(app)

    resp = client.post("/detect", files={"file": ("bomb.png", fake_ihdr, "image/png")})
    assert resp.status_code == 413
    assert "50000x50000" in resp.json()["detail"]


def test_prometheus_cardinality_capping_and_metrics_auth(
    deterministic_onnx_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown 404 paths map to __unmatched__ and /metrics enforces X-API-Key when configured."""
    app = create_app(model_path=deterministic_onnx_path)
    client = TestClient(app)

    for probe in ("/probe-a", "/wp-admin", "/scan-999"):
        assert client.get(probe).status_code == 404

    monkeypatch.setenv(API_KEY_ENV_VAR, "metrics-secret")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"X-API-Key": "wrong"}).status_code == 401

    m_resp = client.get("/metrics", headers={"X-API-Key": "metrics-secret"})
    assert m_resp.status_code == 200
    body = m_resp.text
    assert 'edgevision_requests_total{path="__unmatched__",status="404"} 3' in body
    for probe in ("/probe-a", "/wp-admin", "/scan-999"):
        assert probe not in body


def test_lifespan_warmup_semaphore_and_qoperator_export(
    tmp_path: Path,
    deterministic_onnx_path: Path,
    rng: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify startup lifespan warmup, concurrency semaphore config, and --quant-format qoperator."""
    monkeypatch.setenv(MAX_CONCURRENT_INFERENCES_ENV_VAR, "3")
    app = create_app(model_path=deterministic_onnx_path)
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is True
        engine = app.state.engine_state["engine"]
        assert engine is not None and engine.max_concurrent_inferences == 3

    args = build_arg_parser().parse_args(["--quant-format", "qoperator"])
    assert args.quant_format == "qoperator"

    calib_dir = tmp_path / "qop_calib"
    calib_dir.mkdir()
    for i in range(32):
        cv2.imwrite(
            str(calib_dir / f"q_{i:02d}.jpg"),
            rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8),
        )
    fp32_conv = _build_quantizable_conv_onnx(tmp_path / "conv_fp32.onnx", imgsz=32)
    qop_out = tmp_path / "conv_qop_int8.onnx"
    quantize_fp32_to_int8_static(
        fp32_conv,
        qop_out,
        collect_calibration_images(calib_dir, max_images=32),
        imgsz=32,
        min_images=32,
        quant_format=QuantFormat.QOperator,
    )
    info = verify_onnx_int8_graph(qop_out)
    assert info["qlinear_nodes"] >= 1 and info["int8_uint8_initializers"] >= 1


def test_interactive_demo_route_and_scoped_csp(
    deterministic_onnx_path: Path,
    sample_jpg_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /demo serves self-contained HTML + scoped CSP only when docs are enabled."""
    monkeypatch.delenv(DISABLE_DOCS_ENV_VAR, raising=False)
    app = create_app(model_path=deterministic_onnx_path)
    client = TestClient(app)

    demo_resp = client.get("/demo")
    assert demo_resp.status_code == 200
    assert demo_resp.headers["content-type"].startswith("text/html")
    csp = demo_resp.headers["content-security-policy"]
    assert "'unsafe-inline'" not in csp
    assert "default-src 'self'" in csp
    assert "script-src 'sha256-" in csp
    assert "style-src 'sha256-" in csp
    assert "img-src 'self' blob: data:" in csp
    assert "connect-src 'self'" in csp
    assert demo_resp.headers["x-content-type-options"] == "nosniff"
    assert demo_resp.headers["x-frame-options"] == "DENY"
    assert demo_resp.headers["cache-control"] == "no-store"
    assert "<canvas" in demo_resp.text and "preprocess_ms" in demo_resp.text

    # API routes retain strict default-src 'none' CSP
    assert client.get("/health").headers["content-security-policy"] == "default-src 'none'"
    r_detect = client.post("/detect", files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")})
    assert r_detect.status_code == 200
    assert r_detect.headers["content-security-policy"] == "default-src 'none'"

    metrics_resp = client.get("/metrics")
    assert metrics_resp.headers["content-security-policy"] == "default-src 'none'"
    assert 'edgevision_requests_total{path="/demo",status="200"} 1' in metrics_resp.text

    # EDGEVISION_DISABLE_DOCS=1 disables /demo alongside /docs, /redoc, /openapi.json
    monkeypatch.setenv(DISABLE_DOCS_ENV_VAR, "1")
    locked_client = TestClient(create_app(model_path=deterministic_onnx_path))
    locked_demo = locked_client.get("/demo")
    assert locked_demo.status_code == 404
    assert locked_demo.headers["content-security-policy"] == "default-src 'none'"


def test_generate_visual_diff_rendering(
    tmp_path: Path,
    rng: np.random.Generator,
) -> None:
    """Verify visual diff panel renderer handles edge-clamped pills and side-by-side layout."""
    frame = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
    dets = [
        {"bbox": [4.0, 0.0, 120.0, 95.0], "confidence": 0.91, "class_id": 5, "class_name": "bus"},
        {"bbox": [60.0, 40.0, 110.0, 180.0], "confidence": 0.88, "class_id": 0, "class_name": "person"},
    ]
    assert class_color_bgr(0) == class_color_bgr(8)
    left = draw_detections_panel(
        frame,
        dets,
        header_title="ONNX FP32: 12.24 MB | 54.3 ms",
        header_subtitle="2 detections",
        accent_bgr=(235, 160, 52),
    )
    right = draw_detections_panel(
        frame,
        dets[:1],
        header_title="ONNX Static INT8: 3.48 MB | 42.8 ms",
        header_subtitle="1 detection",
        accent_bgr=(129, 185, 16),
    )
    combined = compose_side_by_side(left, right, divider_px=4)
    out_png = tmp_path / "visual_diff.png"
    assert cv2.imwrite(str(out_png), combined)
    loaded = cv2.imread(str(out_png))
    assert loaded is not None
    assert loaded.shape == (240 + HEADER_HEIGHT_PX, 320 * 2 + 4, 3)


def test_fail_closed_auth_503_and_key_precedence(
    deterministic_onnx_path: Path,
    sample_jpg_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject protected routes with 503 when neither key nor explicit opt-in is set."""
    monkeypatch.delenv(API_KEY_ENV_VAR, raising=False)
    monkeypatch.delenv(ALLOW_UNAUTHENTICATED_ENV_VAR, raising=False)

    app = create_app(model_path=deterministic_onnx_path)
    client = TestClient(app)

    assert client.get("/livez").status_code == 200
    assert client.get("/metrics").status_code == 503
    assert client.post("/detect", files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")}).status_code == 503
    assert client.post("/detect/batch", files=[("files", ("f.jpg", sample_jpg_bytes, "image/jpeg"))]).status_code == 503

    # EDGEVISION_API_KEY takes precedence even if EDGEVISION_ALLOW_UNAUTHENTICATED=1 is set
    monkeypatch.setenv(ALLOW_UNAUTHENTICATED_ENV_VAR, "1")
    monkeypatch.setenv(API_KEY_ENV_VAR, "strict-key")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"X-API-Key": "strict-key"}).status_code == 200


def test_pre_auth_body_non_ingestion(
    deterministic_onnx_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ASGI pre-body guard must reject 401 and 503 without ever calling ASGI receive()."""
    app = create_app(model_path=deterministic_onnx_path)

    async def _invoke(headers: list[tuple[bytes, bytes]]) -> tuple[int, int]:
        receive_calls = 0
        sent: list[dict[str, object]] = []
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/detect",
            "raw_path": b"/detect",
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 55555),
            "server": ("testserver", 80),
        }

        async def _spy_receive() -> dict[str, object]:
            nonlocal receive_calls
            receive_calls += 1
            return {"type": "http.request", "body": b"huge-body", "more_body": False}

        async def _collect_send(message: dict[str, object]) -> None:
            sent.append(message)

        await app(scope, _spy_receive, _collect_send)
        start = next(m for m in sent if m["type"] == "http.response.start")
        return int(start["status"]), receive_calls  # type: ignore[arg-type]

    monkeypatch.delenv(API_KEY_ENV_VAR, raising=False)
    monkeypatch.delenv(ALLOW_UNAUTHENTICATED_ENV_VAR, raising=False)
    status_503, calls_503 = asyncio.run(_invoke([(b"content-length", b"999999")]))
    assert status_503 == 503 and calls_503 == 0

    monkeypatch.setenv(API_KEY_ENV_VAR, "expected-key")
    status_401, calls_401 = asyncio.run(
        _invoke([(b"x-api-key", b"bad-key"), (b"content-length", b"999999")])
    )
    assert status_401 == 401 and calls_401 == 0


def test_rate_limit_runs_before_auth_401_to_429(
    deterministic_onnx_path: Path,
    sample_jpg_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rate limiter must execute before API-key check so invalid-key floods trigger 429."""
    monkeypatch.setenv(API_KEY_ENV_VAR, "expected-secret")
    limiter = InMemoryRateLimiter(max_requests=3, window_seconds=60.0)
    app = create_app(model_path=deterministic_onnx_path, rate_limiter=limiter)
    client = TestClient(app)

    for _ in range(3):
        r = client.post(
            "/detect",
            headers={"X-API-Key": "wrong-key"},
            files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")},
        )
        assert r.status_code == 401

    r_429 = client.post(
        "/detect",
        headers={"X-API-Key": "wrong-key"},
        files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")},
    )
    assert r_429.status_code == 429
    assert "retry-after" in r_429.headers


def test_inference_ms_excludes_semaphore_wait_and_tracks_queue_wait_ms(
    deterministic_onnx_path: Path,
    sample_jpg_bytes: bytes,
) -> None:
    """inference_ms captures only session.run(); semaphore wait is isolated in queue_wait_ms."""
    app = create_app(model_path=deterministic_onnx_path)
    with TestClient(app) as client:
        engine = app.state.engine_state["engine"]
        assert engine is not None

        orig_sem = engine._infer_semaphore

        class _DelayedAcquireSemaphore:
            def __enter__(self) -> bool:
                acquired = orig_sem.__enter__()
                time.sleep(0.08)
                return acquired

            def __exit__(self, *args: object) -> None:
                orig_sem.__exit__(*args)

        engine._infer_semaphore = _DelayedAcquireSemaphore()  # type: ignore[assignment]
        resp = client.post("/detect", files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")})

        assert resp.status_code == 200
        body = resp.json()
        assert body["queue_wait_ms"] >= 70.0
        assert body["inference_ms"] < 40.0
        assert "edgevision_queue_wait_ms_total" in client.get("/metrics").text


def test_livez_200_and_readyz_503_vs_200(
    tmp_path: Path,
    deterministic_onnx_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /livez stays 200 while /readyz returns 503 until model is loaded and warmed up."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(MODEL_PATH_ENV_VAR, raising=False)

    no_model_client = TestClient(create_app(model_path=None))
    assert no_model_client.get("/livez").status_code == 200
    assert no_model_client.get("/readyz").status_code == 503

    app_unwarmed = create_app(model_path=deterministic_onnx_path)
    assert TestClient(app_unwarmed).get("/readyz").status_code == 503

    with TestClient(app_unwarmed) as warmed_client:
        assert warmed_client.get("/livez").status_code == 200
        r_ready = warmed_client.get("/readyz")
        assert r_ready.status_code == 200
        assert r_ready.json()["model_loaded"] is True


def test_unhandled_500_emits_security_headers_request_id_and_metric(
    deterministic_onnx_path: Path,
) -> None:
    """Unhandled exceptions still emit security headers, X-Request-ID, and status=500 metric."""
    app = create_app(model_path=deterministic_onnx_path)

    @app.get("/_boom")
    def _boom() -> dict[str, str]:
        raise RuntimeError("simulated crash")

    client = TestClient(app)
    r_500 = client.get("/_boom")
    assert r_500.status_code == 500
    assert r_500.headers["x-content-type-options"] == "nosniff"
    assert r_500.headers["x-frame-options"] == "DENY"
    assert r_500.headers["cache-control"] == "no-store"
    assert r_500.headers["content-security-policy"] == "default-src 'none'"
    assert uuid.UUID(r_500.headers["x-request-id"], version=4)
    assert 'edgevision_requests_total{path="__unmatched__",status="500"} 1' in client.get("/metrics").text


def test_fail_closed_header_parser_never_calls_imdecode_and_conf_thres_bounds(
    deterministic_onnx_path: Path,
    sample_jpg_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unparseable supported headers reject with 400 pre-imdecode; conf_thres < 0.05 returns 422."""
    app = create_app(model_path=deterministic_onnx_path)
    client = TestClient(app)

    assert (
        client.post(
            "/detect?conf_thres=0.01",
            files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/detect/batch?conf_thres=0.04",
            files=[("files", ("f.jpg", sample_jpg_bytes, "image/jpeg"))],
        ).status_code
        == 422
    )

    def _forbid_imdecode(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("cv2.imdecode must NOT be called when header parsing returns None")

    monkeypatch.setattr("src.app.cv2.imdecode", _forbid_imdecode)
    resp = client.post(
        "/detect",
        files={"file": ("truncated.jpg", b"\xff\xd8\xff\xe0corrupt", "image/jpeg")},
    )
    assert resp.status_code == 400
    assert "JPEG" in resp.json()["detail"]


def test_supports_dynamic_batch_rejects_static_batch_gt_1() -> None:
    """Only symbolic string or None batch dimension qualifies as dynamic batching."""
    assert ONNXVisionEngine._supports_dynamic_batch(["batch", 3, 640, 640]) is True
    assert ONNXVisionEngine._supports_dynamic_batch([None, 3, 640, 640]) is True
    assert ONNXVisionEngine._supports_dynamic_batch([1, 3, 640, 640]) is False
    assert ONNXVisionEngine._supports_dynamic_batch([4, 3, 640, 640]) is False
    assert ONNXVisionEngine._supports_dynamic_batch([3, 640, 640]) is False


def test_quant_manifest_and_incomplete_calib_dir_recovery(
    tmp_path: Path,
    rng: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify .manifest.json creation/validation and ensure_coco128_calib_dir incomplete-dir recovery."""
    # 1. Manifest export & verification via export CLI
    calib_dir = tmp_path / "m_calib"
    calib_dir.mkdir()
    for i in range(32):
        cv2.imwrite(
            str(calib_dir / f"m_{i:02d}.jpg"),
            rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8),
        )
    out_dir = tmp_path / "m_out"

    def _fake_export_fp32(
        weights: str | Path,
        fp32_output_path: Path,
        imgsz: int = 32,
        opset: int = 17,
        dynamic: bool = True,
    ) -> Path:
        return _build_quantizable_conv_onnx(fp32_output_path, imgsz=imgsz)

    monkeypatch.setattr("src.export_onnx.export_fp32_onnx", _fake_export_fp32)
    weights_file = tmp_path / "yolov8s.pt"
    weights_file.write_bytes(b"pt-weights-manifest")
    rc = export_onnx.main([
        "--weights", str(weights_file),
        "--calib-dir", str(calib_dir),
        "--output-dir", str(out_dir),
        "--imgsz", "32",
        "--num-calib", "32",
    ])
    assert rc == 0

    int8_path = out_dir / "yolov8s_int8_static.onnx"
    manifest_path = derive_manifest_path(int8_path)
    assert manifest_path.is_file()
    manifest = read_quant_manifest(int8_path)
    assert manifest is not None
    assert manifest["num_calib"] == 32
    assert manifest["imgsz"] == 32
    assert manifest["per_channel"] is True
    assert manifest["quant_format"] == "qdq"
    assert len(manifest["calib_files"]) == 32
    assert verify_quant_manifest(int8_path, weights_path=weights_file, imgsz=32, num_calib=32, per_channel=True, quant_format="qdq") is not None
    assert verify_quant_manifest(int8_path, weights_path=weights_file, imgsz=64, num_calib=32, per_channel=True, quant_format="qdq") is None
    assert verify_quant_manifest(int8_path, num_calib=64, per_channel=True, quant_format="qdq") is None

    # 2. ensure_coco128_calib_dir recovers incomplete default directory (< 32 images)
    work_root = tmp_path / "fake_repo"
    default_imgs = work_root / "datasets" / "coco128" / "images" / "train2017"
    default_imgs.mkdir(parents=True)
    for i in range(3):
        cv2.imwrite(str(default_imgs / f"partial_{i}.jpg"), np.zeros((16, 16, 3), dtype=np.uint8))

    fresh_imgs = tmp_path / "ultralytics_cache" / "coco128" / "images" / "train2017"
    fresh_imgs.mkdir(parents=True)
    for i in range(34):
        cv2.imwrite(str(fresh_imgs / f"fresh_{i:02d}.jpg"), np.zeros((16, 16, 3), dtype=np.uint8))

    fake_utils = types.ModuleType("ultralytics.data.utils")
    fake_utils.check_det_dataset = lambda _name: {"train": str(fresh_imgs)}  # type: ignore[attr-defined]
    fake_data = types.ModuleType("ultralytics.data")
    fake_data.utils = fake_utils  # type: ignore[attr-defined]
    fake_ultralytics = types.ModuleType("ultralytics")
    fake_ultralytics.data = fake_data  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)
    monkeypatch.setitem(sys.modules, "ultralytics.data", fake_data)
    monkeypatch.setitem(sys.modules, "ultralytics.data.utils", fake_utils)
    monkeypatch.chdir(work_root)

    recovered = ensure_coco128_calib_dir("datasets/coco128/images/train2017")
    assert sum(1 for _ in recovered.glob("*.jpg")) == 34


def test_aggregate_batch_pixel_budget_413_before_imdecode(
    deterministic_onnx_path: Path,
    rng: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Aggregate batch pixels exceeding MAX_BATCH_IMAGE_PIXELS return 413 pre-cv2.imdecode."""
    assert MAX_BATCH_IMAGE_PIXELS == 33_554_432
    monkeypatch.setattr("src.app.MAX_IMAGE_PIXELS", 5_000)
    monkeypatch.setattr("src.app.MAX_BATCH_IMAGE_PIXELS", 2_000)

    def _forbid_imdecode(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("cv2.imdecode must NOT be called when batch pixel budget is exceeded")

    monkeypatch.setattr("src.app.cv2.imdecode", _forbid_imdecode)
    frame = rng.integers(0, 256, size=(40, 40, 3), dtype=np.uint8)  # 1,600 px (< 5,000)
    png_bytes = _encode_image(frame, ".png")

    app = create_app(model_path=deterministic_onnx_path)
    client = TestClient(app)
    resp = client.post(
        "/detect/batch",
        files=[("files", (f"img_{i}.png", png_bytes, "image/png")) for i in range(3)],
    )
    assert resp.status_code == 413
    assert "Aggregate batch pixel" in resp.json()["detail"]


def test_rate_limiter_hard_max_keys_lru_eviction() -> None:
    """InMemoryRateLimiter evicts least-recently-used IPs to enforce hard max_keys bound."""
    with pytest.raises(ValueError):
        InMemoryRateLimiter(max_requests=5, window_seconds=60.0, max_keys=0)

    limiter = InMemoryRateLimiter(max_requests=5, window_seconds=60.0, max_keys=3)
    assert limiter.allow("10.0.0.1")[0] is True
    assert limiter.allow("10.0.0.2")[0] is True
    assert limiter.allow("10.0.0.3")[0] is True
    # Touch 10.0.0.1 so 10.0.0.2 becomes least recently used
    assert limiter.allow("10.0.0.1")[0] is True
    assert limiter.allow("10.0.0.4")[0] is True

    assert len(limiter._buckets) == 3
    assert list(limiter._buckets.keys()) == ["10.0.0.3", "10.0.0.1", "10.0.0.4"]


def test_static_batch_gt_1_rejected_on_load(tmp_path: Path) -> None:
    """ONNXVisionEngine must reject models with fixed static batch > 1 on startup load."""
    static4_path = tmp_path / "static_b4.onnx"
    ident = helper.make_node("Identity", inputs=["images"], outputs=["output0"])
    graph = helper.make_graph(
        nodes=[ident],
        name="static_batch_4",
        inputs=[helper.make_tensor_value_info("images", TensorProto.FLOAT, [4, 3, 64, 64])],
        outputs=[helper.make_tensor_value_info("output0", TensorProto.FLOAT, [4, 3, 64, 64])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, str(static4_path))

    with pytest.raises(ValueError, match="Static batch dimension 4 > 1"):
        ONNXVisionEngine(static4_path)


def test_manifest_fp32_sha256_mismatch_samples_fed_and_per_channel_verify(
    tmp_path: Path,
    rng: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Manifest records actual samples_fed, verifies per-channel scales, and catches fp32 mismatch."""
    calib_dir = tmp_path / "c_partial"
    calib_dir.mkdir()
    for i in range(32):
        cv2.imwrite(
            str(calib_dir / f"v_{i:02d}.jpg"),
            rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8),
        )
    # 33rd file is unreadable so samples_fed == 32 while len(calib_images) == 33
    (calib_dir / "z_corrupt.jpg").write_bytes(b"not-valid-image-bytes")

    out_dir = tmp_path / "c_out"

    def _fake_export_fp32(
        weights: str | Path,
        fp32_output_path: Path,
        imgsz: int = 32,
        opset: int = 17,
        dynamic: bool = True,
    ) -> Path:
        return _build_quantizable_conv_onnx(fp32_output_path, imgsz=imgsz)

    monkeypatch.setattr("src.export_onnx.export_fp32_onnx", _fake_export_fp32)
    weights_file = tmp_path / "yolov8s.pt"
    weights_file.write_bytes(b"pt-weights-corrupt-skip")
    rc = export_onnx.main([
        "--weights", str(weights_file),
        "--calib-dir", str(calib_dir),
        "--output-dir", str(out_dir),
        "--imgsz", "32",
        "--num-calib", "33",
    ])
    assert rc == 0

    fp32_path = out_dir / "yolov8s_fp32.onnx"
    int8_path = out_dir / "yolov8s_int8_static.onnx"
    manifest = read_quant_manifest(int8_path)
    assert manifest is not None
    assert manifest["num_calib"] == 32
    assert len(manifest["calib_files"]) == 32
    assert "z_corrupt.jpg" not in manifest["calib_files"]

    info = verify_onnx_int8_graph(int8_path, per_channel=True)
    assert info["per_channel_conv_scales"] >= 1

    assert (
        verify_quant_manifest(
            int8_path, fp32_path=fp32_path, num_calib=32, per_channel=True, quant_format="qdq"
        )
        is not None
    )
    # Tamper FP32 model file -> fp32_sha256 check must fail
    fp32_path.write_bytes(b"tampered-fp32-bytes")
    assert (
        verify_quant_manifest(
            int8_path, fp32_path=fp32_path, num_calib=32, per_channel=True, quant_format="qdq"
        )
        is None
    )


def test_lazy_autoload_warms_engine_and_readyz_returns_200(
    tmp_path: Path,
    deterministic_onnx_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lazy _try_autoload() must warm the engine under lock so /readyz never stays 503."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(MODEL_PATH_ENV_VAR, str(deterministic_onnx_path))

    lazy_app = create_app(model_path=None)
    client = TestClient(lazy_app)
    r_ready = client.get("/readyz")
    assert r_ready.status_code == 200
    assert r_ready.json()["model_loaded"] is True
    engine = lazy_app.state.engine_state["engine"]
    assert engine is not None and engine.is_warmed is True


def test_postprocess_rejects_transposed_output_and_float32_overflow() -> None:
    """Reject transposed (1, 8400, 84) tensors and filter float32 xywh->x1y1 overflow."""
    transposed = np.zeros((1, 8400, 84), dtype=np.float32)
    with pytest.raises(ValueError, match="Expected YOLOv8 prediction rows"):
        postprocess_per_class_nms(transposed)

    overflow = np.zeros((1, 84, 2), dtype=np.float32)
    overflow[0, :4, 0] = [3e38, 3e38, 3e38, 3e38]
    overflow[0, 4, 0] = 0.9
    assert postprocess_per_class_nms(overflow, conf_thres=0.25, iou_thres=0.45) == []

    # Same single anchor having two high-scoring classes -> multi_label=False keeps top class only
    dual_cls = np.zeros((1, 84, 1), dtype=np.float32)
    dual_cls[0, :4, 0] = [100.0, 100.0, 40.0, 40.0]
    dual_cls[0, 4 + 0, 0] = 0.91
    dual_cls[0, 4 + 1, 0] = 0.85
    kept = postprocess_per_class_nms(dual_cls, multi_label=False)
    assert len(kept) == 1 and kept[0].class_id == 0


def test_demo_csp_sha256_hashes_match_actual_blocks(
    deterministic_onnx_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /demo CSP uses exact SHA-256 hashes of <style>/<script> blocks and probes /readyz."""
    monkeypatch.delenv(DISABLE_DOCS_ENV_VAR, raising=False)
    demo_html = Path("src/static/demo.html").read_text(encoding="utf-8")
    assert 'style="' not in demo_html
    assert 'fetch("/readyz")' in demo_html

    style_blocks = re.findall(r"<style>(.*?)</style>", demo_html, re.DOTALL | re.IGNORECASE)
    script_blocks = re.findall(r"<script>(.*?)</script>", demo_html, re.DOTALL | re.IGNORECASE)
    assert style_blocks and script_blocks
    expected_style_hash = base64.b64encode(hashlib.sha256(style_blocks[0].encode("utf-8")).digest()).decode("ascii")
    expected_script_hash = base64.b64encode(hashlib.sha256(script_blocks[0].encode("utf-8")).digest()).decode("ascii")

    client = TestClient(create_app(model_path=deterministic_onnx_path))
    csp = client.get("/demo").headers["content-security-policy"]
    assert f"script-src 'sha256-{expected_script_hash}'" in csp
    assert f"style-src 'sha256-{expected_style_hash}'" in csp


def test_stage1_rate_limit_msg_metrics_trailing_slash_and_response_started_reraise(
    deterministic_onnx_path: Path,
    sample_jpg_bytes: bytes,
) -> None:
    """Verify dynamic 429 detail, trailing-slash Prometheus path, label escaping, and 500 re-raise."""
    limiter = InMemoryRateLimiter(max_requests=2, window_seconds=30.0)
    app = create_app(model_path=deterministic_onnx_path, rate_limiter=limiter)
    client = TestClient(app)

    assert client.get("/health/").status_code == 200
    for _ in range(2):
        assert client.post("/detect", files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")}).status_code == 200
    r_429 = client.post("/detect", files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")})
    assert r_429.status_code == 429
    assert "2 requests per 30s" in r_429.json()["detail"]

    metrics_text = app.state.metrics.render_prometheus()
    assert 'edgevision_requests_total{path="/health",status="200"} 1' in metrics_text
    assert PrometheusMetrics._esc('bad\r\n\t\x00"\\val') == 'bad\\"\\\\val'

    # If an ASGI endpoint starts sending response headers then raises, middleware must re-raise
    async def _partial_stream_crash() -> None:
        async def _inner_app(scope: object, receive: object, send: object) -> None:
            await send({"type": "http.response.start", "status": 200, "headers": []})  # type: ignore[misc]
            raise RuntimeError("mid-stream failure")

        from src.app import _SecurityAndCorrelationMiddleware

        mw = _SecurityAndCorrelationMiddleware(_inner_app, PrometheusMetrics())
        scope = {"type": "http", "path": "/health", "headers": []}

        async def _noop_receive() -> dict[str, object]:
            return {"type": "http.request", "body": b""}

        async def _noop_send(_msg: object) -> None:
            return None

        await mw(scope, _noop_receive, _noop_send)

    with pytest.raises(RuntimeError, match="mid-stream failure"):
        asyncio.run(_partial_stream_crash())


def test_prometheus_histograms_cumulative_buckets_and_in_flight_gauge(
    deterministic_onnx_path: Path,
    sample_jpg_bytes: bytes,
) -> None:
    """Verify cumulative histogram buckets, +Inf == _count, bounded request paths, and in-flight gauge."""
    app = create_app(model_path=deterministic_onnx_path)
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.post("/detect", files={"file": ("f.jpg", sample_jpg_bytes, "image/jpeg")}).status_code == 200
    assert (
        client.post(
            "/detect/batch",
            files=[("files", (f"b_{i}.jpg", sample_jpg_bytes, "image/jpeg")) for i in range(2)],
        ).status_code
        == 200
    )
    assert client.get("/does-not-exist-random-route").status_code == 404

    metrics_text = client.get("/metrics").text
    assert "# TYPE edgevision_in_flight_requests gauge" in metrics_text
    # The /metrics scrape request itself is 1 request in flight while rendering; idle drops to 0.
    assert "edgevision_in_flight_requests 1" in metrics_text
    assert "edgevision_in_flight_requests 0" in app.state.metrics.render_prometheus()
    assert "# TYPE edgevision_inference_duration_seconds histogram" in metrics_text
    assert "# TYPE edgevision_request_duration_seconds histogram" in metrics_text

    inf_buckets = [
        int(m.group(2))
        for m in re.finditer(
            r'edgevision_inference_duration_seconds_bucket\{model="det_yolo\.onnx",le="([^"]+)"\} (\d+)',
            metrics_text,
        )
    ]
    assert len(inf_buckets) == 11
    assert inf_buckets == sorted(inf_buckets)
    assert inf_buckets[-1] == 2
    assert 'edgevision_inference_duration_seconds_count{model="det_yolo.onnx"} 2' in metrics_text

    req_match = re.search(
        r'edgevision_request_duration_seconds_count\{path="__unmatched__"\} (\d+)',
        metrics_text,
    )
    assert req_match is not None and int(req_match.group(1)) == 1
    assert 'edgevision_request_duration_seconds_bucket{path="/detect",le="+Inf"} 1' in metrics_text


def test_dynamic_batcher_microbatching_per_item_thresholds_and_queue_full_503(
    tmp_path: Path,
    sample_jpg_bytes: bytes,
    rng: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EDGEVISION_MICROBATCH=1 coalesces concurrent /detect calls, keeps per-item thresholds, and 503s when full."""
    dyn_onnx = _build_deterministic_yolo_onnx(tmp_path / "dyn_yolo.onnx", dynamic_batch=True)
    monkeypatch.setenv(MICROBATCH_ENV_VAR, "1")
    app = create_app(model_path=dyn_onnx)

    detect_route = next(r for r in app.routes if getattr(r, "path", None) == "/detect")
    assert inspect.iscoroutinefunction(detect_route.endpoint)

    engine = app.state.engine_state["engine"]
    assert engine is not None
    orig_run = engine.session.run
    observed_batches: list[int] = []

    def _spy_run(output_names: object, input_feed: dict[str, np.ndarray]) -> object:
        arr = next(iter(input_feed.values()))
        observed_batches.append(int(arr.shape[0]))
        return orig_run(output_names, input_feed)

    engine.session.run = _spy_run  # type: ignore[method-assign]

    async def _run_concurrent_detect() -> list[httpx.Response]:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
                return list(
                    await asyncio.gather(
                        ac.post(
                            "/detect?conf_thres=0.25",
                            files={"file": ("a.jpg", sample_jpg_bytes, "image/jpeg")},
                        ),
                        ac.post(
                            "/detect?conf_thres=0.90",
                            files={"file": ("b.jpg", sample_jpg_bytes, "image/jpeg")},
                        ),
                        ac.post(
                            "/detect?conf_thres=0.25",
                            files={"file": ("c.jpg", sample_jpg_bytes, "image/jpeg")},
                        ),
                        ac.post(
                            "/detect?conf_thres=0.90",
                            files={"file": ("d.jpg", sample_jpg_bytes, "image/jpeg")},
                        ),
                    )
                )

    responses = asyncio.run(_run_concurrent_detect())
    assert all(r.status_code == 200 for r in responses)
    assert responses[0].json()["count"] == 2
    assert responses[1].json()["count"] == 1
    assert responses[2].json()["count"] == 2
    assert responses[3].json()["count"] == 1
    assert any(batch_n >= 2 for batch_n in observed_batches)

    # Bounded queue capacity (maxsize=1) must fail fast with HTTP 503 and increment rejection metric
    frame = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    metrics = PrometheusMetrics()
    entered_worker = threading.Event()
    release_worker = threading.Event()

    class _BlockingEngine:
        model_name = "blocking.onnx"

        def predict_batch_bgr_per_item(
            self,
            images_bgr: list[np.ndarray],
            conf_thresholds: list[float],
            iou_thresholds: list[float],
        ) -> dict[str, object]:
            entered_worker.set()
            release_worker.wait(timeout=5.0)
            return {
                "items": [
                    {
                        "model": "blocking.onnx",
                        "image_shape": [64, 64],
                        "count": 0,
                        "detections": [],
                        "preprocess_ms": 0.1,
                        "queue_wait_ms": 0.1,
                        "inference_ms": 0.2,
                        "postprocess_ms": 0.1,
                        "total_ms": 0.5,
                    }
                    for _ in images_bgr
                ]
            }

    async def _run_queue_full() -> None:
        batcher = DynamicBatcher(
            lambda: _BlockingEngine(),  # type: ignore[arg-type,return-value]
            max_queue_size=1,
            max_batch_size=1,
            max_wait_ms=1.0,
            metrics=metrics,
        )
        batcher.start()
        t1 = asyncio.create_task(batcher.submit(frame, 0.25, 0.45))
        while not entered_worker.is_set():
            await asyncio.sleep(0.005)
        t2 = asyncio.create_task(batcher.submit(frame, 0.25, 0.45))
        await asyncio.sleep(0.005)
        with pytest.raises(HTTPException) as exc_info:
            await batcher.submit(frame, 0.25, 0.45)
        assert exc_info.value.status_code == 503
        assert 'edgevision_rejected_total{reason="queue_full"} 1' in metrics.render_prometheus()
        release_worker.set()
        await asyncio.gather(t1, t2)
        await batcher.stop()

    asyncio.run(_run_queue_full())


def test_load_test_summary_and_arg_parser() -> None:
    """Verify HTTP concurrency load tester percentile math, Markdown formatter, and CLI defaults."""
    row = summarize_latencies(
        concurrency=8,
        latencies_ms=[10.0, 20.0, 30.0, 40.0, 50.0],
        elapsed_s=0.5,
        errors=1,
        peak_rss_mb=142.5,
    )
    assert row == {
        "concurrency": 8,
        "requests": 6,
        "succeeded": 5,
        "errors": 1,
        "elapsed_s": 0.5,
        "rps": 10.0,
        "p50_ms": 30.0,
        "p95_ms": 48.0,
        "p99_ms": 49.6,
        "peak_rss_mb": 142.5,
    }
    md = render_load_test_markdown([row], model_name="yolov8n_int8_static.onnx", microbatch=True)
    assert "EDGEVISION_MICROBATCH=1" in md
    assert "| 8 | 6 | 1 | 10.00 | 30.00 | 48.00 | 49.60 | 142.50 |" in md

    parsed = load_build_arg_parser().parse_args([])
    assert parsed.concurrency == [1, 2, 4, 8, 16]
    assert parsed.microbatch is False


def test_sqnr_sensitivity_and_manifest_calib_sha256_verification(
    tmp_path: Path,
    rng: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify qdq_loss_debug SQNR analyzer plus calib_method & calib_sha256 manifest enforcement."""
    calib_dir = tmp_path / "sqnr_calib"
    calib_dir.mkdir()
    calib_imgs: list[Path] = []
    for i in range(32):
        p = calib_dir / f"s_{i:02d}.jpg"
        cv2.imwrite(str(p), rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8))
        calib_imgs.append(p)

    out_dir = tmp_path / "sqnr_out"

    def _fake_export_fp32(
        weights: str | Path,
        fp32_output_path: Path,
        imgsz: int = 32,
        opset: int = 17,
        dynamic: bool = True,
    ) -> Path:
        return _build_quantizable_conv_onnx(fp32_output_path, imgsz=imgsz)

    monkeypatch.setattr("src.export_onnx.export_fp32_onnx", _fake_export_fp32)
    weights_file = tmp_path / "yolov8s.pt"
    weights_file.write_bytes(b"pt-weights-sqnr")
    rc = export_onnx.main([
        "--weights", str(weights_file),
        "--calib-dir", str(calib_dir),
        "--output-dir", str(out_dir),
        "--imgsz", "32",
        "--num-calib", "32",
        "--calib-method", "minmax",
    ])
    assert rc == 0

    fp32_path = out_dir / "yolov8s_fp32.onnx"
    int8_path = out_dir / "yolov8s_int8_static.onnx"

    sqnr_report = analyze_layer_sqnr_sensitivity(
        fp32_path, int8_path, calib_imgs[:3], imgsz=32, max_samples=3, top_k=5
    )
    assert sqnr_report["num_samples"] == 3
    assert sqnr_report["matched_tensors"] >= 1
    assert len(sqnr_report["lowest_sqnr_layers"]) >= 1
    top_layer = sqnr_report["lowest_sqnr_layers"][0]
    assert np.isfinite(top_layer["xmodel_sqnr_db"]) and np.isfinite(top_layer["qdq_sqnr_db"])

    # Valid manifest passes with calib_method + calib_images hash check
    assert (
        verify_quant_manifest(
            int8_path,
            fp32_path=fp32_path,
            num_calib=32,
            per_channel=True,
            quant_format="qdq",
            calib_method="minmax",
            calib_images=calib_imgs,
        )
        is not None
    )
    # Wrong calib_method fails verification
    assert (
        verify_quant_manifest(
            int8_path,
            fp32_path=fp32_path,
            num_calib=32,
            per_channel=True,
            quant_format="qdq",
            calib_method="entropy",
            calib_images=calib_imgs,
        )
        is None
    )
    # Tampering a calibration image invalidates calib_sha256 check
    cv2.imwrite(str(calib_imgs[0]), np.zeros((32, 32, 3), dtype=np.uint8))
    assert (
        verify_quant_manifest(
            int8_path,
            fp32_path=fp32_path,
            num_calib=32,
            per_channel=True,
            quant_format="qdq",
            calib_method="minmax",
            calib_images=calib_imgs,
        )
        is None
    )


def test_paired_bootstrap_ci_and_val2017_stratified_loader(tmp_path: Path) -> None:
    """Verify vectorized 1000-resample paired bootstrap 95% percentile CI and stratified val2017 loader."""
    # Identical models -> zero delta, zero CI width, and no hypothesis-test p_value field
    perfect_tp = np.ones((1, 10), dtype=bool)
    missed_tp = np.zeros((1, 10), dtype=bool)
    base_matches = [
        {
            "tp": perfect_tp.copy(),
            "conf": np.array([0.9], dtype=np.float32),
            "pred_cls": np.array([0], dtype=np.int64),
            "target_cls": np.array([0], dtype=np.int64),
        }
        for _ in range(20)
    ]
    same_boot = paired_bootstrap_from_per_image_matches(base_matches, base_matches, n_resamples=200, seed=7)
    assert same_boot["map50"]["delta_pp"] == 0.0
    assert same_boot["map50"]["ci95_low_pp"] == 0.0 and same_boot["map50"]["ci95_high_pp"] == 0.0
    assert "p_value" not in same_boot["map50"]

    # Degraded candidate (misses half of images) -> strictly negative CI
    degraded_matches = [
        {
            "tp": (missed_tp if i % 2 == 0 else perfect_tp).copy(),
            "conf": np.array([0.9], dtype=np.float32),
            "pred_cls": np.array([0], dtype=np.int64),
            "target_cls": np.array([0], dtype=np.int64),
        }
        for i in range(20)
    ]
    deg_boot = paired_bootstrap_from_per_image_matches(base_matches, degraded_matches, n_resamples=200, seed=7)
    assert deg_boot["map50"]["delta_pp"] < -20.0
    assert deg_boot["map50"]["ci95_high_pp"] < 0.0
    assert "p_value" not in deg_boot["map50"]

    # Cached pycocotools COCOeval.evalImgs bootstrap path
    eval_base = [
        {"image_id": 100 + i, "gtIgnore": [False], "dtScores": [0.9], "dtMatches": np.ones((10, 1)), "dtIgnore": np.zeros((10, 1), dtype=bool)}
        for i in range(10)
    ]
    eval_cand = [
        {"image_id": 100 + i, "gtIgnore": [False], "dtScores": [0.9], "dtMatches": (np.zeros((10, 1)) if i < 6 else np.ones((10, 1))), "dtIgnore": np.zeros((10, 1), dtype=bool)}
        for i in range(10)
    ]
    coco_boot = paired_bootstrap_coco_eval_imgs(
        eval_base, eval_cand, img_ids=[100 + i for i in range(10)], cat_ids=[1], n_resamples=200, seed=11
    )
    assert coco_boot["map50"]["delta_pp"] < -40.0
    assert coco_boot["map50_95"]["ci95_high_pp"] < 0.0
    assert "p_value" not in coco_boot["map50_95"]

    # Multi-category 4-areaRng packing (official pycocotools layout) must index areaRng=0 cleanly per class
    multi_cat_base = eval_base + ([None] * 30) + eval_base + ([None] * 30)
    multi_cat_cand = eval_cand + ([None] * 30) + eval_cand + ([None] * 30)
    multi_boot = paired_bootstrap_coco_eval_imgs(
        multi_cat_base, multi_cat_cand, img_ids=[100 + i for i in range(10)], cat_ids=[1, 2], n_resamples=100, seed=11
    )
    assert abs(multi_boot["map50"]["delta_pp"] - coco_boot["map50"]["delta_pp"]) < 1e-6

    # Stratified val2017 selection + COCO91 -> COCO80 loading
    val_dir = tmp_path / "val2017"
    val_dir.mkdir()
    images_meta = []
    anns_meta = []
    for i in range(1, 7):
        fname = f"{i:012d}.jpg"
        cv2.imwrite(str(val_dir / fname), np.zeros((64, 64, 3), dtype=np.uint8))
        images_meta.append({"id": i, "file_name": fname, "width": 64, "height": 64})
        cat_id = 1 if i <= 5 else 2  # Rare class 2 ("bicycle") appears only in image 6
        anns_meta.append({"id": i, "image_id": i, "category_id": cat_id, "bbox": [4, 4, 20, 20], "iscrowd": 0})
    coco_json = {"images": images_meta, "annotations": anns_meta}
    chosen_ids = select_stratified_val2017_ids(coco_json, num_images=2, seed=42)
    assert len(chosen_ids) == 2 and 6 in chosen_ids  # Rarest category preserved!

    ann_file = tmp_path / "instances_val2017.json"
    ann_file.write_text(json.dumps(coco_json), encoding="utf-8")
    gt_imgs, info = load_coco_val2017_ground_truth(val_dir, ann_file, num_images=2, seed=42)
    assert info["source"] == "val2017"
    assert any(1 in g.classes.tolist() for g in gt_imgs)  # category_id=2 mapped cleanly to YOLO class 1


def test_ort_profiler_cold_frame_exclusion_openvino_detect_and_pareto_svg_labels() -> None:
    """Verify cold warmup exclusion in ORT profiler, OpenVINO probe safety, and non-colliding SVG labels."""
    raw_events = [
        {"cat": "Session", "name": "model_run", "ts": 100.0, "dur": 5000.0},
        {"cat": "Node", "name": "cold_conv", "ts": 120.0, "dur": 4000.0, "args": {"op_name": "ColdOp"}},
        {"cat": "Session", "name": "model_run", "ts": 6000.0, "dur": 1200.0},
        {"cat": "Node", "name": "warm_conv_1", "ts": 6100.0, "dur": 1000.0, "args": {"op_name": "Conv"}},
        {"cat": "Session", "name": "model_run", "ts": 8000.0, "dur": 1200.0},
        {"cat": "Node", "name": "warm_conv_2", "ts": 8100.0, "dur": 1000.0, "args": {"op_name": "Conv"}},
    ]
    rows = aggregate_ort_profile_events(raw_events, profiled_frames=2, top_k=5)
    assert [r["op_name"] for r in rows] == ["Conv"]
    assert rows[0]["total_ms"] == 2.0
    assert rows[0]["mean_ms_per_frame"] == 1.0  # Divided by 2 warm frames, NOT 3!

    ov_status = detect_openvino_backend()
    assert ov_status in {None, "ort_openvino", "native_openvino"}

    same_score_backend = {
        "model_size_mb": 12.24,
        "fps": 14.0,
        "map50": 0.75,
        "isolated_peak_rss_mb": 300.0,
    }
    svg = render_pareto_svg({
        "config": {"weights": "yolov8n.pt", "imgsz": 640, "per_channel": True},
        "dataset": {
            "short_label": "COCO128 [64:]",
            "calibration_slice": "[:64]",
            "calibration_images": 64,
            "evaluation_slice": "[64:]",
            "images_evaluated": 64,
        },
        "backends": {
            "PyTorch FP32": dict(same_score_backend, model_size_mb=12.04, fps=13.5),
            "ONNX FP32": dict(same_score_backend, fps=14.1),
            "ONNX Static INT8": dict(same_score_backend, model_size_mb=3.48, fps=23.0, map50=0.73),
        },
    })
    assert "Speed vs Accuracy Trade-Off" in svg
    root = ET.fromstring(svg)
    label_y: dict[str, float] = {}
    for elem in root.iter():
        if elem.tag.endswith("text") and elem.text in {"PyTorch FP32", "ONNX FP32", "ONNX Static INT8"}:
            label_y[elem.text] = float(elem.attrib["y"])
    assert len(label_y) == 3
    assert abs(label_y["PyTorch FP32"] - label_y["ONNX FP32"]) >= 28.0


def test_pre_multipart_admission_semaphore_503_before_receive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Admission semaphore bounds POST /detect and POST /detect/batch BEFORE ASGI receive() spools body."""
    from src.app import _PreBodySecurityGuardMiddleware

    monkeypatch.setenv("EDGEVISION_ALLOW_UNAUTHENTICATED", "1")
    metrics = PrometheusMetrics()

    async def _exercise() -> None:
        entered = asyncio.Event()
        release = asyncio.Event()

        async def _slow_app(scope: dict[str, object], receive: object, send: object) -> None:
            _ = receive
            entered.set()
            await release.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})  # type: ignore[operator]
            await send({"type": "http.response.body", "body": b'{"ok":true}'})  # type: ignore[operator]

        guard = _PreBodySecurityGuardMiddleware(
            _slow_app,
            metrics=metrics,
            max_in_flight=1,
            admission_timeout=0.05,
        )

        async def _call_guard(path: str) -> tuple[int, bytes, int]:
            receive_calls = 0
            status_code = 0
            body_chunks: list[bytes] = []

            async def _receive() -> dict[str, object]:
                nonlocal receive_calls
                receive_calls += 1
                return {"type": "http.request", "body": b"part", "more_body": False}

            async def _send(msg: dict[str, object]) -> None:
                nonlocal status_code
                if msg["type"] == "http.response.start":
                    status_code = int(msg["status"])  # type: ignore[call-overload]
                elif msg["type"] == "http.response.body":
                    body_chunks.append(bytes(msg.get("body", b"")))  # type: ignore[arg-type]

            scope = {
                "type": "http",
                "method": "POST",
                "path": path,
                "headers": [],
                "client": ("127.0.0.1", 12345),
            }
            await guard(scope, _receive, _send)
            return status_code, b"".join(body_chunks), receive_calls

        first_task = asyncio.create_task(_call_guard("/detect"))
        await entered.wait()

        # Both /detect and /detect/batch must return 503 BEFORE calling ASGI receive()
        code_single, body_single, rx_single = await _call_guard("/detect")
        assert code_single == 503
        assert rx_single == 0
        assert b"admission limit reached" in body_single

        code_batch, body_batch, rx_batch = await _call_guard("/detect/batch")
        assert code_batch == 503
        assert rx_batch == 0
        assert b"admission limit reached" in body_batch

        release.set()
        code_first, _, _ = await first_task
        assert code_first == 200
        assert 'reason="admission_full"' in metrics.render_prometheus()

        # After slot releases, next request succeeds cleanly
        entered.clear()
        code_next, _, _ = await _call_guard("/detect")
        assert code_next == 200

    asyncio.run(_exercise())


def test_manifest_weights_sha256_verification(tmp_path: Path) -> None:
    """write_quant_manifest records weights_sha256 and verify_quant_manifest checks .pt integrity."""
    from src.export_onnx import QuantFormat, compute_file_sha256, write_quant_manifest

    weights_file = tmp_path / "yolov8n.pt"
    weights_file.write_bytes(b"pt-weights-v1")
    fp32_file = tmp_path / "yolov8n_fp32.onnx"
    fp32_file.write_bytes(b"onnx-fp32-bytes")
    int8_file = tmp_path / "yolov8n_int8.onnx"
    int8_file.write_bytes(b"onnx-int8-bytes")
    calib_img = tmp_path / "0001.jpg"
    calib_img.write_bytes(b"jpg-bytes")

    manifest_path = write_quant_manifest(
        int8_file,
        fp32_model_path=fp32_file,
        weights=weights_file,
        calib_images=[calib_img],
        per_channel=True,
        quant_format=QuantFormat.QDQ,
        calib_method="minmax",
    )
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved["weights_sha256"] == compute_file_sha256(weights_file)

    assert (
        verify_quant_manifest(
            int8_file,
            fp32_path=fp32_file,
            weights_path=weights_file,
            num_calib=1,
            per_channel=True,
            quant_format="qdq",
            calib_method="minmax",
            calib_images=[calib_img],
        )
        is not None
    )

    weights_file.write_bytes(b"pt-weights-v2-tampered")
    assert (
        verify_quant_manifest(
            int8_file,
            fp32_path=fp32_file,
            weights_path=weights_file,
            num_calib=1,
            per_channel=True,
            quant_format="qdq",
            calib_method="minmax",
            calib_images=[calib_img],
        )
        is None
    )
    assert (
        verify_quant_manifest(
            int8_file,
            fp32_path=fp32_file,
            weights_path=tmp_path / "missing.pt",
            num_calib=1,
            per_channel=True,
            quant_format="qdq",
        )
        is None
    )


def test_demo_preview_gen_guard_and_no_bootstrap_pvalue_claims() -> None:
    """Verify demo.html previewGen race guard and removal of null-hypothesis bootstrap p-value claims."""
    repo_root = Path(__file__).resolve().parent.parent
    demo_html = (repo_root / "src/static/demo.html").read_text(encoding="utf-8")
    assert "let previewGen = 0;" in demo_html
    assert "const myPreviewGen = ++previewGen;" in demo_html
    assert "if (myPreviewGen !== previewGen) return;" in demo_html

    for doc_name in ("README.md", "benchmarks/results.md"):
        doc_text = (repo_root / doc_name).read_text(encoding="utf-8")
        assert "stratified `val2017` subset" in doc_text
        assert "two-sided `p =" not in doc_text
        assert "Bootstrap Percentile CI" in doc_text

    res_json = json.loads((repo_root / "benchmarks/results.json").read_text(encoding="utf-8"))
    assert "p_value" not in res_json["paired_bootstrap"]["map50"]
    assert "p_value" not in res_json["paired_bootstrap"]["map50_95"]


def test_slow_body_read_timeout_408_and_slot_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mid-stream upload stall past body_read_timeout aborts with HTTP 408 and frees admission slot."""
    from src.app import _PreBodySecurityGuardMiddleware

    monkeypatch.setenv("EDGEVISION_ALLOW_UNAUTHENTICATED", "1")
    metrics = PrometheusMetrics()

    async def _exercise() -> None:
        async def _echo_app(scope: dict[str, object], receive: object, send: object) -> None:
            _ = scope
            while True:
                msg = await receive()  # type: ignore[operator]
                if msg["type"] == "http.request" and not msg.get("more_body", False):
                    break
            await send({"type": "http.response.start", "status": 200, "headers": []})  # type: ignore[operator]
            await send({"type": "http.response.body", "body": b'{"ok":true}'})  # type: ignore[operator]

        guard = _PreBodySecurityGuardMiddleware(
            _echo_app,
            metrics=metrics,
            max_in_flight=1,
            admission_timeout=0.5,
            body_read_timeout=0.05,
        )

        # First request sends chunk 1 and stalls before final chunk -> HTTP 408
        chunk_idx = 0
        status_code = 0
        body_chunks: list[bytes] = []

        async def _slow_receive() -> dict[str, object]:
            nonlocal chunk_idx
            chunk_idx += 1
            if chunk_idx == 1:
                return {"type": "http.request", "body": b"partial", "more_body": True}
            await asyncio.sleep(0.25)
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _capture_send(msg: dict[str, object]) -> None:
            nonlocal status_code
            if msg["type"] == "http.response.start":
                status_code = int(msg["status"])  # type: ignore[call-overload]
            elif msg["type"] == "http.response.body":
                body_chunks.append(bytes(msg.get("body", b"")))  # type: ignore[arg-type]

        await guard(
            {
                "type": "http",
                "method": "POST",
                "path": "/detect",
                "headers": [(b"content-type", b"image/jpeg")],
                "client": ("127.0.0.1", 10001),
            },
            _slow_receive,
            _capture_send,
        )
        assert status_code == 408
        assert b"timed out" in b"".join(body_chunks)
        assert 'reason="request_timeout"' in metrics.render_prometheus()

        # Admission slot (max_in_flight=1) must be free immediately for next request
        status_ok = 0

        async def _fast_receive() -> dict[str, object]:
            return {"type": "http.request", "body": b"done", "more_body": False}

        async def _ok_send(msg: dict[str, object]) -> None:
            nonlocal status_ok
            if msg["type"] == "http.response.start":
                status_ok = int(msg["status"])  # type: ignore[call-overload]

        await guard(
            {
                "type": "http",
                "method": "POST",
                "path": "/detect",
                "headers": [],
                "client": ("127.0.0.1", 10002),
            },
            _fast_receive,
            _ok_send,
        )
        assert status_ok == 200

    asyncio.run(_exercise())


def test_pre_spool_multipart_part_count_guard_and_admission_cap(
    deterministic_onnx_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multipart uploads exceeding >8 batch parts or >1 /detect part abort 400 before reading trailing chunks."""
    from src.app import DEFAULT_MAX_IN_FLIGHT_REQUESTS, _PreBodySecurityGuardMiddleware

    assert DEFAULT_MAX_IN_FLIGHT_REQUESTS == MAX_BATCH_SIZE == 8
    monkeypatch.setenv("EDGEVISION_ALLOW_UNAUTHENTICATED", "1")

    # 1. Verify pre-spool streaming abort reads at most up to the 9th part and skips trailing chunks
    async def _exercise_streaming_guard() -> None:
        inner_called = False

        async def _never_complete_app(scope: dict[str, object], receive: object, send: object) -> None:
            nonlocal inner_called
            _ = scope
            inner_called = True
            while True:
                msg = await receive()  # type: ignore[operator]
                if msg["type"] == "http.request" and not msg.get("more_body", False):
                    break
            await send({"type": "http.response.start", "status": 200, "headers": []})  # type: ignore[operator]
            await send({"type": "http.response.body", "body": b"{}"})  # type: ignore[operator]

        guard = _PreBodySecurityGuardMiddleware(_never_complete_app)
        boundary = "----testbound"

        def _make_part(idx: int) -> bytes:
            return (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="files"; filename="img{idx}.jpg"\r\n'
                f"Content-Type: image/jpeg\r\n\r\npayload{idx}\r\n"
            ).encode()

        chunks = [_make_part(i) for i in range(9)] + [
            _make_part(99),
            f"--{boundary}--\r\n".encode(),
        ]
        rx_count = 0
        status_code = 0
        resp_body: list[bytes] = []

        async def _receive() -> dict[str, object]:
            nonlocal rx_count
            chunk = chunks[rx_count]
            rx_count += 1
            return {
                "type": "http.request",
                "body": chunk,
                "more_body": rx_count < len(chunks),
            }

        async def _send(msg: dict[str, object]) -> None:
            nonlocal status_code
            if msg["type"] == "http.response.start":
                status_code = int(msg["status"])  # type: ignore[call-overload]
            elif msg["type"] == "http.response.body":
                resp_body.append(bytes(msg.get("body", b"")))  # type: ignore[arg-type]

        await guard(
            {
                "type": "http",
                "method": "POST",
                "path": "/detect/batch",
                "headers": [
                    (b"content-type", f'multipart/form-data; boundary="{boundary}"'.encode("ascii"))
                ],
                "client": ("127.0.0.1", 10003),
            },
            _receive,
            _send,
        )
        assert inner_called is True
        assert status_code == 400
        assert rx_count == 9  # Trailing chunk 99 and closing boundary never read!
        assert b"exceeds maximum allowed 8 part(s)" in b"".join(resp_body)

    asyncio.run(_exercise_streaming_guard())

    # 2. End-to-end FastAPI TestClient verification on both /detect/batch (>8 parts) and /detect (>1 part)
    app = create_app(model_path=deterministic_onnx_path)
    assert app.state.max_in_flight_requests == 8
    client = TestClient(app)

    r_batch_9 = client.post(
        "/detect/batch",
        files=[("files", (f"f{i}.jpg", b"x", "image/jpeg")) for i in range(9)],
    )
    assert r_batch_9.status_code == 400
    assert "maximum allowed 8 part(s)" in r_batch_9.json()["detail"]

    r_single_2 = client.post(
        "/detect",
        files=[("file", ("a.jpg", b"x", "image/jpeg")), ("file", ("b.jpg", b"y", "image/jpeg"))],
    )
    assert r_single_2.status_code == 400
    assert "maximum allowed 1 part(s)" in r_single_2.json()["detail"]


def test_vision_core_contract_nan_single_label_max_det_and_letterbox_meta() -> None:
    """Enforce single-label NaN score immunity, strict max_det int, LetterboxMeta invariants, and preprocess_batch type."""
    from src.vision_core import LetterboxMeta, postprocess_per_class_nms, preprocess_batch

    # 1. LetterboxMeta rejects scale <= 0, non-finite scale, bool/non-positive dims
    with pytest.raises(ValueError, match="scale must be finite and > 0"):
        LetterboxMeta(orig_shape=(64, 64), input_shape=(64, 64), scale=0.0, pad=(0, 0))
    with pytest.raises(ValueError, match="scale must be finite and > 0"):
        LetterboxMeta(orig_shape=(64, 64), input_shape=(64, 64), scale=-0.5, pad=(0, 0))
    with pytest.raises(ValueError, match="scale must be finite and > 0"):
        LetterboxMeta(orig_shape=(64, 64), input_shape=(64, 64), scale=float("nan"), pad=(0, 0))
    with pytest.raises(ValueError, match="orig_shape must be a 2-tuple of positive ints"):
        LetterboxMeta(orig_shape=(True, 64), input_shape=(64, 64), scale=1.0, pad=(0, 0))  # type: ignore[arg-type]

    # 2. preprocess_batch rejects raw 4D numpy arrays cleanly
    with pytest.raises(ValueError, match=r"not a numpy\.ndarray"):
        preprocess_batch(np.zeros((2, 64, 64, 3), dtype=np.uint8), imgsz=64)  # type: ignore[arg-type]

    # 3. max_det rejects float and bool
    pred = np.zeros((1, 84, 2), dtype=np.float32)
    pred[0, :4, 0] = [32.0, 32.0, 20.0, 20.0]
    pred[0, 4 + 0, 0] = 0.92
    pred[0, 4 + 1, 0] = np.nan  # NaN in another class must NOT win argmax!
    pred[0, :4, 1] = [16.0, 16.0, 12.0, 12.0]
    pred[0, 4:, 1] = np.nan  # All-NaN anchor must yield 0 detections

    with pytest.raises(ValueError, match="max_det must be a positive integer"):
        postprocess_per_class_nms(pred, max_det=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_det must be a positive integer"):
        postprocess_per_class_nms(pred, max_det=True)

    dets = postprocess_per_class_nms(pred, conf_thres=0.25, multi_label=False)
    assert len(dets) == 1
    assert dets[0].class_id == 0
    assert abs(dets[0].confidence - 0.92) < 1e-5


def test_git_worktree_commit_resolution_and_fail_closed_manifest_imgsz(tmp_path: Path) -> None:
    """Resolve commit SHA via .git worktree gitdir/commondir and fail closed on missing .pt or imgsz mismatch."""
    from src.export_onnx import QuantFormat, get_git_commit, write_quant_manifest

    # 1. Synthetic linked worktree: <worktree>/.git is a file pointing to gitdir + commondir
    main_git = tmp_path / "main_repo" / ".git"
    (main_git / "refs" / "heads").mkdir(parents=True)
    expected_sha = "a" * 40
    (main_git / "refs" / "heads" / "feature").write_text(f"{expected_sha}\n", encoding="utf-8")

    wt_gitdir = main_git / "worktrees" / "wt1"
    wt_gitdir.mkdir(parents=True)
    (wt_gitdir / "HEAD").write_text("ref: refs/heads/feature\n", encoding="utf-8")
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")

    wt_root = tmp_path / "wt1_checkout"
    wt_root.mkdir()
    (wt_root / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    assert get_git_commit(repo_root=wt_root) == expected_sha

    # 2. write_quant_manifest fails closed when .pt weights file does not exist
    fp32_file = tmp_path / "m_fp32.onnx"
    fp32_file.write_bytes(b"fp32")
    int8_file = tmp_path / "m_int8.onnx"
    int8_file.write_bytes(b"int8")
    calib_img = tmp_path / "0001.jpg"
    calib_img.write_bytes(b"jpg")

    with pytest.raises(FileNotFoundError, match="source weights file not found"):
        write_quant_manifest(
            int8_file,
            fp32_model_path=fp32_file,
            weights=tmp_path / "missing.pt",
            calib_images=[calib_img],
            per_channel=True,
            quant_format=QuantFormat.QDQ,
            imgsz=320,
        )

    weights_file = tmp_path / "valid.pt"
    weights_file.write_bytes(b"pt-bytes")
    manifest_path = write_quant_manifest(
        int8_file,
        fp32_model_path=fp32_file,
        weights=weights_file,
        calib_images=[calib_img],
        per_channel=True,
        quant_format=QuantFormat.QDQ,
        imgsz=320,
    )
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved["imgsz"] == 320
    assert (
        verify_quant_manifest(
            int8_file,
            fp32_path=fp32_file,
            weights_path=weights_file,
            imgsz=320,
            num_calib=1,
            per_channel=True,
            quant_format="qdq",
        )
        is not None
    )
    assert (
        verify_quant_manifest(
            int8_file,
            fp32_path=fp32_file,
            weights_path=weights_file,
            imgsz=640,
            num_calib=1,
            per_channel=True,
            quant_format="qdq",
        )
        is None
    )




"""Deterministic unit, security, regression, and ONNX Runtime tests for EdgeVision-Bench."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper

from benchmarks.run_edge_bench import (
    get_process_rss_mb,
    run_benchmark,
    verify_onnx_fp32_graph,
    verify_onnx_int8_graph,
)
from src import export_onnx
from src.app import (
    API_KEY_ENV_VAR,
    MAX_BATCH_SIZE,
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_BYTES,
    MODEL_PATH_ENV_VAR,
    InMemoryRateLimiter,
    ONNXVisionEngine,
    create_app,
)
from src.export_onnx import (
    LetterboxCalibrationDataReader,
    build_arg_parser,
    collect_calibration_images,
    derive_export_paths,
    ensure_coco128_calib_dir,
    quantize_fp32_to_int8_static,
)
from src.vision_core import (
    COCO80_TO_COCO91,
    COCO_CLASSES,
    postprocess_per_class_nms,
    preprocess,
)


def _encode_image(image_bgr: np.ndarray, ext: str = ".jpg") -> bytes:
    ok, buf = cv2.imencode(ext, image_bgr)
    assert ok, "Failed to encode synthetic image"
    return buf.tobytes()


def _build_deterministic_yolo_onnx(model_path: Path, imgsz: int = 64) -> Path:
    """Build a valid Opset-17 ONNX model emitting deterministic YOLOv8 (1, 84, 6) predictions."""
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

    # Consume input tensor via ReduceMean * 0.0 + base_pred so ONNX Runtime executes a real graph
    reduce_node = helper.make_node(
        "ReduceMean",
        inputs=["images"],
        outputs=["input_mean"],
        keepdims=1,
    )
    mul_node = helper.make_node(
        "Mul",
        inputs=["input_mean", "zero_scale"],
        outputs=["zeroed"],
    )
    reshape_shape = helper.make_tensor("reshape_shape", TensorProto.INT64, [3], [1, 1, 1])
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

    graph = helper.make_graph(
        nodes=[reduce_node, mul_node, reshape_node, add_node],
        name="deterministic_yolov8_test",
        inputs=[helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, imgsz, imgsz])],
        outputs=[helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 84, 6])],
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


@pytest.mark.parametrize("bad_imgsz", [0, -64, True, False, (True, 640), (640,), "640"])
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
    dets_single = postprocess_per_class_nms(single_cls, multi_label=False)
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

    def _fake_export_fp32(weights: str | Path, fp32_output_path: Path, imgsz: int = 32, opset: int = 17) -> Path:
        return _build_quantizable_conv_onnx(fp32_output_path, imgsz=imgsz)

    monkeypatch.setattr("src.export_onnx.export_fp32_onnx", _fake_export_fp32)
    rc = export_onnx.main([
        "--weights", "yolov8s.pt",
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
        if getattr(route, "path", None) in {"/health", "/detect", "/detect/batch"}:
            assert not inspect.iscoroutinefunction(route.endpoint)
            checked += 1
    assert checked == 3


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

    resp_corrupt = client.post("/detect", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")})
    assert resp_corrupt.status_code == 400

    # Bug #5 regression: oversized pixel count rejected with HTTP 413
    monkeypatch.setattr("src.app.MAX_IMAGE_PIXELS", 1000)
    big_dim_png = _encode_image(np.zeros((64, 64, 3), dtype=np.uint8), ".png")
    assert len(big_dim_png) < MAX_UPLOAD_BYTES
    resp_dim = client.post("/detect", files={"file": ("bomb.png", big_dim_png, "image/png")})
    assert resp_dim.status_code == 413
    assert MAX_IMAGE_PIXELS == 33_554_432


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
    data = run_benchmark(
        weights="yolov8n.pt",
        imgsz=640,
        warmup=1,
        trials=2,
        seed=42,
        max_images=4,
        results_md_path=md_out,
        results_json_path=json_out,
    )
    assert md_out.is_file() and json_out.is_file()
    assert data["environment"]["peak_rss_mb"] > 0.0
    assert data["backends"]["ONNX FP32"]["map50"] >= 0.0
    assert data["backends"]["ONNX Static INT8"]["map50"] >= 0.0

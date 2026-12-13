import json
from hashlib import sha256

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from per_class_sensitivity.router import ANALYZE, COMPARE, SUMMARY
from src import app as serving

AUTH = {"X-API-Key": "test-only"}
PNG = cv2.imencode(".png", np.zeros((32, 64, 3), dtype=np.uint8))[1].tobytes()


@pytest.fixture(autouse=True)
def auth(monkeypatch):
    monkeypatch.setenv("EDGEVISION_API_KEY", AUTH["X-API-Key"])


@pytest.mark.parametrize("path", [ANALYZE, COMPARE, SUMMARY])
def test_protected_before_body(path):
    with TestClient(serving.create_app()) as client:
        response = client.request("GET" if path == SUMMARY else "POST", path)
        assert response.status_code == 401
        assert "x-request-id" in response.headers


def test_analysis_and_limits():
    with TestClient(serving.create_app(), headers=AUTH) as client:
        gt = {"images": [{"id": 1}], "categories": [{"id": 2, "name": "car"}], "annotations": []}
        data = {"ground_truth": gt, "fp32": [], "int8": []}
        response = client.post(ANALYZE, json=data)
        assert response.status_code == 200
        assert response.json()["classes"][0]["fp32"]["ece"] is None
        assert client.post(ANALYZE, json={**data, "confidence": "1"}).status_code == 422
        assert client.post(ANALYZE, headers={"content-length": str(2**26)}).status_code == 413
        assert client.post(COMPARE, files={"file": ("bad.jpg", b"bad")}).status_code >= 400


def test_summary():
    with TestClient(serving.create_app(), headers=AUTH) as client:
        result = client.get(SUMMARY).json()
        assert len(result["classes"]) == 80
        assert result["ci95_pp"] == [-1.91, -0.72]
        assert result["delta_map_pp"] == -1.3
        assert result["compression"] == 3.52
        assert result["images"] == 500
        models = {m["name"]: m for m in result["models"]}
        assert models["ONNX Static INT8"]["mean_ms"] == 28.46
        assert sum(m["map50_95"] == 0.389 for m in models.values()) == 3


def test_compare_manifest_and_session_reuse(tmp_path, monkeypatch):
    created = []

    class Engine:
        def __init__(self, path):
            self.model_path = path
            self.is_warmed = False
            created.append(path)

        def warmup(self, runs=3):
            self.is_warmed = True

        def predict_bgr(self, frame, conf, iou):
            assert self.is_warmed and frame.shape == (32, 64, 3)
            assert conf == 0.4 and iou == 0.45
            return dict(
                model=self.model_path.name,
                image_shape=[32, 64],
                count=0,
                detections=[],
                preprocess_ms=1,
                inference_ms=2,
                postprocess_ms=3,
                queue_wait_ms=0,
                total_ms=6,
            )

    monkeypatch.setattr(serving, "ONNXVisionEngine", Engine)
    monkeypatch.delenv("EDGEVISION_FP32_MODEL_PATH", raising=False)
    quant = tmp_path / "quant.onnx"
    fp = tmp_path / "yolov8n_fp32.onnx"
    quant.write_bytes(b"quant")
    fp.write_bytes(b"fp")
    manifest = quant.with_suffix(".manifest.json")
    info = dict(
        model_sha256=sha256(b"quant").hexdigest(),
        fp32_sha256=sha256(b"fp").hexdigest(),
        per_channel=True,
        quant_format="qdq",
    )
    with TestClient(serving.create_app(quant), headers=AUTH) as client:

        def send():
            return client.post(COMPARE + "?conf_thres=0.4", files={"file": ("input.png", PNG)})

        assert send().status_code == 503
        for bad in (
            {"quant_format": "qoperator"},
            {"per_channel": False},
            {"model_sha256": ""},
            {"fp32_sha256": ""},
        ):
            manifest.write_text(json.dumps({**info, **bad}))
            assert send().status_code == 503
        manifest.write_text(json.dumps(info))
        for _ in range(2):
            result = send().json()
            assert result["fp32"]["model"] == fp.name and result["int8"]["model"] == quant.name
        assert created == [quant, fp]

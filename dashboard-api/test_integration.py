"""
dashboard-api/test_integration.py
---------------------------------
End-to-end API tests against the real models (no mocks).

    cd dashboard-api
    pytest -q test_integration.py
"""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from main import app

SAMPLES = Path(__file__).parent / "samples"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:          # runs the lifespan -> loads models once
        yield c


def _samples(label):
    meta = json.loads((SAMPLES / "samples.json").read_text())["samples"]
    return [s for s in meta if s["label"] == label]


def _post(client, file, **form):
    with open(SAMPLES / file, "rb") as fh:
        return client.post("/predict", files={"file": (file, fh, "image/jpeg")}, data={k: str(v) for k, v in form.items()})


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok"
    assert {"resnet50", "vgg16", "efficientnetv2b2"} <= set(r["models_loaded"])
    assert r["ood_gate"] is True


def test_model_info_and_metrics(client):
    info = client.get("/model-info").json()
    assert info["default_strategy"] == "triple"
    assert any(s["id"] == "triple" for s in info["strategies"])
    m = client.get("/metrics").json()
    assert m["positive_class"] == "abnormal"
    assert 0.5 < m["test"]["triple"]["accuracy"] <= 1.0
    assert m["dataset"]["integrity"]["train_test_overlap"] == 0


@pytest.mark.parametrize("label", ["abnormal", "normal"])
def test_endoscopic_samples_are_classified(client, label):
    """Most bundled test-split frames of each class must get the right label."""
    samples = _samples(label)
    correct = 0
    for s in samples:
        r = _post(client, s["file"]).json()
        assert r["verdict"] in {"abnormal", "normal", "rejected"}
        assert 0.0 <= r["p_abnormal"] <= 1.0
        correct += r["verdict"] == label
    assert correct >= len(samples) - 1, f"{label}: only {correct}/{len(samples)} correct"


def test_non_endoscopic_images_are_rejected(client):
    for s in _samples("non-endoscopic"):
        r = _post(client, s["file"]).json()
        assert r["rejected"] is True, s["file"]
        assert r["explanation"] is None


def test_gate_can_be_disabled(client):
    s = _samples("non-endoscopic")[0]
    r = _post(client, s["file"], enforce_ood="false").json()
    assert r["rejected"] is False and r["verdict"] in {"abnormal", "normal"}


def test_response_is_deterministic_and_consistent(client):
    s = _samples("abnormal")[0]["file"]
    a, b = _post(client, s).json(), _post(client, s).json()
    assert a["p_abnormal"] == b["p_abnormal"]
    # fused probability = mean of the three members for the triple ensemble
    members = [a["models"][k]["p_abnormal"] for k in ("resnet50", "vgg16", "efficientnetv2b2")]
    assert abs(sum(members) / 3 - a["p_abnormal"]) < 1e-3
    assert a["explanation"]["ensemble_overlay"]


def test_threshold_moves_the_decision(client):
    s = _samples("abnormal")[0]["file"]
    p = _post(client, s).json()["p_abnormal"]
    low = _post(client, s, threshold=0.05 if p > 0.05 else 0.06).json()
    high = _post(client, s, threshold=0.95).json()
    assert low["label"] == "abnormal"
    assert high["label"] == ("abnormal" if p >= 0.95 else "normal")


@pytest.mark.parametrize("strategy", ["weighted", "simple", "resnet50", "densenet121"])
def test_other_strategies(client, strategy):
    r = _post(client, _samples("normal")[0]["file"], strategy=strategy).json()
    assert r["strategy"] == strategy


def test_bad_inputs(client):
    r = client.post("/predict", files={"file": ("notes.txt", b"hello world", "text/plain")})
    assert r.status_code in (400, 415)
    r = client.post("/predict", files={"file": ("broken.jpg", b"\xff\xd8garbage", "image/jpeg")})
    assert r.status_code == 400
    r = _post(client, _samples("normal")[0]["file"], strategy="does-not-exist")
    assert r.status_code == 422
    r = _post(client, _samples("normal")[0]["file"], threshold=1.5)
    assert r.status_code == 422

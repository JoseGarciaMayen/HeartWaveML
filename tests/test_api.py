import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

import src.api as api

client = TestClient(api.app)


def _recording_payload(n=50):
    return {"beats": [{"signal": [0.0] * 187, "r_peak_sample": i * 300} for i in range(n)]}


@pytest.fixture
def mock_predict(monkeypatch):
    monkeypatch.setattr(api, "PREDICT_AVAILABLE", True)
    monkeypatch.setattr(api, "predict_record", lambda beats: [2] * len(beats), raising=False)


def test_health_ok():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


def test_info_endpoint():
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["api_name"] == "HeartWaveML API"
    assert "WaveSeq-Transformer" in body["model_info"]["model_type"]


def test_predict_valid_recording(mock_predict):
    resp = client.post("/predict", json=_recording_payload(n=50))
    assert resp.status_code == 200
    body = resp.json()
    assert body["n_beats"] == 50
    assert len(body["predictions"]) == 50
    assert body["predictions"][0]["prediction"] == 2


def test_predict_empty_beats_is_rejected(mock_predict):
    resp = client.post("/predict", json={"beats": []})
    assert resp.status_code == 422


def test_predict_wrong_signal_length_is_rejected(mock_predict):
    payload = _recording_payload()
    payload["beats"][0]["signal"] = [0.0] * 100
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_too_many_beats_is_rejected(mock_predict, monkeypatch):
    monkeypatch.setattr(api, "MAX_BEATS", 10)
    resp = client.post("/predict", json=_recording_payload(n=11))
    assert resp.status_code == 422


def test_health_reflects_model_artifacts(monkeypatch):
    monkeypatch.setattr(api, "PREDICT_AVAILABLE", True)
    monkeypatch.setattr(api, "model_artifacts_available", lambda: False)
    assert client.get("/health").json()["predict_available"] is False

    monkeypatch.setattr(api, "model_artifacts_available", lambda: True)
    assert client.get("/health").json()["predict_available"] is True


def test_predict_missing_artifacts_returns_503(monkeypatch):
    def _raise_missing(beats):
        raise FileNotFoundError("missing folds")

    monkeypatch.setattr(api, "PREDICT_AVAILABLE", True)
    monkeypatch.setattr(api, "predict_record", _raise_missing, raising=False)
    resp = client.post("/predict", json=_recording_payload(n=10))
    assert resp.status_code == 503


def test_lifespan_triggers_warmup_once(monkeypatch):
    calls = []
    monkeypatch.setattr(api, "PREDICT_AVAILABLE", True)
    monkeypatch.setattr(api, "warmup_model", lambda: calls.append(True))
    with TestClient(api.app):
        pass
    assert calls == [True]

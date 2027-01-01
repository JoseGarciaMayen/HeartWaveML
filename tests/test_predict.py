import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import src.predict as predict_module
from src.models.engine import save_checkpoint
from src.models.factory import build_model
from src.predict import CENTER_IDX, predict_record
from src.preprocessing import preprocess_wave_record

MODEL = "src/saved_models/modelTransformer.pt"


@pytest.fixture(autouse=True)
def _clear_model_cache():
    yield
    predict_module._cached_model.cache_clear()


def _dummy_beats(n=50):
    return [{"signal": [0.0] * 187, "r_peak_sample": i * 300} for i in range(n)]


def _synthetic_beats(n=20, seed=0):
    rng = np.random.default_rng(seed)
    return [
        {"signal": rng.normal(0.0, 0.3, 187).tolist(), "r_peak_sample": i * 300} for i in range(n)
    ]


def _save_tiny_wave_seq(path, feat_cols, *, window=15, fold=0):
    cfg = {
        "n_tab": len(feat_cols),
        "in_channels": 2,
        "wave_dim": 16,
        "tab_dim": 16,
        "temporal_type": "transformer",
        "temporal_blocks": 1,
        "kernel_size": 3,
        "num_heads": 4,
        "ff_dim": 32,
        "dropout": 0.1,
        "num_classes": 3,
        "head_units": 16,
        "max_len": 128,
    }
    model = build_model("wave_seq", cfg)
    extra = {
        "fold": fold,
        "feature_mode": "patient_rel_q80_clean",
        "wave_mode": "raw",
        "window": window,
        "feature_cols": list(feat_cols),
        "scaler_mean": [0.0] * len(feat_cols),
        "scaler_scale": [1.0] * len(feat_cols),
    }
    save_checkpoint(
        path,
        model,
        model_type="wave_seq",
        config=cfg,
        best_f1_macro=0.5,
        epoch=1,
        extra=extra,
    )


def test_predict_record_returns_one_label_per_beat(monkeypatch):
    n_beats = 50

    def _stub_predict_array(model, X, *, model_type, batch_size=512, device=None):
        n_classes = 3
        logits = np.zeros((X.shape[0], X.shape[1], n_classes))
        logits[:, CENTER_IDX, 1] = 10.0  # every window's center beat -> class S
        return logits

    monkeypatch.setattr(
        predict_module,
        "preprocess_record",
        lambda beats: np.zeros((len(beats), 45, 46)),
    )
    monkeypatch.setattr(
        predict_module, "_load_model", lambda path: (object(), {"model_type": "transformer"})
    )
    monkeypatch.setattr(predict_module, "predict_array", _stub_predict_array)

    labels = predict_record(_dummy_beats(n_beats), model=MODEL)

    assert len(labels) == n_beats
    assert all(label == 1 for label in labels)
    assert all(isinstance(label, int) for label in labels)


def test_predict_record_rejects_empty_beats():
    with pytest.raises(ValueError):
        predict_record([], model=MODEL)


def test_preprocess_wave_record_normal_single_and_zero():
    beats = _synthetic_beats(n=20)
    x_wave, x_tab, cols = preprocess_wave_record(beats)
    assert x_wave.shape == (20, 2, 187)
    assert x_tab.shape == (20, 61)
    assert len(cols) == 61
    assert np.isfinite(x_wave).all()
    assert np.isfinite(x_tab).all()

    w_one, t_one, cols_one = preprocess_wave_record(_synthetic_beats(n=1))
    assert w_one.shape == (1, 2, 187)
    assert t_one.shape == (1, 61)
    assert cols_one == cols
    assert np.isfinite(w_one).all()
    assert np.isfinite(t_one).all()

    w_zero, t_zero, cols_zero = preprocess_wave_record(_dummy_beats(n=10))
    assert w_zero.shape == (10, 2, 187)
    assert t_zero.shape == (10, 61)
    assert cols_zero == cols
    assert np.isfinite(w_zero).all()
    assert np.isfinite(t_zero).all()


def test_predict_record_wave_seq_ensemble_and_single(tmp_path):
    beats = _synthetic_beats(n=20)
    _, _, feat_cols = preprocess_wave_record(beats)

    ens_dir = tmp_path / "wave_seq_transformer"
    folds_dir = ens_dir / "folds"
    _save_tiny_wave_seq(folds_dir / "fold_0.pt", feat_cols, window=15, fold=0)
    _save_tiny_wave_seq(folds_dir / "fold_1.pt", feat_cols, window=15, fold=1)

    ens_labels = predict_record(beats, model=str(ens_dir))
    assert len(ens_labels) == 20
    assert all(isinstance(label, int) for label in ens_labels)
    assert all(label in {0, 1, 2} for label in ens_labels)

    single_labels = predict_record(beats, model=str(folds_dir / "fold_0.pt"))
    assert len(single_labels) == 20
    assert all(isinstance(label, int) for label in single_labels)
    assert all(label in {0, 1, 2} for label in single_labels)


def test_predict_record_missing_folds_raises(tmp_path):
    empty_dir = tmp_path / "missing_bundle"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        predict_record(_synthetic_beats(n=5), model=str(empty_dir))


def test_model_artifacts_available(tmp_path):
    missing = tmp_path / "missing"
    assert predict_module.model_artifacts_available(str(missing)) is False

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert predict_module.model_artifacts_available(str(empty_dir)) is False

    bundle_dir = tmp_path / "bundle"
    folds_dir = bundle_dir / "folds"
    folds_dir.mkdir(parents=True)
    (folds_dir / "fold_0.pt").write_bytes(b"pt")
    assert predict_module.model_artifacts_available(str(bundle_dir)) is True

    single_file = tmp_path / "model.pt"
    single_file.write_bytes(b"pt")
    assert predict_module.model_artifacts_available(str(single_file)) is True

    incomplete_onnx = tmp_path / "incomplete_onnx"
    incomplete_onnx.mkdir()
    (incomplete_onnx / "metadata.json").write_text("{}")
    assert predict_module.model_artifacts_available(str(incomplete_onnx)) is False

    valid_onnx = tmp_path / "valid_onnx"
    valid_onnx.mkdir()
    (valid_onnx / "metadata.json").write_text("{}")
    (valid_onnx / "encoder.onnx").write_bytes(b"onnx")
    (valid_onnx / "temporal.onnx").write_bytes(b"onnx")
    assert predict_module.model_artifacts_available(str(valid_onnx)) is True


def test_predict_record_onnx_transformer_parity(tmp_path):
    pytest.importorskip("onnxruntime")
    from src.training.export_onnx import export_wave_seq_to_onnx

    beats = _synthetic_beats(n=20)
    _, _, feat_cols = preprocess_wave_record(beats)
    ckpt = tmp_path / "student.pt"
    _save_tiny_wave_seq(ckpt, feat_cols, window=15, fold=0)

    onnx_dir = tmp_path / "student_onnx"
    export_wave_seq_to_onnx(ckpt, onnx_dir, verify_atol=1e-4)

    meta_path = onnx_dir / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["default_stride"] = 1
    meta_path.write_text(json.dumps(meta))

    pt_labels = predict_record(beats, model=str(ckpt))
    onnx_labels = predict_record(beats, model=str(onnx_dir))
    assert onnx_labels == pt_labels

    strided_dir = tmp_path / "student_onnx_s5"
    strided_dir.mkdir()
    for fname in ("encoder.onnx", "temporal.onnx"):
        (strided_dir / fname).write_bytes((onnx_dir / fname).read_bytes())
    meta["default_stride"] = 5
    (strided_dir / "metadata.json").write_text(json.dumps(meta))

    strided_labels = predict_record(beats, model=str(strided_dir))
    assert len(strided_labels) == 20
    assert all(isinstance(label, int) and label in {0, 1, 2} for label in strided_labels)


def test_api_and_predict_run_without_torch(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("fastapi")
    from src.training.export_onnx import export_wave_seq_to_onnx

    beats = _synthetic_beats(n=10)
    _, _, feat_cols = preprocess_wave_record(beats)
    ckpt = tmp_path / "student.pt"
    _save_tiny_wave_seq(ckpt, feat_cols, window=15, fold=0)
    onnx_dir = tmp_path / "student_onnx"
    export_wave_seq_to_onnx(ckpt, onnx_dir, verify_atol=1e-4)

    script = (
        "import json, sys; "
        "sys.modules['torch'] = None; "
        "from fastapi.testclient import TestClient; "
        "import src.api as api; "
        "import src.predict as pred; "
        "assert pred.model_artifacts_available() is True; "
        "client = TestClient(api.app); "
        "h = client.get('/health'); "
        "assert h.status_code == 200 and h.json()['predict_available'] is True; "
        "info = client.get('/'); "
        "assert info.status_code == 200 and info.json()['model_info']['runtime'] == 'onnxruntime'; "
        "payload = {'beats': [{'signal': [0.1] * 187, 'r_peak_sample': i * 300} for i in range(10)]}; "
        "r = client.post('/predict', json=payload); "
        "assert r.status_code == 200; "
        "body = r.json(); "
        "assert body['n_beats'] == 10 and all(p['prediction'] in (0, 1, 2) for p in body['predictions']); "
        "assert 'torch' not in sys.modules or sys.modules['torch'] is None"
    )
    env = {**os.environ, "HEARTWAVEML_MODEL_PATH": str(onnx_dir)}
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_get_cached_model_loads_once_under_concurrency(tmp_path, monkeypatch):
    model_file = tmp_path / "model.pt"
    model_file.write_bytes(b"pt")
    calls = []
    call_lock = threading.Lock()
    barrier = threading.Barrier(4)

    def fake_load(path):
        time.sleep(0.05)
        with call_lock:
            calls.append(path)
        return ("m", {"model_type": "transformer"})

    monkeypatch.setattr(predict_module, "_load_model", fake_load)

    def worker(_):
        barrier.wait()
        return predict_module._get_cached_model(str(model_file))

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(4)))

    assert len(calls) == 1
    assert all(r == results[0] for r in results)


def test_preprocess_wave_record_rejects_non_finite():
    beats = _synthetic_beats(n=3)
    beats[1]["signal"][5] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        preprocess_wave_record(beats)


def test_get_cached_model_normalizes_path(tmp_path, monkeypatch):
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    calls = []
    monkeypatch.setattr(
        predict_module,
        "_load_fold_ensemble",
        lambda path: calls.append(str(path)) or ([], {"model_type": "wave_seq_ensemble"}),
    )

    predict_module._get_cached_model(f"{bundle_dir}/")
    predict_module._get_cached_model(f"{bundle_dir}/./")
    assert len(calls) == 1


def test_predict_record_rejects_unsupported_artifacts(monkeypatch):
    monkeypatch.setattr(predict_module, "_get_cached_model", lambda path: object())
    with pytest.raises(ValueError, match="Unsupported model artifact"):
        predict_record(_synthetic_beats(n=2), model="model.joblib")

    monkeypatch.setattr(
        predict_module,
        "_get_cached_model",
        lambda path: (object(), {"model_type": "cnn_mlp"}),
    )
    with pytest.raises(ValueError, match="Unsupported model_type"):
        predict_record(_synthetic_beats(n=2), model="modelCNNMLP.pt")


def test_describe_model_detects_matched_filter_ensemble(tmp_path):
    mf_dir = tmp_path / "mf_ensemble"
    (mf_dir / "folds").mkdir(parents=True)
    (mf_dir / "folds" / "fold_0.pt").write_bytes(b"pt")
    (mf_dir / "cv_summary.json").write_text(
        json.dumps({"window": 45, "params": {"use_matched_filter": True}})
    )
    mf_desc = predict_module.describe_model(str(mf_dir))
    assert mf_desc["model_type"] == "WaveSeq-MF-Transformer (5-fold ensemble)"
    assert mf_desc["window"] == 45

    plain_dir = tmp_path / "plain_ensemble"
    (plain_dir / "folds").mkdir(parents=True)
    (plain_dir / "folds" / "fold_0.pt").write_bytes(b"pt")
    (plain_dir / "cv_summary.json").write_text(
        json.dumps({"window": 31, "params": {"use_matched_filter": False}})
    )
    plain_desc = predict_module.describe_model(str(plain_dir))
    assert plain_desc["model_type"] == "WaveSeq-Transformer (5-fold ensemble)"
    assert plain_desc["window"] == 31

    no_summary_dir = tmp_path / "no_summary_ensemble"
    (no_summary_dir / "folds").mkdir(parents=True)
    (no_summary_dir / "folds" / "fold_0.pt").write_bytes(b"pt")
    assert (
        predict_module.describe_model(str(no_summary_dir))["model_type"]
        == "WaveSeq-Transformer (5-fold ensemble)"
    )

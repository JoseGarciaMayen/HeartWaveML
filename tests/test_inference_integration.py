import json

import numpy as np
import pandas as pd
import pytest

import src.evaluate as evaluate_module
import src.pipeline as pipeline_module
import src.predict as predict_module
from src.data.patient_features import build_patient_feature_matrix
from src.evaluate import EVAL_CONFIG, _load_model, evaluate_model
from src.models.engine import save_checkpoint
from src.models.factory import build_model
from src.predict import predict_record
from src.preprocessing import BASE_FEATURE_COLS


@pytest.fixture(autouse=True)
def _clear_predict_cache():
    predict_module._cached_model.cache_clear()
    yield
    predict_module._cached_model.cache_clear()


def _save_tiny_transformer(path):
    cfg = {
        "n_features": 46,
        "d_model": 16,
        "num_heads": 2,
        "ff_dim": 32,
        "num_blocks": 1,
        "dropout": 0.1,
        "num_classes": 3,
        "head_units": 16,
    }
    model = build_model("transformer", cfg)
    save_checkpoint(path, model, model_type="transformer", config=cfg, best_f1_macro=0.5, epoch=1)


def _save_tiny_cnn_mlp(path):
    cfg = {
        "signal_len": 187,
        "n_tab": 46,
        "num_classes": 3,
        "filters": 8,
        "filter_multiplier": 2,
        "mlp_units": [16, 8],
        "dropout": 0.1,
    }
    model = build_model("cnn_mlp", cfg)
    save_checkpoint(path, model, model_type="cnn_mlp", config=cfg, best_f1_macro=0.5, epoch=1)


def test_predict_record_with_checkpoint(tmp_path, monkeypatch):
    ckpt = tmp_path / "modelTransformer.pt"
    _save_tiny_transformer(ckpt)

    beats = [{"signal": [0.0] * 187, "r_peak_sample": i * 300} for i in range(10)]
    monkeypatch.setattr(
        predict_module,
        "preprocess_record",
        lambda b: np.zeros((len(b), 45, 46), dtype=np.float32),
    )

    labels = predict_record(beats, model=str(ckpt))
    assert len(labels) == 10
    assert all(isinstance(label, int) for label in labels)
    assert all(label in {0, 1, 2} for label in labels)


def test_eval_config_predict_with_checkpoints(tmp_path):
    tf_ckpt = tmp_path / "modelTransformer.pt"
    cnn_ckpt = tmp_path / "modelCNNMLP.pt"
    _save_tiny_transformer(tf_ckpt)
    _save_tiny_cnn_mlp(cnn_ckpt)

    rng = np.random.default_rng(3)
    X_seq = rng.normal(size=(8, 45, 46)).astype(np.float32)
    tf_preds = EVAL_CONFIG["transformer"]["predict"](_load_model(str(tf_ckpt)), X_seq)
    assert tf_preds.shape == (8,)
    assert set(np.unique(tf_preds)).issubset({0, 1, 2})

    df_feat = pd.DataFrame(rng.normal(size=(8, 187 + 46)).astype(np.float32))
    cnn_preds = EVAL_CONFIG["cnn_mlp"]["predict"](_load_model(str(cnn_ckpt)), df_feat)
    assert cnn_preds.shape == (8,)
    assert set(np.unique(cnn_preds)).issubset({0, 1, 2})


def test_evaluate_wave_seq_transformer_cv_and_test(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    n_beats = 18
    waveforms = rng.normal(0.0, 0.3, size=(n_beats, 187)).astype(np.float32)
    base_vals = rng.normal(0.0, 1.0, size=(n_beats, len(BASE_FEATURE_COLS))).astype(np.float32)
    records = np.array(["100"] * n_beats, dtype=str)
    y = np.array([0, 1, 2] * (n_beats // 3), dtype=np.int64)

    data = {f"sample_{i}": waveforms[:, i] for i in range(187)}
    for j, col in enumerate(BASE_FEATURE_COLS):
        data[col] = base_vals[:, j]
    data["class"] = y
    data["record"] = records
    data["beat_center"] = np.arange(n_beats) * 300
    csv_path = tmp_path / "mitbih_features.csv"
    pd.DataFrame(data).to_csv(csv_path, index=False)

    _, feat_cols = build_patient_feature_matrix(
        base_vals,
        waveforms,
        records,
        list(BASE_FEATURE_COLS),
        feature_mode="patient_rel_q80_clean",
    )

    model_dir = tmp_path / "wave_seq_transformer"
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
    for fold in range(2):
        model = build_model("wave_seq", cfg)
        save_checkpoint(
            model_dir / "folds" / f"fold_{fold}.pt",
            model,
            model_type="wave_seq",
            config=cfg,
            best_f1_macro=0.5,
            epoch=1,
            extra={
                "fold": fold,
                "feature_mode": "patient_rel_q80_clean",
                "wave_mode": "raw",
                "window": 15,
                "feature_cols": list(feat_cols),
                "scaler_mean": [0.0] * len(feat_cols),
                "scaler_scale": [1.0] * len(feat_cols),
                "train_records": ["101"],
                "val_records": ["106"],
            },
        )
    summary = {
        "fold_mean": {"f1_macro": 0.7752},
        "fold_std": {"f1_macro": 0.0891},
        "oof_metrics": {
            "f1_macro": 0.7899,
            "f1_N": 0.9861,
            "f1_S": 0.4969,
            "f1_V": 0.8866,
            "accuracy": 0.9694,
        },
    }
    (model_dir / "cv_summary.json").write_text(json.dumps(summary))

    cv_metrics = evaluate_model("wave_seq_transformer", model_path=str(model_dir), split="cv")
    assert cv_metrics["f1_macro"] == pytest.approx(0.7899)
    assert "wave_seq_transformer" in pipeline_module.MODELS

    saved = []
    monkeypatch.setattr(evaluate_module, "_save_artifacts", lambda name, m: saved.append(name))
    test_metrics = evaluate_model(
        "wave_seq_transformer",
        model_path=str(model_dir),
        split="test",
        interim_path=str(csv_path),
    )
    assert saved == ["wave_seq_transformer"]
    assert 0.0 <= test_metrics["f1_macro"] <= 1.0

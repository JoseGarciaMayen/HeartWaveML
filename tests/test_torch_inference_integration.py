import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

import src.predict as predict_module  # noqa: E402
from src.evaluate import EVAL_CONFIG, _load_model  # noqa: E402
from src.predict import predict_record  # noqa: E402
from src.torch_models.engine import save_checkpoint  # noqa: E402
from src.torch_models.factory import build_model  # noqa: E402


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


def test_predict_record_with_torch_checkpoint(tmp_path, monkeypatch):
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


def test_eval_config_predict_with_torch_checkpoints(tmp_path):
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

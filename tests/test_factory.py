import numpy as np
import pytest
import torch

from src.models.engine import save_checkpoint
from src.models.factory import (
    build_model,
    load_model,
    predict_array,
)


@pytest.mark.parametrize(
    ("model_type", "config"),
    [
        (
            "tcn",
            {
                "n_features": 46,
                "filters": 16,
                "kernel_size": 3,
                "num_blocks": 2,
                "dropout": 0.1,
                "num_classes": 3,
                "head_units": 16,
            },
        ),
        (
            "transformer",
            {
                "n_features": 46,
                "d_model": 16,
                "num_heads": 2,
                "ff_dim": 32,
                "num_blocks": 1,
                "dropout": 0.1,
                "num_classes": 3,
                "head_units": 16,
            },
        ),
        (
            "seq2seq",
            {
                "n_features": 46,
                "units1": 16,
                "units2": 8,
                "dense_units": 8,
                "dropout": 0.1,
                "num_classes": 3,
            },
        ),
    ],
)
def test_factory_roundtrip_and_predict_sequence(tmp_path, model_type: str, config: dict):
    torch.manual_seed(0)
    model = build_model(model_type, config)
    ckpt = tmp_path / f"{model_type}.pt"
    save_checkpoint(ckpt, model, model_type=model_type, config=config, best_f1_macro=0.5, epoch=1)

    loaded, payload = load_model(ckpt, device="cpu")
    assert payload["model_type"] == model_type

    X = np.random.default_rng(0).normal(size=(7, 45, 46)).astype(np.float32)
    out = predict_array(loaded, X, model_type=model_type, batch_size=3, device="cpu")
    assert out.shape == (7, 45, 3)
    assert np.isfinite(out).all()


def test_factory_roundtrip_and_predict_cnn_mlp_input_variants(tmp_path):
    torch.manual_seed(0)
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
    ckpt = tmp_path / "modelCNNMLP.pt"
    save_checkpoint(ckpt, model, model_type="cnn_mlp", config=cfg, best_f1_macro=0.6, epoch=2)

    loaded, payload = load_model(ckpt, device="cpu")
    assert payload["model_type"] == "cnn_mlp"

    rng = np.random.default_rng(1)
    x_sig_1d = rng.normal(size=(6, 187)).astype(np.float32)
    x_tab = rng.normal(size=(6, 46)).astype(np.float32)
    x_sig_last = x_sig_1d[:, :, None]
    x_combined = np.concatenate([x_sig_1d, x_tab], axis=1)

    out_last = predict_array(
        loaded, [x_sig_last, x_tab], model_type="cnn_mlp", batch_size=4, device="cpu"
    )
    out_2d = predict_array(
        loaded, (x_sig_1d, x_tab), model_type="cnn_mlp", batch_size=4, device="cpu"
    )
    out_comb = predict_array(loaded, x_combined, model_type="cnn_mlp", batch_size=4, device="cpu")

    assert out_last.shape == (6, 3)
    assert np.allclose(out_last, out_2d)
    assert np.allclose(out_last, out_comb)


def test_build_model_rejects_unknown_type():
    with pytest.raises(ValueError, match="Unknown model_type"):
        build_model("unknown_arch", {})


def test_load_model_keeps_payload_state_dict_on_cpu(tmp_path):
    cfg = {
        "n_features": 4,
        "d_model": 8,
        "num_heads": 2,
        "ff_dim": 16,
        "num_blocks": 1,
        "dropout": 0.1,
        "num_classes": 3,
    }
    model = build_model("transformer", cfg)
    ckpt = tmp_path / "tf.pt"
    save_checkpoint(ckpt, model, model_type="transformer", config=cfg, best_f1_macro=0.5, epoch=1)

    loaded, payload = load_model(ckpt, device="cpu")
    assert all(v.device.type == "cpu" for v in payload["model_state_dict"].values())
    out = predict_array(
        loaded,
        np.zeros((2, 5, 4), dtype=np.float32),
        model_type="transformer",
        device="cpu",
    )
    assert out.shape == (2, 5, 3)

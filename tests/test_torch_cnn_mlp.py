import pytest

torch = pytest.importorskip("torch")

import torch.nn as nn  # noqa: E402

from src.torch_models.cnn_mlp import CNNMLP  # noqa: E402
from src.torch_models.engine import load_checkpoint, save_checkpoint  # noqa: E402
from src.torch_models.losses import FocalLoss  # noqa: E402


def test_cnn_mlp_output_shapes_and_signal_len_validation():
    model = CNNMLP(signal_len=187, n_tab=46, num_classes=3, filters=16, mlp_units=(32, 16, 8))
    x_sig_3d = torch.randn(8, 1, 187)
    x_sig_2d = x_sig_3d.squeeze(1)
    x_tab = torch.randn(8, 46)

    out_3d = model(x_sig_3d, x_tab)
    out_2d = model(x_sig_2d, x_tab)
    assert out_3d.shape == (8, 3)
    assert out_2d.shape == (8, 3)

    model_36 = CNNMLP(signal_len=187, n_tab=36, num_classes=3, filters=16, mlp_units=(32, 16, 8))
    assert model_36(x_sig_3d, torch.randn(8, 36)).shape == (8, 3)

    with pytest.raises(ValueError, match=">= 16"):
        CNNMLP(signal_len=15, n_tab=46)


def test_cnn_mlp_batchnorm_stats_untouched_on_init():
    model = CNNMLP(signal_len=187, n_tab=46, filters=16, mlp_units=(32, 16, 8))
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
    assert len(bn_layers) == 4
    for bn in bn_layers:
        assert torch.equal(bn.running_mean, torch.zeros_like(bn.running_mean))
        assert torch.equal(bn.running_var, torch.ones_like(bn.running_var))


def test_cnn_mlp_eval_determinism_and_gradient_flow():
    torch.manual_seed(0)
    model = CNNMLP(
        signal_len=187,
        n_tab=46,
        filters=16,
        mlp_units=(32, 16, 8),
        dropout=0.1136,
    )
    x_sig = torch.randn(8, 1, 187)
    x_tab = torch.randn(8, 46)
    y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 2], dtype=torch.long)

    model.eval()
    with torch.inference_mode():
        out1 = model(x_sig, x_tab)
        out2 = model(x_sig, x_tab)
    assert torch.equal(out1, out2)

    model.train()
    logits = model(x_sig, x_tab)
    loss = FocalLoss(gamma=0.8394, weight=[0.4, 15.0, 4.0])(logits, y)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


def test_cnn_mlp_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(5)
    cfg = {
        "signal_len": 187,
        "n_tab": 46,
        "num_classes": 3,
        "filters": 16,
        "filter_multiplier": 2,
        "mlp_units": [32, 16, 8],
        "dropout": 0.1136,
        "bn_eps": 1e-3,
        "bn_momentum": 0.01,
    }
    model = CNNMLP(**cfg)
    model.eval()
    x_sig = torch.randn(4, 1, 187)
    x_tab = torch.randn(4, 46)
    with torch.inference_mode():
        expected = model(x_sig, x_tab)

    ckpt_path = tmp_path / "modelCNNMLP.pt"
    save_checkpoint(
        ckpt_path,
        model,
        model_type="cnn_mlp",
        config=cfg,
        best_f1_macro=0.61,
        epoch=3,
    )

    payload = load_checkpoint(ckpt_path, device="cpu")
    assert payload["model_type"] == "cnn_mlp"
    assert payload["config"] == cfg
    reloaded = CNNMLP(**payload["config"])
    reloaded.load_state_dict(payload["model_state_dict"])
    reloaded.eval()
    with torch.inference_mode():
        actual = reloaded(x_sig, x_tab)
    assert torch.equal(expected, actual)

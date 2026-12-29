from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.engine import save_checkpoint
from src.models.factory import build_model, load_model, predict_array
from src.models.wave_seq import WaveSeqNet


@pytest.mark.parametrize("temporal_type,blocks", [("tcn", 3), ("transformer", 2), ("bilstm", 2)])
def test_wave_seq_shapes_determinism_gradients_and_roundtrip(tmp_path, temporal_type, blocks):
    torch.manual_seed(0)
    cfg = {
        "n_tab": 16,
        "in_channels": 2,
        "wave_dim": 16,
        "tab_dim": 16,
        "temporal_type": temporal_type,
        "temporal_blocks": blocks,
        "num_heads": 4,
        "ff_dim": 64,
        "dropout": 0.1,
        "num_classes": 3,
        "head_units": 16,
    }
    model = build_model("wave_seq", cfg)
    assert isinstance(model, WaveSeqNet)

    x_wave = torch.randn(4, 9, 2, 187, requires_grad=True)
    x_tab = torch.randn(4, 9, 16, requires_grad=True)

    model.train()
    out_train = model(x_wave, x_tab)
    assert out_train.shape == (4, 9, 3)
    out_train.sum().backward()
    assert x_wave.grad is not None and torch.isfinite(x_wave.grad).all()
    assert x_tab.grad is not None and torch.isfinite(x_tab.grad).all()
    assert x_wave.grad.abs().sum().item() > 0.0
    assert x_tab.grad.abs().sum().item() > 0.0

    model.eval()
    with torch.inference_mode():
        o1 = model(x_wave.detach(), x_tab.detach())
        o2 = model(x_wave.detach(), x_tab.detach())
    assert torch.allclose(o1, o2, atol=1e-6)

    ckpt_path = tmp_path / f"wave_seq_{temporal_type}.pt"
    save_checkpoint(
        ckpt_path,
        model,
        model_type="wave_seq",
        config=cfg,
        best_f1_macro=0.5,
        epoch=1,
    )
    reloaded, payload = load_model(ckpt_path, device="cpu")
    assert payload["model_type"] == "wave_seq"
    preds = predict_array(
        reloaded,
        (x_wave.detach().numpy(), x_tab.detach().numpy()),
        model_type="wave_seq",
        batch_size=2,
        device="cpu",
    )
    assert preds.shape == (4, 9, 3)
    assert np.allclose(preds, o1.numpy(), atol=1e-5)


def test_wave_seq_validation_errors():
    with pytest.raises(ValueError, match="temporal_type"):
        WaveSeqNet(temporal_type="rnn")
    with pytest.raises(ValueError, match="divisible by num_heads"):
        WaveSeqNet(temporal_type="transformer", wave_dim=15, tab_dim=16, num_heads=4)
    with pytest.raises(ValueError, match="even"):
        WaveSeqNet(temporal_type="bilstm", wave_dim=15, tab_dim=16)

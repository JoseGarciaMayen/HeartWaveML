from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.engine import save_checkpoint
from src.models.factory import build_model, load_model, predict_array
from src.models.wave_seq import (
    WaveSeqNet,
    compute_inmodel_mf_templates,
    extract_inmodel_deriv64,
)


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
    with pytest.raises(ValueError, match="mf_channels"):
        WaveSeqNet(use_matched_filter=True, mf_channels=0)
    with pytest.raises(ValueError, match="mf_kernel_size"):
        WaveSeqNet(use_matched_filter=True, mf_kernel_size=65)


def test_wave_seq_matched_filter_templates_parity_and_roundtrip(tmp_path):
    torch.manual_seed(7)
    base_cfg = {
        "n_tab": 61,
        "in_channels": 2,
        "wave_dim": 48,
        "tab_dim": 48,
        "temporal_type": "transformer",
        "temporal_blocks": 2,
        "num_heads": 4,
        "ff_dim": 192,
        "dropout": 0.0,
        "num_classes": 3,
        "head_units": 48,
    }
    plain = WaveSeqNet(**base_cfg)
    mf_cfg = {**base_cfg, "use_matched_filter": True, "mf_channels": 11, "mf_kernel_size": 32}
    mf_model = build_model("wave_seq", mf_cfg)
    assert isinstance(mf_model, WaveSeqNet)
    param_delta = sum(p.numel() for p in mf_model.parameters()) - sum(
        p.numel() for p in plain.parameters()
    )
    # Conv1d(1,11,32,bias=True)=363 + BN(11)=22 + Linear(+11->48)=528 -> 913
    assert param_delta == 913

    with pytest.raises(ValueError, match="use_matched_filter"):
        plain.init_mf_templates(np.zeros((11, 32), dtype=np.float32))

    rng = np.random.default_rng(11)
    x_tr = rng.standard_normal((12, 2, 187)).astype(np.float32)
    y_tr = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2], dtype=np.int64)
    subs_tr = np.array(["N", "·", "L", "R", "A", "a", "J", "V", "V", "F", "F", "E"], dtype="U2")
    tmpls_sub = compute_inmodel_mf_templates(x_tr, y_tr, subs_tr, kernel_size=32)
    assert tmpls_sub.shape == (11, 32)
    # Missing subclass 'e' falls back to parent N beats, excluding F beats.
    d64_tr = extract_inmodel_deriv64(torch.from_numpy(x_tr[:, 0:1, :])).squeeze(1).numpy()
    expected_n_parent = d64_tr[:4, 16:48].mean(axis=0)
    assert np.allclose(tmpls_sub[3], expected_n_parent, atol=1e-6)
    # Missing subclass 'S' falls back to parent S beats (indices 4..6).
    expected_s_parent = d64_tr[4:7, 16:48].mean(axis=0)
    assert np.allclose(tmpls_sub[8], expected_s_parent, atol=1e-6)
    # 'F' beats (indices 9..10) must not contaminate parent V fallback.
    tmpls_nosub = compute_inmodel_mf_templates(x_tr, y_tr, None, kernel_size=32)
    assert tmpls_nosub.shape == (11, 32)
    assert np.allclose(tmpls_nosub[9], d64_tr[7:, 16:48].mean(axis=0), atol=1e-6)

    with pytest.raises(ValueError, match="shape"):
        mf_model.init_mf_templates(np.zeros((10, 32), dtype=np.float32))
    mf_model.init_mf_templates(tmpls_sub)
    assert torch.allclose(
        mf_model.mf_conv.weight.squeeze(1), torch.from_numpy(tmpls_sub), atol=1e-6
    )
    assert torch.all(mf_model.mf_conv.bias == 0.0)

    x_wave = torch.randn(3, 7, 2, 187, requires_grad=True)
    x_tab = torch.randn(3, 7, 61, requires_grad=True)
    mf_model.train()
    out = mf_model(x_wave, x_tab)
    assert out.shape == (3, 7, 3)
    out.sum().backward()
    assert mf_model.mf_conv.weight.grad is not None
    assert torch.isfinite(mf_model.mf_conv.weight.grad).all()
    assert mf_model.mf_conv.weight.grad.abs().sum().item() > 0.0

    mf_model.eval()
    with torch.inference_mode():
        o_full = mf_model(x_wave.detach(), x_tab.detach())
        b, w, c, length = x_wave.shape
        h = mf_model.encode_beats(
            x_wave.detach().reshape(b * w, c, length),
            x_tab.detach().reshape(b * w, -1),
        ).reshape(b, w, -1)
        o_split = mf_model.forward_temporal(h)
    assert torch.allclose(o_full, o_split, atol=1e-6)

    ckpt_path = tmp_path / "wave_seq_mf.pt"
    save_checkpoint(
        ckpt_path, mf_model, model_type="wave_seq", config=mf_cfg, best_f1_macro=0.8, epoch=1
    )
    reloaded, payload = load_model(ckpt_path, device="cpu")
    assert payload["config"]["use_matched_filter"] is True
    with torch.inference_mode():
        o_re = reloaded(x_wave.detach(), x_tab.detach())
    assert torch.allclose(o_full, o_re, atol=1e-6)

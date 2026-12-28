import pytest

torch = pytest.importorskip("torch")

from src.torch_models.engine import load_checkpoint, save_checkpoint  # noqa: E402
from src.torch_models.losses import weighted_sequence_cross_entropy  # noqa: E402
from src.torch_models.transformer import ECGTransformer, PositionalEncoding  # noqa: E402


@pytest.mark.parametrize(
    ("d_model", "num_heads", "num_blocks"),
    [
        (32, 2, 1),
        (64, 4, 2),
    ],
)
def test_ecg_transformer_output_shape(d_model: int, num_heads: int, num_blocks: int):
    model = ECGTransformer(
        n_features=46,
        d_model=d_model,
        num_heads=num_heads,
        ff_dim=128,
        num_blocks=num_blocks,
        dropout=0.2,
        num_classes=3,
    )
    x = torch.randn(4, 45, 46)
    out = model(x)
    assert out.shape == (4, 45, 3)


def test_positional_encoding_buffer_and_max_len():
    pe_mod = PositionalEncoding(d_model=8, max_len=16)
    assert pe_mod.pe.shape == (1, 16, 8)
    assert not pe_mod.pe.requires_grad

    expected_pos0 = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    assert torch.allclose(pe_mod.pe[0, 0], expected_pos0, atol=1e-6)

    x_ok = torch.zeros(2, 16, 8)
    assert torch.allclose(pe_mod(x_ok), pe_mod.pe.expand(2, -1, -1))

    x_too_long = torch.zeros(2, 17, 8)
    with pytest.raises(ValueError, match="exceeds max_len"):
        pe_mod(x_too_long)


def test_ecg_transformer_rejects_indivisible_d_model():
    with pytest.raises(ValueError, match="divisible"):
        ECGTransformer(d_model=30, num_heads=4)


def test_ecg_transformer_eval_determinism_and_gradient_flow():
    torch.manual_seed(0)
    model = ECGTransformer(
        n_features=46,
        d_model=32,
        num_heads=2,
        ff_dim=64,
        num_blocks=2,
        dropout=0.2,
    )
    x = torch.randn(4, 45, 46)
    y_seq = torch.randint(0, 3, (4, 45))
    sw = torch.ones(4, 45)

    model.eval()
    with torch.inference_mode():
        out1 = model(x)
        out2 = model(x)
    assert torch.equal(out1, out2)

    model.train()
    logits = model(x)
    loss = weighted_sequence_cross_entropy(logits, y_seq, sample_weights=sw)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


def test_ecg_transformer_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(7)
    cfg = {
        "n_features": 46,
        "d_model": 32,
        "num_heads": 2,
        "ff_dim": 128,
        "num_blocks": 1,
        "dropout": 0.2115,
        "num_classes": 3,
        "head_units": 32,
        "max_len": 512,
        "layer_norm_eps": 1e-3,
    }
    model = ECGTransformer(**cfg)
    model.eval()
    x = torch.randn(3, 45, 46)
    with torch.inference_mode():
        expected = model(x)

    ckpt_path = tmp_path / "modelTransformer.pt"
    save_checkpoint(
        ckpt_path,
        model,
        model_type="transformer",
        config=cfg,
        best_f1_macro=0.77,
        epoch=8,
    )

    payload = load_checkpoint(ckpt_path, device="cpu")
    assert payload["model_type"] == "transformer"
    assert payload["config"] == cfg
    reloaded = ECGTransformer(**payload["config"])
    reloaded.load_state_dict(payload["model_state_dict"])
    reloaded.eval()
    with torch.inference_mode():
        actual = reloaded(x)
    assert torch.equal(expected, actual)

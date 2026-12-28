import pytest

torch = pytest.importorskip("torch")

import torch.nn as nn  # noqa: E402

from src.torch_models.engine import load_checkpoint, save_checkpoint  # noqa: E402
from src.torch_models.losses import weighted_sequence_cross_entropy  # noqa: E402
from src.torch_models.tcn import TCN, TCNBlock  # noqa: E402


@pytest.mark.parametrize("kernel_size", [3, 5, 7])
@pytest.mark.parametrize("num_blocks", [3, 4, 6])
def test_tcn_output_shape(kernel_size: int, num_blocks: int):
    model = TCN(
        n_features=46,
        filters=16,
        kernel_size=kernel_size,
        num_blocks=num_blocks,
        dropout=0.2,
        num_classes=3,
    )
    x = torch.randn(4, 45, 46)
    out = model(x)
    assert out.shape == (4, 45, 3)


def test_tcn_block_projection_and_length_preservation():
    proj_block = TCNBlock(c_in=46, c_out=32, kernel_size=3, dilation=2, dropout=0.1)
    same_block = TCNBlock(c_in=32, c_out=32, kernel_size=5, dilation=4, dropout=0.1)

    assert isinstance(proj_block.proj, nn.Conv1d)
    assert proj_block.proj.kernel_size == (1,)
    assert isinstance(same_block.proj, nn.Identity)

    x = torch.randn(2, 46, 45)
    y1 = proj_block(x)
    y2 = same_block(y1)
    assert y1.shape == (2, 32, 45)
    assert y2.shape == (2, 32, 45)


def test_tcn_eval_determinism_and_gradient_flow():
    torch.manual_seed(0)
    model = TCN(n_features=46, filters=16, kernel_size=3, num_blocks=3, dropout=0.3)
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


def test_tcn_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(123)
    cfg = {
        "n_features": 46,
        "filters": 16,
        "kernel_size": 3,
        "num_blocks": 3,
        "dropout": 0.2,
        "num_classes": 3,
        "head_units": 32,
    }
    model = TCN(**cfg)
    model.eval()
    x = torch.randn(3, 45, 46)
    with torch.inference_mode():
        expected = model(x)

    ckpt_path = tmp_path / "modelTCN.pt"
    save_checkpoint(
        ckpt_path,
        model,
        model_type="tcn",
        config=cfg,
        best_f1_macro=0.71,
        epoch=5,
    )

    payload = load_checkpoint(ckpt_path, device="cpu")
    assert payload["model_type"] == "tcn"
    assert payload["config"] == cfg
    reloaded = TCN(**payload["config"])
    reloaded.load_state_dict(payload["model_state_dict"])
    reloaded.eval()
    with torch.inference_mode():
        actual = reloaded(x)
    assert torch.equal(expected, actual)

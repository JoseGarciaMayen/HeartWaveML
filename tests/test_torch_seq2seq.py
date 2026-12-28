import pytest

torch = pytest.importorskip("torch")

from src.torch_models.engine import load_checkpoint, save_checkpoint  # noqa: E402
from src.torch_models.losses import weighted_sequence_cross_entropy  # noqa: E402
from src.torch_models.seq2seq import Seq2SeqBiLSTM  # noqa: E402


@pytest.mark.parametrize(
    ("units1", "units2", "dense_units"),
    [
        (216, 69, 26),
        (32, 16, 16),
    ],
)
def test_seq2seq_output_shape(units1: int, units2: int, dense_units: int):
    model = Seq2SeqBiLSTM(
        n_features=46,
        units1=units1,
        units2=units2,
        dense_units=dense_units,
        dropout=0.25,
        num_classes=3,
    )
    x = torch.randn(4, 45, 46)
    out = model(x)
    assert out.shape == (4, 45, 3)


def test_seq2seq_eval_determinism_and_gradient_flow():
    torch.manual_seed(0)
    model = Seq2SeqBiLSTM(
        n_features=46,
        units1=16,
        units2=8,
        dense_units=8,
        dropout=0.25,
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


def test_seq2seq_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(11)
    cfg = {
        "n_features": 46,
        "units1": 16,
        "units2": 8,
        "dense_units": 8,
        "dropout": 0.25,
        "num_classes": 3,
    }
    model = Seq2SeqBiLSTM(**cfg)
    model.eval()
    x = torch.randn(3, 45, 46)
    with torch.inference_mode():
        expected = model(x)

    ckpt_path = tmp_path / "modelSeq2Seq.pt"
    save_checkpoint(
        ckpt_path,
        model,
        model_type="seq2seq",
        config=cfg,
        best_f1_macro=0.74,
        epoch=6,
    )

    payload = load_checkpoint(ckpt_path, device="cpu")
    assert payload["model_type"] == "seq2seq"
    assert payload["config"] == cfg
    reloaded = Seq2SeqBiLSTM(**payload["config"])
    reloaded.load_state_dict(payload["model_state_dict"])
    reloaded.eval()
    with torch.inference_mode():
        actual = reloaded(x)
    assert torch.equal(expected, actual)

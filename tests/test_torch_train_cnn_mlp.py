import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.torch_models.factory import load_torch_model  # noqa: E402
from src.training.train_torch_cnn_mlp import train_cnn_mlp  # noqa: E402


def _write_synthetic_beat_csvs(root, n_rows: int = 24, signal_len: int = 187, n_tab: int = 12):
    rng = np.random.default_rng(7)
    cols = [f"s{i}" for i in range(signal_len)] + [f"t{i}" for i in range(n_tab)]
    paths = {}
    for split in ("train", "cv", "test"):
        data = rng.normal(size=(n_rows, signal_len + n_tab)).astype(np.float32)
        df = pd.DataFrame(data, columns=cols)
        df["class"] = np.array([i % 3 for i in range(n_rows)], dtype=np.int64)
        out = root / f"{split}.csv"
        df.to_csv(out, index=False)
        paths[split] = out
    return paths


def test_train_cnn_mlp_end_to_end_cpu(tmp_path):
    csvs = _write_synthetic_beat_csvs(tmp_path)
    ckpt_path = tmp_path / "modelCNNMLP.pt"

    summary = train_cnn_mlp(
        train_csv=csvs["train"],
        cv_csv=csvs["cv"],
        test_csv=csvs["test"],
        params={
            "filters": 8,
            "filter_multiplier": 2,
            "mlp_units": [16, 16, 8],
            "epochs": 2,
            "batch_size": 8,
            "patience": 2,
            "learning_rate": 1e-3,
        },
        seed=99,
        device="cpu",
        checkpoint_path=ckpt_path,
        eval_test=True,
        verbose=False,
    )

    assert summary["model_type"] == "cnn_mlp"
    assert 1 <= summary["best_epoch"] <= 2
    assert ckpt_path.exists()
    assert summary["model_config"]["signal_len"] == 187
    assert summary["model_config"]["n_tab"] == 12

    for key in ("cv_metrics", "test_metrics"):
        metrics = summary[key]
        assert metrics is not None
        assert {"f1_macro", "f1_N", "f1_S", "f1_V", "accuracy"}.issubset(metrics.keys())
        assert 0.0 <= metrics["f1_macro"] <= 1.0

    loaded, payload = load_torch_model(ckpt_path, device="cpu")
    assert payload["model_type"] == "cnn_mlp"
    with torch.inference_mode():
        logits = loaded(torch.randn(4, 1, 187), torch.randn(4, 12))
    assert logits.shape == (4, 3)

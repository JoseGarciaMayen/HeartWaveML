import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.torch_models.engine import load_checkpoint  # noqa: E402
from src.training.train_torch_seq import (  # noqa: E402
    build_sequence_model,
    train_sequence_model,
)


def _write_synthetic_seq_splits(root, n_samples: int = 24, window: int = 15, n_features: int = 8):
    rng = np.random.default_rng(42)
    for split in ("train", "cv", "test"):
        X = rng.normal(size=(n_samples, window, n_features)).astype(np.float32)
        y_center = np.array([i % 3 for i in range(n_samples)], dtype=np.int64)
        y_seq = np.tile(y_center[:, None], (1, window))
        np.save(root / f"{split}_X.npy", X)
        np.save(root / f"{split}_y.npy", y_center)
        np.save(root / f"{split}_y_seq.npy", y_seq)


@pytest.mark.parametrize(
    ("model_type", "extra_params"),
    [
        ("tcn", {"filters": 16, "kernel_size": 3, "num_blocks": 2}),
        ("transformer", {"d_model": 16, "num_heads": 2, "ff_dim": 32, "num_blocks": 1}),
        ("seq2seq", {"units1": 16, "units2": 8, "dense_units": 8}),
    ],
)
def test_train_sequence_model_end_to_end_cpu(tmp_path, model_type: str, extra_params: dict):
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    _write_synthetic_seq_splits(seq_dir)

    ckpt_path = tmp_path / f"{model_type}.pt"
    params = {"epochs": 2, "batch_size": 8, "patience": 2, "learning_rate": 1e-3, **extra_params}
    summary = train_sequence_model(
        model_type,
        seq_dir=seq_dir,
        params=params,
        seed=123,
        device="cpu",
        checkpoint_path=ckpt_path,
        eval_test=True,
        verbose=False,
    )

    assert summary["model_type"] == model_type
    assert 1 <= summary["best_epoch"] <= 2
    assert ckpt_path.exists()
    assert summary["checkpoint_path"] == str(ckpt_path)

    for metrics_key in ("cv_metrics", "test_metrics"):
        metrics = summary[metrics_key]
        assert metrics is not None
        assert {"f1_macro", "f1_N", "f1_S", "f1_V", "accuracy"}.issubset(metrics.keys())
        assert 0.0 <= metrics["f1_macro"] <= 1.0

    payload = load_checkpoint(ckpt_path, device="cpu")
    assert payload["model_type"] == model_type
    rebuilt, rebuilt_cfg = build_sequence_model(
        payload["model_type"],
        payload["config"]["n_features"],
        payload["config"],
    )
    assert rebuilt_cfg == payload["config"]
    rebuilt.load_state_dict(payload["model_state_dict"])
    rebuilt.eval()

    x = torch.from_numpy(np.load(seq_dir / "test_X.npy")[:4])
    with torch.inference_mode():
        logits = rebuilt(x)
    assert logits.shape == (4, 15, 3)

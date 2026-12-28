from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.torch_models.datasets import (  # noqa: E402
    BeatDataset,
    EcgWindowDataset,
    make_dataloader,
)
from src.utils import get_class_weights  # noqa: E402


def test_ecg_window_dataset_variants():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((10, 7, 4)).astype(np.float32)
    y_center = np.array([0, 0, 1, 2, 0, 1, 0, 2, 0, 0], dtype=np.int64)
    y_seq = rng.integers(0, 3, size=(10, 7), dtype=np.int64)
    sw = np.ones((10, 7), dtype=np.float32)

    ds_base = EcgWindowDataset(X, y_center)
    assert len(ds_base) == 10
    xb, yb = ds_base[0]
    assert xb.shape == (7, 4) and xb.dtype == torch.float32
    assert yb.shape == () and yb.dtype == torch.long

    ds_seq = EcgWindowDataset(X, y_center, y_seq=y_seq)
    xb, yb, ysb = ds_seq[1]
    assert ysb.shape == (7,) and ysb.dtype == torch.long

    ds_sw = EcgWindowDataset(X, y_center, y_seq=y_seq, sample_weights=sw)
    xb, yb, ysb, swb = ds_sw[2]
    assert swb.shape == (7,) and swb.dtype == torch.float32


def test_ecg_window_dataset_from_npy_builds_sample_weights(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.standard_normal((12, 5, 3)).astype(np.float32)
    y_center = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=np.int64)
    y_seq = rng.integers(0, 3, size=(12, 5), dtype=np.int64)

    np.save(tmp_path / "train_X.npy", X)
    np.save(tmp_path / "train_y.npy", y_center)
    np.save(tmp_path / "train_y_seq.npy", y_seq)

    ds = EcgWindowDataset.from_npy(tmp_path, "train", with_sample_weights=True)
    cw = get_class_weights(y_center)
    expected_sw = np.tile(
        np.array([cw[int(c)] for c in y_center], dtype=np.float32)[:, None],
        (1, y_seq.shape[1]),
    )
    assert ds.sample_weights is not None
    assert np.allclose(ds.sample_weights.numpy(), expected_sw)


def test_ecg_window_dataset_from_npy_without_y_seq(tmp_path):
    X = np.zeros((4, 5, 2), dtype=np.float32)
    y_center = np.array([0, 1, 2, 0], dtype=np.int64)
    np.save(tmp_path / "val_X.npy", X)
    np.save(tmp_path / "val_y.npy", y_center)

    ds = EcgWindowDataset.from_npy(tmp_path, "val")
    assert len(ds[0]) == 2
    with pytest.raises(FileNotFoundError):
        EcgWindowDataset.from_npy(tmp_path, "val", with_sample_weights=True)


def test_beat_dataset_and_from_csv(tmp_path):
    rng = np.random.default_rng(2)
    sig = rng.standard_normal((6, 187)).astype(np.float32)
    tab = rng.standard_normal((6, 36)).astype(np.float32)
    y = np.array([0, 1, 2, 0, 2, 1], dtype=np.int64)

    ds_mem = BeatDataset(sig, tab, y)
    x_s, x_t, yt = ds_mem[0]
    assert x_s.shape == (1, 187) and x_s.dtype == torch.float32
    assert x_t.shape == (36,) and x_t.dtype == torch.float32
    assert yt.dtype == torch.long

    cols = [f"s{i}" for i in range(187)] + [f"f{i}" for i in range(36)]
    df = pd.DataFrame(np.hstack([sig, tab]), columns=cols)
    df["class"] = y
    csv_path = tmp_path / "beats.csv"
    df.to_csv(csv_path, index=False)

    ds_csv = BeatDataset.from_csv(csv_path, signal_len=187)
    assert len(ds_csv) == 6
    cs, ct, cy = ds_csv[3]
    assert cs.shape == (1, 187)
    assert ct.shape == (36,)
    assert cy.dtype == torch.long
    assert torch.allclose(cs, ds_mem[3][0])
    assert torch.allclose(ct, ds_mem[3][1])


def test_make_dataloader_batch_shapes_and_seed_reproducibility():
    X = torch.arange(20 * 3 * 2, dtype=torch.float32).reshape(20, 3, 2)
    y = torch.arange(20, dtype=torch.long) % 3
    ds = EcgWindowDataset(X, y)

    dl1 = make_dataloader(ds, batch_size=6, shuffle=True, seed=123, pin_memory=False)
    dl2 = make_dataloader(ds, batch_size=6, shuffle=True, seed=123, pin_memory=False)

    batches1 = list(dl1)
    batches2 = list(dl2)
    assert batches1[0][0].shape == (6, 3, 2)
    assert batches1[0][1].shape == (6,)
    for (x1, y1), (x2, y2) in zip(batches1, batches2, strict=True):
        assert torch.equal(x1, x2)
        assert torch.equal(y1, y2)

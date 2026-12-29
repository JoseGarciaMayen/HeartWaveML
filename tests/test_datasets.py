from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.models.datasets import (
    BeatDataset,
    EcgWindowDataset,
    WaveSeqBatchLoader,
    WaveSeqWindowDataset,
    make_dataloader,
)


def test_ecg_window_dataset_variants():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((10, 7, 4)).astype(np.float32)
    y_center = np.array([0, 0, 1, 2, 0, 1, 0, 2, 0, 0], dtype=np.int64)
    y_seq = rng.integers(0, 3, size=(10, 7), dtype=np.int64)

    ds_base = EcgWindowDataset(X, y_center)
    assert len(ds_base) == 10
    xb, yb = ds_base[0]
    assert xb.shape == (7, 4) and xb.dtype == torch.float32
    assert yb.shape == () and yb.dtype == torch.long

    ds_seq = EcgWindowDataset(X, y_center, y_seq=y_seq)
    xb, yb, ysb = ds_seq[1]
    assert ysb.shape == (7,) and ysb.dtype == torch.long
    assert len(ds_seq[1]) == 3


def test_ecg_window_dataset_from_npy_with_y_seq(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.standard_normal((12, 5, 3)).astype(np.float32)
    y_center = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=np.int64)
    y_seq = rng.integers(0, 3, size=(12, 5), dtype=np.int64)

    np.save(tmp_path / "train_X.npy", X)
    np.save(tmp_path / "train_y.npy", y_center)
    np.save(tmp_path / "train_y_seq.npy", y_seq)

    ds = EcgWindowDataset.from_npy(tmp_path, "train")
    xb, yb, ysb = ds[0]
    assert xb.shape == (5, 3)
    assert yb.item() == int(y_center[0])
    assert np.array_equal(ysb.numpy(), y_seq[0])


def test_ecg_window_dataset_from_npy_without_y_seq(tmp_path):
    X = np.zeros((4, 5, 2), dtype=np.float32)
    y_center = np.array([0, 1, 2, 0], dtype=np.int64)
    np.save(tmp_path / "val_X.npy", X)
    np.save(tmp_path / "val_y.npy", y_center)

    ds = EcgWindowDataset.from_npy(tmp_path, "val")
    assert len(ds[0]) == 2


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


def test_wave_seq_window_dataset_shapes():
    rng = np.random.default_rng(4)
    waves = rng.standard_normal((10, 2, 30)).astype(np.float32)
    feats = rng.standard_normal((10, 6)).astype(np.float32)
    y = np.arange(10, dtype=np.int64) % 3
    win_idxs = np.clip(np.arange(10)[:, None] + np.arange(-2, 3)[None, :], 0, 9)

    ds_seq = WaveSeqWindowDataset(waves, feats, y, win_idxs, use_seq_targets=True)
    xw, xt, yc, ys = ds_seq[1]
    assert xw.shape == (5, 2, 30) and xw.dtype == torch.float32
    assert xt.shape == (5, 6) and xt.dtype == torch.float32
    assert yc.shape == () and yc.dtype == torch.long
    assert ys.shape == (5,) and ys.dtype == torch.long
    assert np.array_equal(ys.numpy(), y[win_idxs[1]])

    ds_center = WaveSeqWindowDataset(waves, feats, y, win_idxs, use_seq_targets=False)
    sample = ds_center[1]
    assert len(sample) == 3


def test_wave_seq_batch_loader_stride_shapes_and_reproducibility():
    rng = np.random.default_rng(10)
    waves = rng.standard_normal((12, 2, 20)).astype(np.float32)
    feats = rng.standard_normal((12, 5)).astype(np.float32)
    y = np.arange(12, dtype=np.int64) % 3
    win_idxs = np.clip(np.arange(12)[:, None] + np.arange(-2, 3)[None, :], 0, 11)

    loader_full = WaveSeqBatchLoader(
        waves, feats, y, win_idxs, batch_size=5, shuffle=False, use_seq_targets=True, stride=1
    )
    batches_full = list(loader_full)
    assert len(loader_full) == 3
    assert len(batches_full) == 3
    assert batches_full[0][0].shape == (5, 5, 2, 20)
    assert batches_full[0][1].shape == (5, 5, 5)
    assert batches_full[0][2].shape == (5,)
    assert batches_full[0][3].shape == (5, 5)

    loader_a = WaveSeqBatchLoader(
        waves,
        feats,
        y,
        win_idxs,
        batch_size=3,
        shuffle=True,
        seed=77,
        use_seq_targets=False,
        stride=3,
    )
    loader_b = WaveSeqBatchLoader(
        waves,
        feats,
        y,
        win_idxs,
        batch_size=3,
        shuffle=True,
        seed=77,
        use_seq_targets=False,
        stride=3,
    )
    ba = list(loader_a)
    bb = list(loader_b)
    assert len(loader_a) == len(ba) == 2
    assert sum(len(b[2]) for b in ba) == 4
    assert all(len(b) == 3 for b in ba)
    for x1, x2 in zip(ba, bb, strict=True):
        assert all(torch.equal(t1, t2) for t1, t2 in zip(x1, x2, strict=True))

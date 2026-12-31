from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.data.patient_features import compute_record_template_features
from src.models.datasets import (
    BeatDataset,
    EcgWindowDataset,
    WaveSeqBatchLoader,
    WaveSeqWindowDataset,
    compute_template_features_torch,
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


def test_compute_template_features_torch_parity():
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 1.0, 187, dtype=np.float32)
    p_wave = 0.25 * np.exp(-0.5 * ((t - 0.18) / 0.03) ** 2)
    qrs = 1.5 * np.exp(-0.5 * ((t - 0.50) / 0.025) ** 2) - 0.35 * np.exp(
        -0.5 * ((t - 0.54) / 0.015) ** 2
    )
    t_wave = 0.35 * np.exp(-0.5 * ((t - 0.80) / 0.05) ** 2)

    # Include tiny realistic baseline variation so non-zero beats are not float32-flat in P-region.
    def noise() -> np.ndarray:
        return rng.normal(scale=1e-3, size=187).astype(np.float32)

    normal = p_wave + qrs + t_wave + noise()
    s_like = (-1.1 * p_wave) + qrs + t_wave + noise()
    v_like = (-1.2 * qrs) + t_wave + noise()
    zeros = np.zeros_like(normal)
    beats = np.stack([normal, s_like, v_like, zeros], axis=0).astype(np.float32)

    refs = np.stack([normal, v_like, zeros], axis=0).astype(np.float32)
    w_batch = np.broadcast_to(beats[None, :, :], (len(refs), len(beats), 187)).copy()
    got = compute_template_features_torch(torch.from_numpy(w_batch), torch.from_numpy(refs)).numpy()

    for b_idx, ref in enumerate(refs):
        expected = compute_record_template_features(beats, template=ref)
        assert np.allclose(got[b_idx], expected, atol=1e-4)


def test_wave_seq_batch_loader_ref_dropout_and_shift():
    rng = np.random.default_rng(31)
    n, length = 8, 40
    # Layout: [m0_rel, m1_rel, tmpl_0..tmpl_14, rr_0, rr_1]
    waves = rng.normal(size=(n, 2, length)).astype(np.float32)
    waves[2, 1] *= 5.0
    feats = rng.normal(size=(n, 2 + 15 + 2)).astype(np.float32)
    y = np.arange(n, dtype=np.int64) % 3
    win_idxs = np.clip(np.arange(n)[:, None] + np.arange(-2, 3)[None, :], 0, n - 1)
    mean = rng.normal(scale=0.1, size=19).astype(np.float32)
    scale = rng.uniform(0.5, 2.0, size=19).astype(np.float32)
    morph_idx = [0, 1]
    tmpl_idx = list(range(2, 17))
    rr_idx = [17, 18]

    waves_orig = waves.copy()
    feats_orig = feats.copy()

    # Reference dropout zeroes w_diff, morph_rel, tmpl while keeping w_norm and rr_phys.
    drop_loader = WaveSeqBatchLoader(
        waves,
        feats,
        y,
        win_idxs,
        batch_size=4,
        shuffle=True,
        seed=5,
        use_seq_targets=False,
        ref_drop_prob=1.0,
        ref_shift_prob=0.0,
        morph_rel_indices=morph_idx,
        tmpl_indices=tmpl_idx,
        scaler_mean=mean,
        scaler_scale=scale,
    )
    for xw, xt, _ in drop_loader:
        assert torch.all(xw[:, :, 1, :] == 0.0)
        assert torch.all(xt[:, :, morph_idx + tmpl_idx] == 0.0)
    assert np.array_equal(drop_loader.waveforms.numpy(), waves_orig)
    assert np.array_equal(drop_loader.features.numpy(), feats_orig)

    # Reference shift recomputes w_diff, morph_rel, and tmpl exactly; keeps rr_phys untouched.
    shift_loader = WaveSeqBatchLoader(
        waves,
        feats,
        y,
        win_idxs,
        batch_size=4,
        shuffle=True,
        seed=9,
        use_seq_targets=False,
        ref_drop_prob=0.0,
        ref_shift_prob=1.0,
        morph_rel_indices=morph_idx,
        tmpl_indices=tmpl_idx,
        scaler_mean=mean,
        scaler_scale=scale,
    )
    xw_s, xt_s, _ = next(iter(shift_loader))
    for b in range(xw_s.shape[0]):
        diff_norms = xw_s[b, :, 1, :].abs().sum(dim=-1)
        r_pos = int(torch.argmin(diff_norms).item())
        ref_wave = xw_s[b, r_pos, 0, :]
        expected_diff = torch.clamp(xw_s[b, :, 0, :] - ref_wave.unsqueeze(0), -10.0, 10.0)
        assert torch.allclose(xw_s[b, :, 1, :], expected_diff, atol=1e-5)

        exp_tmpl = compute_record_template_features(
            xw_s[b, :, 0, :].numpy(), template=ref_wave.numpy()
        )
        exp_tmpl_std = (exp_tmpl - mean[tmpl_idx]) / scale[tmpl_idx]
        assert np.allclose(xt_s[b, :, tmpl_idx].numpy(), exp_tmpl_std, atol=1e-4)

        m_raw = xt_s[b, :, morph_idx].numpy() * scale[morph_idx] + mean[morph_idx]
        assert np.allclose(m_raw[r_pos], 0.0, atol=1e-5)

    # Augmentation is strictly disabled when shuffle=False.
    eval_loader = WaveSeqBatchLoader(
        waves,
        feats,
        y,
        win_idxs,
        batch_size=8,
        shuffle=False,
        use_seq_targets=False,
        ref_drop_prob=1.0,
        morph_rel_indices=morph_idx,
        tmpl_indices=tmpl_idx,
        scaler_mean=mean,
        scaler_scale=scale,
    )
    xw_e, xt_e, _ = next(iter(eval_loader))
    assert np.array_equal(xw_e.numpy(), waves_orig[win_idxs])
    assert np.array_equal(xt_e[:, :, rr_idx].numpy(), feats_orig[win_idxs][:, :, rr_idx])
    assert np.array_equal(xt_e.numpy(), feats_orig[win_idxs])
    assert np.array_equal(shift_loader.waveforms.numpy(), waves_orig)
    assert np.array_equal(shift_loader.features.numpy(), feats_orig)


def test_wave_seq_batch_loader_s_burst_augmentation_isolated_and_exact():
    rng = np.random.default_rng(55)
    n_per_rec, win, length = 20, 11, 40
    n = 2 * n_per_rec
    # Patient A has positive waveform offset/sign and feature base +0; patient B has +100.
    waves = rng.normal(scale=0.5, size=(n, 2, length)).astype(np.float32)
    waves[n_per_rec:, 0, :] += 50.0
    feats = rng.normal(scale=0.3, size=(n, 2 + 15 + 2)).astype(np.float32)
    # Stamp patient ID in RR cols [17, 18] to detect any cross-patient mixing.
    feats[:n_per_rec, 17:19] = 1.0
    feats[n_per_rec:, 17:19] = 2.0
    y = np.array(([0] * 10 + [1] * 10) * 2, dtype=np.int64)
    records = np.array(["101"] * n_per_rec + ["201"] * n_per_rec, dtype=str)
    win_idxs = np.clip(
        np.arange(n)[:, None] + np.arange(-(win // 2), win // 2 + 1)[None, :], 0, n - 1
    )
    win_idxs[:n_per_rec] = np.clip(win_idxs[:n_per_rec], 0, n_per_rec - 1)
    win_idxs[n_per_rec:] = np.clip(win_idxs[n_per_rec:], n_per_rec, n - 1)

    morph_idx = [0, 1]
    tmpl_idx = list(range(2, 17))
    mean = rng.normal(scale=0.1, size=19).astype(np.float32)
    scale = rng.uniform(0.5, 2.0, size=19).astype(np.float32)
    waves_orig = waves.copy()
    feats_orig = feats.copy()

    loader = WaveSeqBatchLoader(
        waves,
        feats,
        y,
        win_idxs,
        batch_size=8,
        shuffle=True,
        seed=13,
        use_seq_targets=True,
        s_burst_prob=1.0,
        s_burst_invert_prob=1.0,
        beat_records=records,
        morph_rel_indices=morph_idx,
        tmpl_indices=tmpl_idx,
        scaler_mean=mean,
        scaler_scale=scale,
    )
    xw, xt, yc, ys = next(iter(loader))
    for b in range(xw.shape[0]):
        # Zero cross-patient mixing (RR col 17 must be constant inside every window).
        rr_vals = xt[b, :, 17].numpy()
        assert np.all(rr_vals == rr_vals[0]) and rr_vals[0] in (1.0, 2.0)
        assert int(yc[b].item()) == int(ys[b, win // 2].item())
        s_frac = float((ys[b] == 1).float().mean().item())
        assert 0.50 <= s_frac <= 0.90

        s_mask = ys[b] == 1
        ref_wave = torch.quantile(xw[b, s_mask, 0, :], 0.5, dim=0)
        exp_diff = torch.clamp(xw[b, :, 0, :] - ref_wave.unsqueeze(0), -10.0, 10.0)
        assert torch.allclose(xw[b, :, 1, :], exp_diff, atol=1e-5)

        exp_tmpl = compute_record_template_features(
            xw[b, :, 0, :].numpy(), template=ref_wave.numpy()
        )
        exp_tmpl_std = (exp_tmpl - mean[tmpl_idx]) / scale[tmpl_idx]
        assert np.allclose(xt[b, :, tmpl_idx].numpy(), exp_tmpl_std, atol=1e-4)

        m_raw = xt[b, :, morph_idx].numpy() * scale[morph_idx] + mean[morph_idx]
        ref_m = np.median(m_raw[s_mask.numpy()], axis=0)
        assert np.allclose(ref_m, 0.0, atol=1e-5)

    assert np.array_equal(loader.waveforms.numpy(), waves_orig)
    assert np.array_equal(loader.features.numpy(), feats_orig)

    # Strictly disabled when shuffle=False.
    eval_loader = WaveSeqBatchLoader(
        waves,
        feats,
        y,
        win_idxs,
        batch_size=8,
        shuffle=False,
        use_seq_targets=True,
        s_burst_prob=1.0,
        s_burst_invert_prob=1.0,
        beat_records=records,
        morph_rel_indices=morph_idx,
        tmpl_indices=tmpl_idx,
        scaler_mean=mean,
        scaler_scale=scale,
    )
    xw_e, xt_e, yc_e, ys_e = next(iter(eval_loader))
    assert np.array_equal(xw_e.numpy(), waves_orig[win_idxs[:8]])
    assert np.array_equal(xt_e.numpy(), feats_orig[win_idxs[:8]])
    assert np.array_equal(yc_e.numpy(), y[:8])
    assert np.array_equal(ys_e.numpy(), y[win_idxs[:8]])


def test_wave_seq_batch_loader_len_matches_iter_with_stride_and_shuffle():
    rng = np.random.default_rng(9)
    n = 17
    waves = rng.normal(size=(n, 2, 16)).astype(np.float32)
    feats = rng.normal(size=(n, 4)).astype(np.float32)
    y = np.arange(n, dtype=np.int64) % 3
    win_idxs = np.clip(np.arange(n)[:, None] + np.arange(-1, 2)[None, :], 0, n - 1)
    for seed in range(20):
        loader = WaveSeqBatchLoader(
            waves, feats, y, win_idxs, batch_size=4, shuffle=True, seed=seed, stride=4
        )
        assert len(loader) == len(list(loader))

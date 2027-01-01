from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data.cv import build_record_window_indices, iter_wave_sequence_folds
from src.data.splitter import DS1_RECORDS, DS2_RECORDS
from src.models.engine import load_checkpoint
from src.training.cv_wave_seq import run_wave_sequence_cv


def _write_synthetic_wave_csv(path, n_base: int = 4, sig_len: int = 32) -> int:
    rng = np.random.default_rng(17)
    ds1_recs = sorted(DS1_RECORDS)[:6]
    ds2_rec = sorted(DS2_RECORDS)[0]

    rows: list[dict] = []
    ds1_total = 0
    for rec in ds1_recs:
        for i in range(18):
            row = {f"sample_{j}": float(rng.normal()) for j in range(sig_len)}
            for j in range(n_base):
                row[f"f{j}"] = float(rng.normal())
            row["class"] = i % 3
            row["record"] = rec
            rows.append(row)
            ds1_total += 1

    # Distractor DS2 record must be excluded from CV.
    for i in range(6):
        row = {f"sample_{j}": float(rng.normal(5.0, 1.0)) for j in range(sig_len)}
        for j in range(n_base):
            row[f"f{j}"] = float(rng.normal(5.0, 1.0))
        row["class"] = i % 3
        row["record"] = ds2_rec
        rows.append(row)

    pd.DataFrame(rows).to_csv(path, index=False)
    return ds1_total


def test_build_record_window_indices_isolation_and_clamping():
    records = np.array(["a", "a", "a", "b", "b", "b"], dtype=str)
    idxs = build_record_window_indices(records, window=5)
    assert idxs.shape == (6, 5)
    assert np.array_equal(idxs[0], np.array([0, 0, 0, 1, 2]))
    assert np.array_equal(idxs[2], np.array([0, 1, 2, 2, 2]))
    assert np.array_equal(idxs[3], np.array([3, 3, 3, 4, 5]))
    assert np.all(idxs[:3] < 3)
    assert np.all(idxs[3:] >= 3)

    with pytest.raises(ValueError, match="odd"):
        build_record_window_indices(records, window=4)


def test_iter_wave_sequence_folds_scaler_isolation():
    rng = np.random.default_rng(1)
    recs = ["101", "106", "108", "109"]
    w_parts, t_parts, y_parts, r_parts = [], [], [], []
    for rec in recs:
        tab = rng.normal(0.0, 1.0, size=(20, 3)).astype(np.float32)
        if rec == "109":
            tab += 500.0
        w_parts.append(rng.normal(0.0, 1.0, size=(20, 2, 16)).astype(np.float32))
        t_parts.append(tab)
        y_parts.append(np.array([i % 3 for i in range(20)], dtype=np.int64))
        r_parts.append(np.array([rec] * 20, dtype=str))

    X_wave = np.concatenate(w_parts, axis=0)
    X_tab = np.concatenate(t_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    records = np.concatenate(r_parts, axis=0)

    checked = False
    for fold in iter_wave_sequence_folds(X_wave, X_tab, y, records, window=3, n_splits=4):
        assert set(fold.train_records) & set(fold.val_records) == set()
        if fold.val_records == ["109"]:
            checked = True
            assert np.all(np.abs(fold.X_train_tab.mean(axis=0)) < 0.2)
            assert np.all(fold.X_val_tab.mean(axis=0) > 100.0)
    assert checked


@pytest.mark.parametrize("temporal_type", ["tcn", "transformer", "bilstm"])
def test_run_wave_sequence_cv_cpu_and_artifacts(tmp_path, temporal_type):
    csv_path = tmp_path / "wave_interim.csv"
    ds1_total = _write_synthetic_wave_csv(csv_path, n_base=4, sig_len=32)
    out_dir = tmp_path / f"cv_{temporal_type}"

    summary = run_wave_sequence_cv(
        temporal_type,
        interim_path=csv_path,
        feature_mode="patient_rel",
        window=5,
        n_splits=3,
        params={
            "wave_dim": 16,
            "tab_dim": 16,
            "temporal_blocks": 2,
            "num_heads": 4,
            "ff_dim": 64,
            "head_units": 16,
            "epochs": 1,
            "batch_size": 8,
            "val_batch_size": 16,
            "train_stride": 2,
            "patience": 1,
            "use_amp": False,
        },
        seed=9,
        device="cpu",
        save_dir=out_dir,
        verbose=False,
    )

    assert summary["n_oof"] == ds1_total
    assert summary["model_type"] == f"wave_seq_{temporal_type}"
    loaded = json.loads((out_dir / "cv_summary.json").read_text())
    assert loaded["n_features"] == 4 + 15
    assert loaded["in_channels"] == 2

    oof = np.load(out_dir / "oof_predictions.npz", allow_pickle=False)
    assert oof["logits"].shape == (ds1_total, 3)
    assert oof["y_true"].shape == (ds1_total,)
    assert np.isfinite(oof["logits"]).all()
    assert set(np.unique(oof["records"]).tolist()).issubset(DS1_RECORDS)


def test_run_wave_sequence_cv_cwt_wave_mode(tmp_path):
    csv_path = tmp_path / "wave_cwt_interim.csv"
    ds1_total = _write_synthetic_wave_csv(csv_path, n_base=4, sig_len=32)
    out_dir = tmp_path / "cv_bilstm_cwt"

    summary = run_wave_sequence_cv(
        "bilstm",
        interim_path=csv_path,
        feature_mode="patient_rel",
        wave_mode="raw_cwt_diff",
        window=5,
        n_splits=3,
        params={
            "wave_dim": 16,
            "tab_dim": 16,
            "temporal_blocks": 2,
            "num_heads": 4,
            "ff_dim": 64,
            "head_units": 16,
            "epochs": 1,
            "batch_size": 8,
            "val_batch_size": 16,
            "train_stride": 2,
            "patience": 1,
            "use_amp": False,
        },
        seed=9,
        device="cpu",
        save_dir=out_dir,
        verbose=False,
    )

    assert summary["n_oof"] == ds1_total
    assert summary["wave_mode"] == "raw_cwt_diff"
    loaded = json.loads((out_dir / "cv_summary.json").read_text())
    assert loaded["wave_mode"] == "raw_cwt_diff"
    assert loaded["in_channels"] == 12

    oof = np.load(out_dir / "oof_predictions.npz", allow_pickle=False)
    assert oof["logits"].shape == (ds1_total, 3)
    assert np.isfinite(oof["logits"]).all()


def test_run_wave_sequence_cv_save_folds(tmp_path):
    csv_path = tmp_path / "wave_save_folds.csv"
    _write_synthetic_wave_csv(csv_path, n_base=4, sig_len=32)
    out_dir = tmp_path / "cv_wave_saved"

    with pytest.raises(ValueError, match="save_dir"):
        run_wave_sequence_cv(
            "bilstm",
            interim_path=csv_path,
            save_folds=True,
            save_dir=None,
            device="cpu",
            verbose=False,
        )

    run_wave_sequence_cv(
        "bilstm",
        interim_path=csv_path,
        feature_mode="patient_rel",
        wave_mode="raw",
        window=5,
        n_splits=3,
        params={
            "wave_dim": 16,
            "tab_dim": 16,
            "temporal_blocks": 2,
            "num_heads": 4,
            "ff_dim": 64,
            "head_units": 16,
            "epochs": 1,
            "batch_size": 8,
            "val_batch_size": 16,
            "train_stride": 2,
            "patience": 1,
            "use_amp": False,
        },
        seed=9,
        device="cpu",
        save_dir=out_dir,
        save_folds=True,
        verbose=False,
    )

    for k in range(3):
        ckpt = load_checkpoint(out_dir / "folds" / f"fold_{k}.pt", device="cpu")
        extra = ckpt["extra"]
        assert ckpt["model_type"] == "wave_seq"
        assert extra["wave_mode"] == "raw"
        assert extra["feature_mode"] == "patient_rel"
        assert extra["window"] == 5
        assert len(extra["feature_cols"]) == 19
        assert len(extra["scaler_mean"]) == 19
        assert len(extra["scaler_scale"]) == 19


def _write_synthetic_rr_wave_csv(path, n_morph: int = 3, sig_len: int = 32) -> int:
    from src.data.patient_features import RR_BASE_COLS

    rng = np.random.default_rng(23)
    ds1_recs = sorted(DS1_RECORDS)[:6]
    rows: list[dict] = []
    for rec in ds1_recs:
        for i in range(18):
            row = {f"sample_{j}": float(rng.normal()) for j in range(sig_len)}
            for j in range(n_morph):
                row[f"m{j}"] = float(rng.normal())
            for col in RR_BASE_COLS:
                row[col] = float(rng.uniform(0.5, 1.2))
            row["class"] = i % 3
            row["record"] = rec
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)
    return len(rows)


def test_run_wave_sequence_cv_q80_and_ref_aug(tmp_path):
    csv_path = tmp_path / "rr_wave_cv.csv"
    ds1_total = _write_synthetic_rr_wave_csv(csv_path, n_morph=3, sig_len=32)
    out_dir = tmp_path / "cv_q80_ref_aug"
    summary = run_wave_sequence_cv(
        "transformer",
        interim_path=csv_path,
        feature_mode="patient_rel_q80",
        wave_mode="raw",
        window=5,
        n_splits=3,
        params={
            "wave_dim": 16,
            "tab_dim": 16,
            "temporal_blocks": 2,
            "num_heads": 4,
            "ff_dim": 64,
            "head_units": 16,
            "epochs": 1,
            "batch_size": 8,
            "val_batch_size": 16,
            "train_stride": 2,
            "patience": 1,
            "use_amp": False,
            "ref_drop_prob": 0.15,
            "ref_shift_prob": 0.05,
        },
        seed=5,
        device="cpu",
        save_dir=out_dir,
        save_folds=True,
        verbose=False,
    )
    assert summary["n_oof"] == ds1_total
    assert summary["in_channels"] == 2
    assert summary["n_features"] == 3 + 15 + 10
    assert (out_dir / "folds" / "fold_0.pt").exists()


def test_run_wave_sequence_cv_q80_clean_s_burst(tmp_path):
    csv_path = tmp_path / "rr_wave_clean_cv.csv"
    ds1_total = _write_synthetic_rr_wave_csv(csv_path, n_morph=3, sig_len=32)
    out_dir = tmp_path / "cv_q80_clean_sburst"
    summary = run_wave_sequence_cv(
        "transformer",
        interim_path=csv_path,
        feature_mode="patient_rel_q80_clean",
        wave_mode="raw",
        window=5,
        n_splits=3,
        params={
            "wave_dim": 16,
            "tab_dim": 16,
            "temporal_blocks": 2,
            "num_heads": 4,
            "ff_dim": 64,
            "head_units": 16,
            "epochs": 1,
            "batch_size": 8,
            "val_batch_size": 16,
            "train_stride": 2,
            "patience": 1,
            "use_amp": False,
            "ref_drop_prob": 0.10,
            "ref_shift_prob": 0.05,
            "s_burst_prob": 0.15,
        },
        seed=5,
        device="cpu",
        save_dir=out_dir,
        save_folds=True,
        verbose=False,
    )
    assert summary["n_oof"] == ds1_total
    assert summary["in_channels"] == 2
    assert summary["n_features"] == 3 + 15 + 10
    assert (out_dir / "folds" / "fold_0.pt").exists()


def test_run_wave_sequence_cv_with_matched_filter(tmp_path):
    csv_path = tmp_path / "rr_wave_mf_cv.csv"
    ds1_total = _write_synthetic_rr_wave_csv(csv_path, n_morph=3, sig_len=32)
    out_dir = tmp_path / "cv_mf"
    with pytest.warns(UserWarning, match="3-class parent"):
        summary = run_wave_sequence_cv(
            "transformer",
            interim_path=csv_path,
            feature_mode="patient_rel_q80_clean",
            wave_mode="raw",
            window=5,
            n_splits=3,
            params={
                "wave_dim": 16,
                "tab_dim": 16,
                "temporal_blocks": 2,
                "num_heads": 4,
                "ff_dim": 64,
                "head_units": 16,
                "epochs": 1,
                "batch_size": 8,
                "val_batch_size": 16,
                "train_stride": 2,
                "patience": 1,
                "use_amp": False,
                "use_matched_filter": True,
            },
            seed=5,
            device="cpu",
            save_dir=out_dir,
            save_folds=True,
            verbose=False,
        )
    assert summary["n_oof"] == ds1_total
    ckpt = load_checkpoint(out_dir / "folds" / "fold_0.pt", device="cpu")
    assert ckpt["config"]["use_matched_filter"] is True
    assert ckpt["config"]["mf_channels"] == 11
    assert ckpt["config"]["mf_kernel_size"] == 32
    assert "mf_conv.weight" in ckpt["model_state_dict"]


def test_run_wave_sequence_cv_rejects_invalid_mf_channels(tmp_path):
    csv_path = tmp_path / "rr_wave_mf_bad.csv"
    _write_synthetic_rr_wave_csv(csv_path, n_morph=3, sig_len=32)
    with pytest.raises(ValueError, match="mf_channels=11"):
        run_wave_sequence_cv(
            "transformer",
            interim_path=csv_path,
            feature_mode="patient_rel_q80_clean",
            wave_mode="raw",
            window=5,
            n_splits=3,
            params={
                "use_matched_filter": True,
                "mf_channels": 6,
                "epochs": 1,
                "use_amp": False,
            },
            seed=5,
            device="cpu",
            verbose=False,
        )

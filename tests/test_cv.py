from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.cv import (
    build_record_windows,
    iter_sequence_folds,
    load_ds1_dataset,
    load_ds1_features,
    load_ds2_dataset,
    load_ds2_wave_dataset,
    make_patient_folds,
)
from src.data.splitter import DS1_RECORDS, DS2_RECORDS


def test_make_patient_folds_disjoint_and_balances_minorities():
    rows_rec: list[str] = []
    rows_y: list[int] = []
    counts = [
        (50, 20, 5),
        (50, 15, 10),
        (50, 10, 15),
        (50, 8, 12),
        (50, 6, 8),
        (60, 0, 20),
        (60, 0, 10),
        (60, 4, 0),
        (60, 3, 0),
        (60, 0, 0),
    ]
    for i, (n0, n1, n2) in enumerate(counts):
        rec = f"r{i:02d}"
        rows_rec.extend([rec] * (n0 + n1 + n2))
        rows_y.extend([0] * n0 + [1] * n1 + [2] * n2)

    rec_arr = np.array(rows_rec, dtype=str)
    y_arr = np.array(rows_y, dtype=np.int64)
    folds = make_patient_folds(rec_arr, y_arr, n_splits=5)

    assert len(folds) == 5
    seen_val_idx: list[int] = []
    for tr_idx, va_idx in folds:
        tr_recs = set(rec_arr[tr_idx].tolist())
        va_recs = set(rec_arr[va_idx].tolist())
        assert tr_recs & va_recs == set()
        assert (y_arr[va_idx] == 1).sum() > 0
        assert (y_arr[va_idx] == 2).sum() > 0
        seen_val_idx.extend(va_idx.tolist())

    assert sorted(seen_val_idx) == list(range(len(y_arr)))


def test_build_record_windows_never_crosses_records_and_clamps_edges():
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]], dtype=np.float32)
    y = np.array([0, 1, 2, 2, 0, 1], dtype=np.int64)
    records = np.array(["a", "a", "a", "b", "b", "b"], dtype=str)

    X_win, y_c, y_s, win_recs = build_record_windows(X, y, records, window=5)
    assert X_win.shape == (6, 5, 1)
    assert np.array_equal(y_c, y)
    assert np.array_equal(win_recs, records)
    # Record "a" windows contain only values from "a" and clamp at edges.
    assert np.array_equal(X_win[0, :, 0], np.array([0.0, 0.0, 0.0, 1.0, 2.0], dtype=np.float32))
    assert np.array_equal(X_win[2, :, 0], np.array([0.0, 1.0, 2.0, 2.0, 2.0], dtype=np.float32))
    assert np.array_equal(y_s[0], np.array([0, 0, 0, 1, 2], dtype=np.int64))
    # Record "b" windows never leak values from "a".
    assert np.all(X_win[3:, :, 0] >= 10.0)
    assert np.all(X_win[:3, :, 0] < 10.0)

    with pytest.raises(ValueError, match="odd"):
        build_record_windows(X, y, records, window=4)


def test_iter_sequence_folds_fits_scaler_on_train_only():
    rng = np.random.default_rng(0)
    recs = ["101", "106", "108", "109"]
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    r_parts: list[np.ndarray] = []
    for rec in recs:
        base = rng.normal(0.0, 1.0, size=(20, 2)).astype(np.float32)
        if rec == "109":
            base += 1000.0
        x_parts.append(base)
        y_parts.append(np.array([i % 3 for i in range(20)], dtype=np.int64))
        r_parts.append(np.array([rec] * 20, dtype=str))

    X_raw = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    records = np.concatenate(r_parts, axis=0)

    found_outlier_fold = False
    for fold in iter_sequence_folds(X_raw, y, records, window=3, n_splits=4):
        assert fold.scaler is not None
        assert set(fold.train_records) & set(fold.val_records) == set()
        if fold.val_records == ["109"]:
            found_outlier_fold = True
            assert np.all(np.abs(fold.X_train.mean(axis=(0, 1))) < 0.2)
            assert np.all(np.abs(fold.X_train.std(axis=(0, 1)) - 1.0) < 0.2)
            assert np.all(fold.X_val.mean(axis=(0, 1)) > 100.0)
    assert found_outlier_fold


def test_load_ds1_features_excludes_ds2_and_class4(tmp_path):
    ds1_rec = sorted(DS1_RECORDS)[0]
    ds2_rec = sorted(DS2_RECORDS)[0]
    df = pd.DataFrame(
        {
            "f0": [1.0, 2.0, 3.0, 4.0],
            "f1": [0.5, 1.5, 2.5, 3.5],
            "class": [0, 3, 4, 1],
            "record": [ds1_rec, ds1_rec, ds1_rec, ds2_rec],
        }
    )
    csv_path = tmp_path / "features.csv"
    df.to_csv(csv_path, index=False)

    X_raw, y, records, feat_cols = load_ds1_features(csv_path)
    assert feat_cols == ["f0", "f1"]
    assert X_raw.shape == (2, 2)
    assert np.array_equal(y, np.array([0, 2], dtype=np.int64))
    assert np.array_equal(records, np.array([ds1_rec, ds1_rec], dtype=str))


def test_load_ds1_dataset_patient_rel_and_hybrid(tmp_path):
    rng = np.random.default_rng(5)
    ds1_rec = sorted(DS1_RECORDS)[0]
    ds2_rec = sorted(DS2_RECORDS)[0]

    rows: list[dict] = []
    for rec, n_rows in ((ds1_rec, 12), (ds2_rec, 6)):
        for i in range(n_rows):
            row = {f"sample_{j}": float(rng.normal()) for j in range(30)}
            for j in range(4):
                row[f"f{j}"] = float(rng.normal())
            row["class"] = 4 if (rec == ds1_rec and i == 11) else (i % 3)
            row["record"] = rec
            rows.append(row)

    csv_path = tmp_path / "full_features.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    X_pat, y_pat, recs_pat, cols_pat = load_ds1_dataset(csv_path, feature_mode="patient_rel")
    assert X_pat.shape == (11, 19)
    assert len(cols_pat) == 19
    assert np.isfinite(X_pat).all()
    assert len(y_pat) == 11
    assert set(recs_pat.tolist()) == {ds1_rec}

    X_hyb, y_hyb, recs_hyb, cols_hyb = load_ds1_dataset(csv_path, feature_mode="hybrid")
    assert X_hyb.shape == (11, 23)
    assert len(cols_hyb) == 23
    assert np.isfinite(X_hyb).all()
    assert np.array_equal(y_pat, y_hyb)
    assert np.array_equal(recs_pat, recs_hyb)


def test_load_ds2_dataset_and_wave_exclude_ds1_and_class4(tmp_path):
    rng = np.random.default_rng(13)
    ds1_rec = sorted(DS1_RECORDS)[0]
    ds2_rec = sorted(DS2_RECORDS)[0]

    rows: list[dict] = []
    for rec, n_rows in ((ds1_rec, 8), (ds2_rec, 12)):
        for i in range(n_rows):
            row = {f"sample_{j}": float(rng.normal()) for j in range(30)}
            for j in range(4):
                row[f"f{j}"] = float(rng.normal())
            if rec == ds2_rec and i == 11:
                row["class"] = 4
            elif rec == ds2_rec and i == 10:
                row["class"] = 3
            else:
                row["class"] = i % 3
            row["record"] = rec
            rows.append(row)

    csv_path = tmp_path / "full_split.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    X_base, y_base, recs_base, cols_base = load_ds2_dataset(csv_path, feature_mode="base")
    assert cols_base == ["f0", "f1", "f2", "f3"]
    assert X_base.shape == (11, 4)
    assert y_base[-1] == 2
    assert set(recs_base.tolist()) == {ds2_rec}

    X_pat, y_pat, recs_pat, cols_pat = load_ds2_dataset(csv_path, feature_mode="patient_rel")
    assert X_pat.shape == (11, 19)
    assert len(cols_pat) == 19
    assert np.array_equal(y_pat, y_base)
    assert np.array_equal(recs_pat, recs_base)

    X_w, X_tab, y_w, recs_w, cols_w = load_ds2_wave_dataset(
        csv_path, feature_mode="patient_rel", wave_mode="raw"
    )
    assert X_w.shape == (11, 2, 30)
    assert X_tab.shape == (11, 19)
    assert len(cols_w) == 19
    assert np.array_equal(y_w, y_base)
    assert np.array_equal(recs_w, recs_base)
    assert np.isfinite(X_w).all() and np.isfinite(X_tab).all()


def test_build_record_windows_empty():
    from src.data.cv import build_record_windows

    x_w, y_c, y_s, recs = build_record_windows(
        np.empty((0, 4), dtype=np.float32),
        np.empty((0,), dtype=np.int64),
        np.empty((0,), dtype=str),
        window=5,
    )
    assert x_w.shape == (0, 5, 4)
    assert y_c.shape == (0,)
    assert y_s.shape == (0, 5)
    assert recs.shape == (0,)

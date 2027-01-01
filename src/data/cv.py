from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data.patient_features import (
    VALID_PATIENT_FEATURE_MODES,
    VALID_WAVE_MODES,
    build_patient_feature_matrix,
    build_patient_waveforms,
)
from src.data.splitter import DS1_RECORDS, DS2_RECORDS

DEFAULT_INTERIM_PATH = "data/interim/mitbih_features_only.csv"
DEFAULT_FULL_INTERIM_PATH = "data/interim/mitbih_features.csv"
VALID_FEATURE_MODES = ("base",) + VALID_PATIENT_FEATURE_MODES


@dataclass
class SequenceFold:
    fold: int
    train_records: list[str]
    val_records: list[str]
    X_train: np.ndarray
    y_train_center: np.ndarray
    y_train_seq: np.ndarray
    X_val: np.ndarray
    y_val_center: np.ndarray
    y_val_seq: np.ndarray
    val_beat_records: np.ndarray
    scaler: StandardScaler | None = None


def _load_split_dataset(
    allowed_records: set[str] | frozenset[str],
    interim_path: str | Path | None = None,
    *,
    feature_mode: str = "base",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if feature_mode not in VALID_FEATURE_MODES:
        expected = ", ".join(VALID_FEATURE_MODES)
        raise ValueError(f"Unknown feature_mode '{feature_mode}'. Expected one of: {expected}.")
    if DS1_RECORDS & DS2_RECORDS:
        raise ValueError("DS1_RECORDS and DS2_RECORDS must be disjoint.")

    if feature_mode == "base":
        df = pd.read_csv(interim_path or DEFAULT_INTERIM_PATH)
        rec_s = df["record"].astype(str)
        mask = (df["class"] != 4) & rec_s.isin(allowed_records)
        df = df.loc[mask].reset_index(drop=True)
        df["class"] = df["class"].replace({3: 2})
        df["record"] = df["record"].astype(str)

        excluded = {"class", "record", "beat_center"}
        feature_cols = [c for c in df.columns if c not in excluded and not c.startswith("sample_")]
        X_raw = df[feature_cols].to_numpy(dtype=np.float32)
        y = df["class"].to_numpy(dtype=np.int64)
        records = df["record"].to_numpy(dtype=str)
        return X_raw, y, records, feature_cols

    df = pd.read_csv(interim_path or DEFAULT_FULL_INTERIM_PATH)
    rec_s = df["record"].astype(str)
    mask = (df["class"] != 4) & rec_s.isin(allowed_records)
    df = df.loc[mask].reset_index(drop=True)
    df["class"] = df["class"].replace({3: 2})
    df["record"] = df["record"].astype(str)

    sample_cols = sorted(
        [c for c in df.columns if c.startswith("sample_")],
        key=lambda c: int(c.split("_")[1]),
    )
    if not sample_cols:
        raise ValueError("Expected sample_* waveform columns for patient_rel/hybrid feature mode.")

    meta_cols = set(sample_cols) | {"class", "record", "beat_center"}
    base_cols = [c for c in df.columns if c not in meta_cols]
    waveforms = df[sample_cols].to_numpy(dtype=np.float32)
    X_base = df[base_cols].to_numpy(dtype=np.float32)
    y = df["class"].to_numpy(dtype=np.int64)
    records = df["record"].to_numpy(dtype=str)
    X_out, feat_cols = build_patient_feature_matrix(
        X_base, waveforms, records, base_cols, feature_mode=feature_mode
    )
    return X_out, y, records, feat_cols


def load_ds1_features(
    interim_path: str | Path = DEFAULT_INTERIM_PATH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load DS1 beats only (excluding class 4 and remapping Fusion 3 -> 2)."""
    return _load_split_dataset(DS1_RECORDS, interim_path, feature_mode="base")


def load_ds1_dataset(
    interim_path: str | Path | None = None,
    *,
    feature_mode: str = "base",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load DS1 features in 'base', 'patient_rel', or 'hybrid' mode (DS2 excluded)."""
    return _load_split_dataset(DS1_RECORDS, interim_path, feature_mode=feature_mode)


def load_ds2_dataset(
    interim_path: str | Path | None = None,
    *,
    feature_mode: str = "base",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load DS2 features in 'base', 'patient_rel', or 'hybrid' mode (DS1 excluded)."""
    return _load_split_dataset(DS2_RECORDS, interim_path, feature_mode=feature_mode)


def build_record_windows(
    X: np.ndarray,
    y: np.ndarray,
    records: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build edge-clamped context windows within each patient record."""
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be a positive odd integer, got {window}.")

    if len(X) == 0:
        return (
            np.empty((0, window, X.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0, window), dtype=np.int64),
            np.empty((0,), dtype=records.dtype),
        )

    half = window // 2
    offsets = np.arange(-half, half + 1)[None, :]
    x_chunks: list[np.ndarray] = []
    y_center_chunks: list[np.ndarray] = []
    y_seq_chunks: list[np.ndarray] = []
    rec_chunks: list[np.ndarray] = []

    for rec in pd.unique(records):
        pos = np.flatnonzero(records == rec)
        rec_x = X[pos]
        rec_y = y[pos]
        n = len(pos)
        idxs = np.clip(np.arange(n)[:, None] + offsets, 0, n - 1)
        x_chunks.append(rec_x[idxs])
        y_center_chunks.append(rec_y)
        y_seq_chunks.append(rec_y[idxs])
        rec_chunks.append(np.full(n, rec, dtype=records.dtype))

    return (
        np.concatenate(x_chunks, axis=0).astype(np.float32, copy=False),
        np.concatenate(y_center_chunks, axis=0).astype(np.int64, copy=False),
        np.concatenate(y_seq_chunks, axis=0).astype(np.int64, copy=False),
        np.concatenate(rec_chunks, axis=0),
    )


def make_patient_folds(
    records: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Assign patient records to folds minimizing marginal L2 imbalance on S, V, and size."""
    rec_arr = np.asarray(records, dtype=str)
    y_arr = np.asarray(y, dtype=np.int64)

    if len(rec_arr) != len(y_arr):
        raise ValueError(f"Mismatched lengths: records={len(rec_arr)}, y={len(y_arr)}.")
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}.")

    unique_records = sorted(set(rec_arr.tolist()))
    if len(unique_records) < n_splits:
        raise ValueError(
            f"Need at least n_splits={n_splits} unique records, got {len(unique_records)}."
        )

    stats: list[tuple[str, int, int, int]] = []
    for r in unique_records:
        mask = rec_arr == r
        ns = int((y_arr[mask] == 1).sum())
        nv = int((y_arr[mask] == 2).sum())
        nn = int(mask.sum())
        stats.append((r, ns, nv, nn))

    tot_s = max(sum(x[1] for x in stats), 1)
    tot_v = max(sum(x[2] for x in stats), 1)
    tot_n = max(sum(x[3] for x in stats), 1)

    stats.sort(key=lambda x: (-max(x[1] / tot_s, x[2] / tot_v), -x[3], x[0]))

    fs = [0] * n_splits
    fv = [0] * n_splits
    fn = [0] * n_splits
    fold_recs: list[set[str]] = [set() for _ in range(n_splits)]

    for r, ns, nv, nn in stats:
        best_k = min(
            range(n_splits),
            key=lambda k: (
                ((2 * fs[k] * ns + ns * ns) / (tot_s * tot_s))
                + ((2 * fv[k] * nv + nv * nv) / (tot_v * tot_v))
                + 0.5 * ((2 * fn[k] * nn + nn * nn) / (tot_n * tot_n)),
                k,
            ),
        )
        fs[best_k] += ns
        fv[best_k] += nv
        fn[best_k] += nn
        fold_recs[best_k].add(r)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        val_mask = np.isin(rec_arr, list(fold_recs[k]))
        folds.append((np.flatnonzero(~val_mask), np.flatnonzero(val_mask)))
    return folds


def iter_sequence_folds(
    X_raw: np.ndarray,
    y: np.ndarray,
    records: np.ndarray,
    *,
    window: int = 45,
    n_splits: int = 5,
) -> Iterator[SequenceFold]:
    """Yield leakage-free sequence folds with StandardScaler fit on train beats only."""
    rec_arr = np.asarray(records, dtype=str)
    y_arr = np.asarray(y, dtype=np.int64)
    splits = make_patient_folds(rec_arr, y_arr, n_splits=n_splits)

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        scaler = StandardScaler()
        x_tr_scaled = scaler.fit_transform(X_raw[tr_idx]).astype(np.float32)
        x_va_scaled = scaler.transform(X_raw[va_idx]).astype(np.float32)

        tr_recs = rec_arr[tr_idx]
        va_recs = rec_arr[va_idx]
        x_tr_win, y_tr_c, y_tr_s, _ = build_record_windows(
            x_tr_scaled, y_arr[tr_idx], tr_recs, window
        )
        x_va_win, y_va_c, y_va_s, va_beat_recs = build_record_windows(
            x_va_scaled, y_arr[va_idx], va_recs, window
        )

        yield SequenceFold(
            fold=fold_idx,
            train_records=sorted(set(tr_recs.tolist())),
            val_records=sorted(set(va_recs.tolist())),
            X_train=x_tr_win,
            y_train_center=y_tr_c,
            y_train_seq=y_tr_s,
            X_val=x_va_win,
            y_val_center=y_va_c,
            y_val_seq=y_va_s,
            val_beat_records=va_beat_recs,
            scaler=scaler,
        )


@dataclass
class WaveSequenceFold:
    fold: int
    train_records: list[str]
    val_records: list[str]
    X_train_wave: np.ndarray
    X_train_tab: np.ndarray
    y_train: np.ndarray
    train_window_idxs: np.ndarray
    X_val_wave: np.ndarray
    X_val_tab: np.ndarray
    y_val: np.ndarray
    val_window_idxs: np.ndarray
    val_beat_records: np.ndarray
    scaler: StandardScaler | None = None
    train_beat_records: np.ndarray | None = None
    train_indices: np.ndarray | None = None


def build_record_window_indices(records: np.ndarray, window: int) -> np.ndarray:
    """Build edge-clamped window index matrix (N, W) strictly within each patient record."""
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be a positive odd integer, got {window}.")

    rec_arr = np.asarray(records, dtype=str)
    half = window // 2
    offsets = np.arange(-half, half + 1)[None, :]
    idxs = np.empty((len(rec_arr), window), dtype=np.int64)

    for rec in pd.unique(rec_arr):
        pos = np.flatnonzero(rec_arr == rec)
        local = np.clip(np.arange(len(pos))[:, None] + offsets, 0, len(pos) - 1)
        idxs[pos] = pos[local]
    return idxs


def _load_split_wave_dataset(
    allowed_records: set[str] | frozenset[str],
    interim_path: str | Path | None = None,
    *,
    feature_mode: str = "patient_rel",
    wave_mode: str = "raw",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if feature_mode not in VALID_PATIENT_FEATURE_MODES:
        expected = ", ".join(VALID_PATIENT_FEATURE_MODES)
        raise ValueError(f"Unknown feature_mode '{feature_mode}'. Expected one of: {expected}.")
    if wave_mode not in VALID_WAVE_MODES:
        expected = ", ".join(VALID_WAVE_MODES)
        raise ValueError(f"Unknown wave_mode '{wave_mode}'. Expected one of: {expected}.")
    if DS1_RECORDS & DS2_RECORDS:
        raise ValueError("DS1_RECORDS and DS2_RECORDS must be disjoint.")

    df = pd.read_csv(interim_path or DEFAULT_FULL_INTERIM_PATH)
    rec_s = df["record"].astype(str)
    mask = (df["class"] != 4) & rec_s.isin(allowed_records)
    df = df.loc[mask].reset_index(drop=True)
    df["class"] = df["class"].replace({3: 2})
    df["record"] = df["record"].astype(str)

    sample_cols = sorted(
        [c for c in df.columns if c.startswith("sample_")],
        key=lambda c: int(c.split("_")[1]),
    )
    if not sample_cols:
        raise ValueError("Expected sample_* waveform columns for WaveSeqNet dataset.")

    meta_cols = set(sample_cols) | {"class", "record", "beat_center"}
    base_cols = [c for c in df.columns if c not in meta_cols]
    waveforms = df[sample_cols].to_numpy(dtype=np.float32)
    X_base = df[base_cols].to_numpy(dtype=np.float32)
    y = df["class"].to_numpy(dtype=np.int64)
    records = df["record"].to_numpy(dtype=str)

    X_wave = build_patient_waveforms(waveforms, records, wave_mode=wave_mode)
    X_tab, feat_cols = build_patient_feature_matrix(
        X_base, waveforms, records, base_cols, feature_mode=feature_mode
    )
    return X_wave, X_tab, y, records, feat_cols


def load_ds1_wave_dataset(
    interim_path: str | Path | None = None,
    *,
    feature_mode: str = "patient_rel",
    wave_mode: str = "raw",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load DS1 normalized waveforms and patient-relative tabular features."""
    return _load_split_wave_dataset(
        DS1_RECORDS, interim_path, feature_mode=feature_mode, wave_mode=wave_mode
    )


def load_ds2_wave_dataset(
    interim_path: str | Path | None = None,
    *,
    feature_mode: str = "patient_rel",
    wave_mode: str = "raw",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load DS2 normalized waveforms and patient-relative tabular features."""
    return _load_split_wave_dataset(
        DS2_RECORDS, interim_path, feature_mode=feature_mode, wave_mode=wave_mode
    )


def iter_wave_sequence_folds(
    X_wave: np.ndarray,
    X_tab: np.ndarray,
    y: np.ndarray,
    records: np.ndarray,
    *,
    window: int = 31,
    n_splits: int = 5,
) -> Iterator[WaveSequenceFold]:
    """Yield leakage-free lazy wave+tabular sequence folds with StandardScaler on train only."""
    rec_arr = np.asarray(records, dtype=str)
    y_arr = np.asarray(y, dtype=np.int64)
    splits = make_patient_folds(rec_arr, y_arr, n_splits=n_splits)

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        scaler = StandardScaler()
        x_tr_tab = scaler.fit_transform(X_tab[tr_idx]).astype(np.float32)
        x_va_tab = scaler.transform(X_tab[va_idx]).astype(np.float32)

        tr_recs = rec_arr[tr_idx]
        va_recs = rec_arr[va_idx]
        tr_win_idxs = build_record_window_indices(tr_recs, window)
        va_win_idxs = build_record_window_indices(va_recs, window)

        yield WaveSequenceFold(
            fold=fold_idx,
            train_records=sorted(set(tr_recs.tolist())),
            val_records=sorted(set(va_recs.tolist())),
            X_train_wave=X_wave[tr_idx],
            X_train_tab=x_tr_tab,
            y_train=y_arr[tr_idx],
            train_window_idxs=tr_win_idxs,
            X_val_wave=X_wave[va_idx],
            X_val_tab=x_va_tab,
            y_val=y_arr[va_idx],
            val_window_idxs=va_win_idxs,
            val_beat_records=va_recs,
            scaler=scaler,
            train_beat_records=tr_recs,
            train_indices=tr_idx,
        )


_AAMI5_SYMBOLS: frozenset[str] = frozenset(
    {"N", "·", "L", "R", "e", "j", "A", "a", "J", "S", "V", "E", "F", "/", "f", "Q"}
)


def load_ds1_beat_subclasses(
    interim_path: str | Path | None = None,
    *,
    combined_path: str | Path | None = None,
    raw_dir: str | Path = "data/raw/mit-bih-arrhythmia-database-1.0.0",
    records: np.ndarray | None = None,
) -> np.ndarray | None:
    """Load beat-aligned AAMI subclass symbols from DS1 .atr annotations, or None if unavailable."""
    if combined_path is None:
        comb_p = (
            Path(interim_path).parent / "mitbih_combined_records.csv"
            if interim_path is not None
            else Path("data/interim/mitbih_combined_records.csv")
        )
    else:
        comb_p = Path(combined_path)
    raw_p = Path(raw_dir)
    if not comb_p.is_file() or not raw_p.is_dir():
        return None

    comb = pd.read_csv(comb_p, usecols=["record", "beat_center", "class"])
    comb_rec = comb["record"].astype(str)
    mask = (comb["class"] != 4) & comb_rec.isin(DS1_RECORDS)
    comb_sub = comb.loc[mask].reset_index(drop=True)
    rec_arr = comb_sub["record"].astype(str).to_numpy(dtype=str)
    bc_arr = comb_sub["beat_center"].to_numpy(dtype=np.int64)

    if records is not None:
        ref_recs = np.asarray(records, dtype=str)
        if len(rec_arr) != len(ref_recs) or not np.array_equal(rec_arr, ref_recs):
            return None

    import wfdb

    n = len(rec_arr)
    subs = np.empty(n, dtype="U2")
    matched = 0
    for rec in pd.unique(rec_arr):
        rec_s = str(rec)
        rec_path = raw_p / rec_s
        if not rec_path.with_suffix(".atr").is_file():
            return None
        ann = wfdb.rdann(str(rec_path), "atr")
        pos_to_sym: dict[int, str] = {}
        for sample, sym in zip(ann.sample, ann.symbol, strict=True):
            if sym in _AAMI5_SYMBOLS:
                pos_to_sym[int(sample)] = "N" if sym == "·" else str(sym)

        row_idxs = np.flatnonzero(rec_arr == rec_s)
        for ri in row_idxs:
            bc = int(bc_arr[ri])
            sym_hit = pos_to_sym.get(bc)
            if sym_hit is None:
                for delta in (-1, 1, -2, 2):
                    if (bc + delta) in pos_to_sym:
                        sym_hit = pos_to_sym[bc + delta]
                        break
            if sym_hit is None:
                raise AssertionError(f"Unmatched beat_center={bc} in DS1 record {rec_s}.")
            subs[ri] = sym_hit
            matched += 1

    assert matched == n, f"Matched {matched}/{n} DS1 subclass annotations."
    return subs

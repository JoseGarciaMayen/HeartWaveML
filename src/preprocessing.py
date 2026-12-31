import functools
import threading

import joblib
import numpy as np

from src.config import SEQUENCES
from src.data.features import (
    _RR_COLS,
    MORPH_FEATURE_COLS,
    compute_rr_features_record,
    extract_features_from_beat,
    extract_features_from_beats,
    extract_features_from_dataframe,
)
from src.data.patient_features import (
    TEMPLATE_FEATURE_NAMES,
    build_patient_feature_matrix,
    build_patient_waveforms,
    compute_record_normalized_waveforms,
    compute_record_q80_rr_features,
    compute_record_relative_features,
    compute_record_template_features,
)
from src.data.splitter import (
    CV_RECORDS,
    DS1_RECORDS,
    DS2_RECORDS,
    TRAIN_RECORDS,
    split_data,
)

__all__ = [
    "extract_features_from_beat",
    "extract_features_from_dataframe",
    "split_data",
    "preprocess_record",
    "preprocess_wave_record",
    "preprocess_wave_arrays",
    "DS1_RECORDS",
    "DS2_RECORDS",
    "CV_RECORDS",
    "TRAIN_RECORDS",
]

WINDOW = SEQUENCES.get("window", 45)
BASE_FEATURE_COLS: tuple[str, ...] = MORPH_FEATURE_COLS + tuple(_RR_COLS)


_SCALER_LOCK = threading.Lock()


@functools.lru_cache(maxsize=1)
def _load_scaler_cached():
    return joblib.load("src/saved_models/scaler_seq.joblib")


def _get_scaler():
    with _SCALER_LOCK:
        return _load_scaler_cached()


def _extract_arrays_base(
    waveforms: np.ndarray,
    r_peaks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    wf = np.asarray(waveforms, dtype=np.float32)
    rp = np.asarray(r_peaks, dtype=np.float64)
    if wf.ndim != 2 or len(wf) == 0:
        raise ValueError("beats must not be empty")
    if len(rp) != len(wf):
        raise ValueError(f"Mismatched lengths: waveforms={len(wf)}, r_peaks={len(rp)}.")
    if not np.isfinite(wf).all():
        raise ValueError("Beat signals must contain only finite values.")

    morph = np.nan_to_num(extract_features_from_beats(wf), nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    rr_vals = np.nan_to_num(compute_rr_features_record(rp), nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    x_base = np.concatenate([morph, rr_vals], axis=1)
    return wf, x_base, list(BASE_FEATURE_COLS)


def _extract_record_base(beats: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if len(beats) == 0:
        raise ValueError("beats must not be empty")
    waveforms = np.asarray([b["signal"] for b in beats], dtype=np.float32)
    r_peaks = np.asarray([b["r_peak_sample"] for b in beats], dtype=np.float64)
    return _extract_arrays_base(waveforms, r_peaks)


def preprocess_record(beats: list[dict]) -> np.ndarray:
    """Builds (n_beats, WINDOW, 46) scaled sliding windows over an ordered ECG recording.

    RR features are computed over the *entire* recording, exactly matching how
    training builds them (grouped by record) instead of an isolated fragment.
    """
    if WINDOW < 1 or WINDOW % 2 == 0:
        raise ValueError(f"WINDOW must be a positive odd integer, got {WINDOW}.")
    _, x_base, _ = _extract_record_base(beats)
    scaled = _get_scaler().transform(x_base)

    n = len(beats)
    K = WINDOW // 2
    idxs = np.clip(np.arange(n)[:, None] + np.arange(-K, K + 1)[None, :], 0, n - 1)
    return scaled[idxs].astype(np.float32)


def preprocess_wave_arrays(
    waveforms: np.ndarray,
    r_peaks: np.ndarray,
    *,
    feature_mode: str = "patient_rel_q80_clean",
    wave_mode: str = "raw",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build patient-normalized waveforms (n, C, 187) and tabular features (n, F) from arrays."""
    wf, x_base, base_cols = _extract_arrays_base(waveforms, r_peaks)
    if wave_mode == "raw" and feature_mode == "patient_rel_q80_clean":
        x_wave = compute_record_normalized_waveforms(wf, wave_mode="raw")
        n_morph = len(MORPH_FEATURE_COLS)
        x_morph_rel = compute_record_relative_features(x_base[:, :n_morph])
        x_tmpl = compute_record_template_features(wf)
        x_rr_q80, rr_q80_cols = compute_record_q80_rr_features(
            x_base, base_cols, soft_log=True, self_center_bg=True
        )
        feat_cols = (
            [f"{c}_rel" for c in MORPH_FEATURE_COLS] + list(TEMPLATE_FEATURE_NAMES) + rr_q80_cols
        )
        return x_wave, np.concatenate([x_morph_rel, x_tmpl, x_rr_q80], axis=1), feat_cols

    records = np.full(len(wf), "record", dtype=str)
    x_wave = build_patient_waveforms(wf, records, wave_mode=wave_mode)
    x_tab, feat_cols = build_patient_feature_matrix(
        x_base, wf, records, base_cols, feature_mode=feature_mode
    )
    return x_wave, x_tab, feat_cols


def preprocess_wave_record(
    beats: list[dict],
    *,
    feature_mode: str = "patient_rel_q80_clean",
    wave_mode: str = "raw",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Builds patient-normalized waveforms (n, C, 187) and tabular features (n, F)."""
    if len(beats) == 0:
        raise ValueError("beats must not be empty")
    waveforms = np.asarray([b["signal"] for b in beats], dtype=np.float32)
    r_peaks = np.asarray([b["r_peak_sample"] for b in beats], dtype=np.float64)
    return preprocess_wave_arrays(
        waveforms, r_peaks, feature_mode=feature_mode, wave_mode=wave_mode
    )

import functools

import joblib
import numpy as np
import pandas as pd

from src.config import SEQUENCES
from src.data.features import (
    _RR_COLS,
    _compute_rr_features,
    extract_features_from_beat,
    extract_features_from_dataframe,
)
from src.data.patient_features import (
    build_patient_feature_matrix,
    build_patient_waveforms,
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
    "DS1_RECORDS",
    "DS2_RECORDS",
    "CV_RECORDS",
    "TRAIN_RECORDS",
]

WINDOW = SEQUENCES.get("window", 45)

MORPH_FEATURE_COLS: tuple[str, ...] = (
    "mean",
    "std",
    "var",
    "median",
    "mad",
    "skewness",
    "kurtosis",
    "max_val",
    "min_val",
    "range",
    "peak_to_peak",
    "energy",
    "power",
    "rms",
    "zero_crossings",
    "mean_crossings",
    "r_peak_std_ratio",
    "num_peaks",
    "r_peak_amplitude",
    "r_peak_position",
    "total_area",
    "segment_0_mean",
    "segment_0_std",
    "segment_0_area",
    "segment_1_mean",
    "segment_1_std",
    "segment_1_area",
    "segment_2_mean",
    "segment_2_std",
    "segment_2_area",
    "segment_3_mean",
    "segment_3_std",
    "segment_3_area",
    "segment_4_mean",
    "segment_4_std",
    "segment_4_area",
)
BASE_FEATURE_COLS: tuple[str, ...] = MORPH_FEATURE_COLS + tuple(_RR_COLS)


@functools.lru_cache(maxsize=1)
def _get_scaler():
    return joblib.load("src/saved_models/scaler_seq.joblib")


def _extract_record_base(beats: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if len(beats) == 0:
        raise ValueError("beats must not be empty")

    waveforms = np.asarray([b["signal"] for b in beats], dtype=np.float32)
    feature_rows = [extract_features_from_beat(w) for w in waveforms]
    features_df = (
        pd.DataFrame(feature_rows)
        .reindex(columns=list(MORPH_FEATURE_COLS), fill_value=0.0)
        .fillna(0.0)
    )

    rr_input = pd.DataFrame(
        {
            "record": ["record"] * len(beats),
            "beat_center": [b["r_peak_sample"] for b in beats],
        }
    )
    rr_df = (
        _compute_rr_features(rr_input).reindex(columns=list(_RR_COLS), fill_value=0.0).fillna(0.0)
    )

    x_base = np.concatenate(
        [features_df.to_numpy(dtype=np.float32), rr_df.to_numpy(dtype=np.float32)],
        axis=1,
    )
    return waveforms, x_base, list(BASE_FEATURE_COLS)


def preprocess_record(beats: list[dict]) -> np.ndarray:
    """Builds (n_beats, WINDOW, 46) scaled sliding windows over an ordered ECG recording.

    RR features are computed over the *entire* recording, exactly matching how
    training builds them (grouped by record) instead of an isolated fragment.
    """
    _, x_base, _ = _extract_record_base(beats)
    scaled = _get_scaler().transform(x_base)

    n = len(beats)
    K = WINDOW // 2
    idxs = np.clip(np.arange(n)[:, None] + np.arange(-K, K + 1)[None, :], 0, n - 1)
    return scaled[idxs].astype(np.float32)


def preprocess_wave_record(
    beats: list[dict],
    *,
    feature_mode: str = "patient_rel_q80_clean",
    wave_mode: str = "raw",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Builds patient-normalized waveforms (n, C, 187) and tabular features (n, F)."""
    waveforms, x_base, base_cols = _extract_record_base(beats)
    records = np.full(len(beats), "record", dtype=str)
    x_wave = build_patient_waveforms(waveforms, records, wave_mode=wave_mode)
    x_tab, feat_cols = build_patient_feature_matrix(
        x_base, waveforms, records, base_cols, feature_mode=feature_mode
    )
    return x_wave, x_tab, feat_cols

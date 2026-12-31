import numpy as np
import pandas as pd
import pytest
from scipy.signal import find_peaks

from src.data.features import (
    _RR_COLS,
    MORPH_FEATURE_COLS,
    _count_peaks_batch,
    compute_rr_features_record,
    extract_features_from_beat,
    extract_features_from_beats,
)


def _reference_matrix(waveforms: np.ndarray) -> np.ndarray:
    rows = [extract_features_from_beat(row) for row in waveforms]
    df = pd.DataFrame(rows).reindex(columns=list(MORPH_FEATURE_COLS), fill_value=0.0).fillna(0.0)
    return df.to_numpy(dtype=np.float64)


def test_extract_features_from_beat_key_order():
    t = np.linspace(0.0, 1.0, 187)
    sample = np.sin(2 * np.pi * 3 * t) + 0.8 * np.exp(-(((t - 0.5) / 0.03) ** 2))
    assert list(extract_features_from_beat(sample).keys()) == list(MORPH_FEATURE_COLS)


def test_extract_features_from_beats_matches_single_beat():
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 1.0, 187)
    ecg_like = np.vstack(
        [
            0.2 * np.sin(2 * np.pi * 2 * t)
            + 1.0 * np.exp(-(((t - 0.5) / 0.025) ** 2))
            + rng.normal(0.0, 0.05, 187)
            for _ in range(4)
        ]
    )
    zero_beat = np.zeros((1, 187))
    const_beat = np.full((1, 187), 0.3)
    neg_beat = -np.abs(ecg_like[:1]) - 0.1
    batch = np.vstack([ecg_like, zero_beat, const_beat, neg_beat])

    vec = extract_features_from_beats(batch)
    ref = _reference_matrix(batch)
    assert vec.shape == (len(batch), len(MORPH_FEATURE_COLS))
    assert np.allclose(vec, ref, atol=1e-5, rtol=1e-5)

    single = extract_features_from_beats(ecg_like[:1])
    assert single.shape == (1, len(MORPH_FEATURE_COLS))
    assert np.allclose(single, ref[:1], atol=1e-5, rtol=1e-5)

    empty = extract_features_from_beats(np.zeros((0, 187)))
    assert empty.shape == (0, len(MORPH_FEATURE_COLS))


def test_count_peaks_batch_matches_scipy_edge_cases():
    rng = np.random.default_rng(11)
    rows = [
        rng.normal(0.0, 0.5, 187),
        np.full(187, 0.5),
        np.zeros(187),
    ]
    plateau = np.zeros(187)
    plateau[40:45] = 1.0
    plateau[100:103] = 0.8
    rows.append(plateau)

    # Close peaks with exact tied heights (tests rightmost tie-break parity with SciPy).
    ties = np.zeros(187)
    ties[50] = 1.0
    ties[60] = 1.0
    ties[70] = 1.0
    ties[95] = 0.9
    ties[102] = 0.9
    rows.append(ties)

    wv = np.vstack(rows)
    heights = np.max(wv, axis=1) * 0.1
    got = _count_peaks_batch(wv, heights, distance=18)
    ref = np.array(
        [len(find_peaks(wv[i], height=heights[i], distance=18)[0]) for i in range(len(wv))],
        dtype=np.float64,
    )
    assert np.array_equal(got, ref)
    assert _count_peaks_batch(np.zeros((0, 187)), np.zeros(0), distance=18).shape == (0,)


@pytest.mark.parametrize("n_beats", [0, 1, 2, 5, 6, 9, 10, 11, 100])
def test_compute_rr_features_record_matches_pandas(n_beats: int):
    rng = np.random.default_rng(23 + n_beats)
    centers = np.cumsum(rng.integers(180, 420, size=n_beats)).astype(np.float64)
    got = compute_rr_features_record(centers)
    assert got.shape == (n_beats, len(_RR_COLS))
    if n_beats == 0:
        return
    pre = np.empty(n_beats, dtype=np.float64)
    post = np.empty(n_beats, dtype=np.float64)
    if n_beats > 1:
        intervals = (centers[1:] - centers[:-1]) / 360.0
        pre[1:] = intervals
        post[:-1] = intervals
        pre[0] = pre[1]
        post[-1] = post[-2]
    else:
        pre[0] = 0.0
        post[0] = 0.0
    s = pd.Series(pre)
    lm = s.rolling(10, min_periods=1).mean().to_numpy()
    gm = s.expanding(min_periods=1).mean().to_numpy()
    ls = s.rolling(10, min_periods=2).std().fillna(0.0).to_numpy()
    rm = np.nan_to_num(
        np.sqrt(s.diff().pow(2).rolling(5, min_periods=1).mean().to_numpy()), nan=0.0
    )
    ref = np.column_stack(
        [
            pre,
            post,
            pre / (post + 1e-6),
            lm,
            gm,
            pre / (lm + 1e-6),
            post / (lm + 1e-6),
            pre / (gm + 1e-6),
            ls,
            rm,
        ]
    )
    assert np.allclose(got, ref, atol=1e-10, rtol=1e-10)

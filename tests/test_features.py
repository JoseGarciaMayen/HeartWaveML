import numpy as np
import pandas as pd

from src.data.features import (
    MORPH_FEATURE_COLS,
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

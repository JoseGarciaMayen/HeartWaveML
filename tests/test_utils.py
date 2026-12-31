import numpy as np
import pytest

from src.utils import apply_filter, get_class_mapping, get_filter_coeffs, get_record_numbers


def test_get_filter_coeffs_shape_and_normalisation():
    b, a = get_filter_coeffs(order=5)
    assert len(b) == len(a) == 6
    assert a[0] == pytest.approx(1.0)


def test_apply_filter_attenuates_high_frequencies():
    fs = 360
    t = np.arange(187) / fs
    low = np.sin(2 * np.pi * 5 * t)
    high = np.sin(2 * np.pi * 120 * t)

    b, a = get_filter_coeffs(cutoff_freq=40, fs=fs)
    filtered = apply_filter(low + high, b, a)

    assert filtered.shape == (187,)
    high_residual = np.std(filtered - low)
    assert high_residual < np.std(high)


def test_class_mapping_covers_five_classes():
    mapping = get_class_mapping()
    assert set(mapping.values()) == {0, 1, 2, 3, 4}
    assert mapping["N"] == 0
    assert mapping["V"] == 2


def test_apply_filter_2d_matches_1d_rows():
    rng = np.random.default_rng(11)
    batch = rng.normal(size=(8, 187))
    b, a = get_filter_coeffs(cutoff_freq=40, fs=360)

    filtered_2d = apply_filter(batch, b, a, axis=1)
    filtered_1d = np.vstack([apply_filter(row, b, a) for row in batch])

    assert filtered_2d.shape == batch.shape
    assert np.allclose(filtered_2d, filtered_1d, atol=1e-12)


def test_get_record_numbers_sorted(monkeypatch):
    import src.utils as utils_mod

    monkeypatch.setattr(utils_mod.os, "listdir", lambda _p: ["209.atr", "100.atr", "101.hea"])
    assert get_record_numbers() == ["100", "209"]

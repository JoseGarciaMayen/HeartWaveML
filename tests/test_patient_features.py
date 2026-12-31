from __future__ import annotations

import numpy as np
import pytest

from src.data.patient_features import (
    CWT_FREQS_HZ,
    RR_BASE_COLS,
    TEMPLATE_FEATURE_NAMES,
    build_patient_feature_matrix,
    build_patient_waveforms,
    compute_record_cwt_waveforms,
    compute_record_normalized_waveforms,
    compute_record_q80_rr_features,
    compute_record_relative_features,
    compute_record_template_features,
)


def _synthetic_beats(length: int = 187) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, length, dtype=np.float32)
    p_wave = 0.25 * np.exp(-0.5 * ((t - 0.18) / 0.03) ** 2)
    qrs = 1.5 * np.exp(-0.5 * ((t - 0.50) / 0.025) ** 2) - 0.35 * np.exp(
        -0.5 * ((t - 0.54) / 0.015) ** 2
    )
    t_wave = 0.35 * np.exp(-0.5 * ((t - 0.80) / 0.05) ** 2)
    normal = p_wave + qrs + t_wave

    # S-like beat: inverted/missing P wave with intact QRS morphology.
    s_like = (-1.1 * p_wave) + qrs + t_wave
    # V-like beat: inverted and widened QRS morphology.
    v_like = (-1.2 * qrs) + t_wave

    beats = np.stack([normal] * 10 + [s_like] * 2 + [v_like] * 2, axis=0)
    labels = np.array([0] * 10 + [1] * 2 + [2] * 2, dtype=np.int64)
    return beats.astype(np.float32), labels


def test_compute_record_template_features_separates_normal_s_and_v():
    beats, labels = _synthetic_beats()
    feats = compute_record_template_features(beats)
    assert feats.shape == (len(beats), len(TEMPLATE_FEATURE_NAMES))
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()

    idx = {name: i for i, name in enumerate(TEMPLATE_FEATURE_NAMES)}
    n_mask = labels == 0
    s_mask = labels == 1
    v_mask = labels == 2

    assert np.all(feats[n_mask, idx["tmpl_corr_qrs"]] > 0.95)
    assert np.all(feats[n_mask, idx["tmpl_corr_p"]] > 0.9)

    assert np.all(feats[s_mask, idx["tmpl_corr_qrs"]] > 0.95)
    assert np.all(feats[s_mask, idx["tmpl_corr_p"]] < 0.0)
    assert np.all(feats[s_mask, idx["tmpl_qrs_minus_p_corr"]] > 1.0)

    assert np.all(feats[v_mask, idx["tmpl_corr_qrs"]] < 0.0)
    assert np.all(
        feats[v_mask, idx["tmpl_l2_qrs"]].mean() > feats[n_mask, idx["tmpl_l2_qrs"]].mean()
    )


def test_compute_record_template_features_edge_cases():
    single = np.linspace(-1.0, 1.0, 30, dtype=np.float32)[None, :]
    out_single = compute_record_template_features(single)
    assert out_single.shape == (1, len(TEMPLATE_FEATURE_NAMES))
    assert np.isfinite(out_single).all()

    zeros = np.zeros((5, 30), dtype=np.float32)
    out_zeros = compute_record_template_features(zeros)
    assert out_zeros.shape == (5, len(TEMPLATE_FEATURE_NAMES))
    assert np.isfinite(out_zeros).all()

    with pytest.raises(ValueError, match="Expected 2D waveforms"):
        compute_record_template_features(np.zeros((3, 5), dtype=np.float32))


def test_compute_record_relative_features_shift_and_scale_invariance():
    rng = np.random.default_rng(3)
    x = rng.normal(loc=1.5, scale=0.4, size=(50, 6)).astype(np.float32)
    rel_orig = compute_record_relative_features(x)
    rel_shifted_scaled = compute_record_relative_features(2.0 * x + 10.0)

    assert rel_orig.shape == x.shape
    assert np.isfinite(rel_orig).all()
    assert np.allclose(rel_orig, rel_shifted_scaled, atol=1e-4)


def test_build_patient_feature_matrix_isolation_and_modes():
    rng = np.random.default_rng(7)
    beats_a, _ = _synthetic_beats(length=60)
    beats_b, _ = _synthetic_beats(length=60)
    waveforms = np.concatenate([beats_a, beats_b], axis=0)
    x_base = rng.normal(size=(len(waveforms), 4)).astype(np.float32)
    records = np.array(["101"] * len(beats_a) + ["201"] * len(beats_b), dtype=str)
    base_cols = ["f0", "f1", "f2", "f3"]

    x_pat, cols_pat = build_patient_feature_matrix(
        x_base, waveforms, records, base_cols, feature_mode="patient_rel"
    )
    assert x_pat.shape == (len(waveforms), 4 + len(TEMPLATE_FEATURE_NAMES))
    assert len(cols_pat) == 4 + len(TEMPLATE_FEATURE_NAMES)
    assert np.isfinite(x_pat).all()

    x_hyb, cols_hyb = build_patient_feature_matrix(
        x_base, waveforms, records, base_cols, feature_mode="hybrid"
    )
    assert x_hyb.shape == (len(waveforms), 8 + len(TEMPLATE_FEATURE_NAMES))
    assert len(cols_hyb) == 8 + len(TEMPLATE_FEATURE_NAMES)
    assert np.isfinite(x_hyb).all()

    # Mutating record B must not alter record A features.
    x_base_mod = x_base.copy()
    waveforms_mod = waveforms.copy()
    mask_b = records == "201"
    x_base_mod[mask_b] += 100.0
    waveforms_mod[mask_b] *= -5.0

    x_pat_mod, _ = build_patient_feature_matrix(
        x_base_mod, waveforms_mod, records, base_cols, feature_mode="patient_rel"
    )
    mask_a = records == "101"
    assert np.array_equal(x_pat[mask_a], x_pat_mod[mask_a])


def test_compute_record_normalized_waveforms_and_isolation():
    beats, labels = _synthetic_beats(length=60)
    out = compute_record_normalized_waveforms(beats)
    assert out.shape == (len(beats), 2, 60)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()

    out_scaled = compute_record_normalized_waveforms(beats * 4.5 + 3.0)
    assert np.allclose(out, out_scaled, atol=1e-4)

    # Channel 1 is the residual against the median beat, near zero for normal beats.
    assert np.max(np.abs(out[labels == 0, 1])) < 1e-4
    # Abnormal beats preserve strong residual contrast.
    assert np.linalg.norm(out[labels == 2, 1]) > 1.0

    single = compute_record_normalized_waveforms(
        np.linspace(-1.0, 1.0, 30, dtype=np.float32)[None, :]
    )
    assert single.shape == (1, 2, 30)
    assert np.isfinite(single).all()

    zeros = compute_record_normalized_waveforms(np.zeros((4, 30), dtype=np.float32))
    assert np.isfinite(zeros).all()

    beats_b, _ = _synthetic_beats(length=60)
    combined = np.concatenate([beats, beats_b], axis=0)
    recs = np.array(["101"] * len(beats) + ["201"] * len(beats_b), dtype=str)
    bw = build_patient_waveforms(combined, recs)
    combined_mod = combined.copy()
    combined_mod[recs == "201"] *= -10.0
    bw_mod = build_patient_waveforms(combined_mod, recs)
    assert np.array_equal(bw[recs == "101"], bw_mod[recs == "101"])


def test_wave_modes_diff_and_cwt_invariance_and_isolation():
    beats, _ = _synthetic_beats(length=187)

    out_diff = compute_record_normalized_waveforms(beats, wave_mode="raw_diff")
    assert out_diff.shape == (len(beats), 3, 187)
    assert out_diff.dtype == np.float32
    assert np.isfinite(out_diff).all()

    out_cwt = compute_record_normalized_waveforms(beats, wave_mode="raw_cwt_diff")
    assert out_cwt.shape == (len(beats), 3 + len(CWT_FREQS_HZ), 187)
    assert out_cwt.dtype == np.float32
    assert np.isfinite(out_cwt).all()

    out_diff_scaled = compute_record_normalized_waveforms(beats * 4.5 + 3.0, wave_mode="raw_diff")
    out_cwt_scaled = compute_record_normalized_waveforms(
        beats * 4.5 + 3.0, wave_mode="raw_cwt_diff"
    )
    assert np.allclose(out_diff, out_diff_scaled, atol=1e-4)
    assert np.allclose(out_cwt, out_cwt_scaled, atol=1e-4)

    beats_b, _ = _synthetic_beats(length=187)
    combined = np.concatenate([beats, beats_b], axis=0)
    recs = np.array(["101"] * len(beats) + ["201"] * len(beats_b), dtype=str)
    bw = build_patient_waveforms(combined, recs, wave_mode="raw_cwt_diff")
    combined_mod = combined.copy()
    combined_mod[recs == "201"] *= -10.0
    bw_mod = build_patient_waveforms(combined_mod, recs, wave_mode="raw_cwt_diff")
    assert np.array_equal(bw[recs == "101"], bw_mod[recs == "101"])

    with pytest.raises(ValueError, match="Unknown wave_mode"):
        compute_record_normalized_waveforms(beats, wave_mode="invalid")
    with pytest.raises(ValueError, match="Unknown wave_mode"):
        build_patient_waveforms(combined, recs, wave_mode="invalid")


def test_compute_record_cwt_waveforms_zero_phase_and_edge_cases():
    length = 187
    center = length // 2
    t = np.arange(length, dtype=np.float32)
    pulse = np.exp(-0.5 * ((t - center) / 3.0) ** 2)[None, :]
    cwt = compute_record_cwt_waveforms(pulse)
    assert cwt.shape == (1, len(CWT_FREQS_HZ), length)
    assert cwt.dtype == np.float32
    assert np.isfinite(cwt).all()
    assert np.all(np.argmax(cwt[0], axis=1) == center)

    # Constant (DC) signal must yield near-zero response across all bandpass scales.
    const = np.full((3, 60), 7.5, dtype=np.float32)
    cwt_const = compute_record_cwt_waveforms(const)
    assert np.allclose(cwt_const, 0.0, atol=1e-5)

    single = compute_record_normalized_waveforms(
        np.linspace(-1.0, 1.0, 30, dtype=np.float32)[None, :],
        wave_mode="raw_cwt_diff",
    )
    assert single.shape == (1, 3 + len(CWT_FREQS_HZ), 30)
    assert np.isfinite(single).all()

    zeros = compute_record_normalized_waveforms(
        np.zeros((4, 30), dtype=np.float32),
        wave_mode="raw_cwt_diff",
    )
    assert zeros.shape == (4, 3 + len(CWT_FREQS_HZ), 30)
    assert np.isfinite(zeros).all()


def test_compute_record_q80_rr_features_and_mode():
    rng = np.random.default_rng(37)
    base_cols = list(RR_BASE_COLS)
    idx = {name: i for i, name in enumerate(base_cols)}

    # Majority short (70% at ~0.5s) vs minority slow (30% at ~1.0s).
    n = 100
    pre = np.concatenate([rng.normal(0.5, 0.04, 70), rng.normal(1.0, 0.04, 30)])
    post = pre.copy()
    x = np.zeros((n, len(base_cols)), dtype=np.float32)
    x[:, idx["rr_pre"]] = pre
    x[:, idx["rr_post"]] = post
    x[:, idx["rr_local_mean"]] = pre
    x[:, idx["rr_global_mean"]] = pre
    x[:, idx["rr_ratio"]] = pre / post
    x[:, idx["rr_pre_norm_local"]] = 1.0
    x[:, idx["rr_post_norm_local"]] = 1.0
    x[:, idx["rr_pre_norm_global"]] = 1.0
    x[:, idx["rr_local_std"]] = rng.uniform(0.02, 0.08, n)
    x[:, idx["rr_rmssd"]] = rng.uniform(0.02, 0.08, n)

    out, out_cols = compute_record_q80_rr_features(x, base_cols)
    assert out.shape == (n, len(base_cols))
    assert out_cols == [f"{c}_q80" for c in base_cols]
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    # Short beats remain strongly negative against Q80 slow anchor.
    assert np.median(out[:70, idx["rr_pre"]]) < -1.5

    # Exact multiplicative scale invariance on duration and variance RR features.
    x_scaled = x.copy()
    for col in ("rr_pre", "rr_post", "rr_local_mean", "rr_global_mean", "rr_local_std", "rr_rmssd"):
        x_scaled[:, idx[col]] *= 1.5
    out_scaled, _ = compute_record_q80_rr_features(x_scaled, base_cols)
    assert np.allclose(out, out_scaled, atol=1e-5)

    single, _ = compute_record_q80_rr_features(x[:1], base_cols)
    assert single.shape == (1, len(base_cols))
    assert np.isfinite(single).all()

    beats_a, _ = _synthetic_beats(length=60)
    beats_b, _ = _synthetic_beats(length=60)
    waveforms = np.concatenate([beats_a, beats_b], axis=0)
    morph_cols = ["m0", "m1", "m2"]
    full_cols = morph_cols + list(RR_BASE_COLS)
    x_full = rng.normal(loc=0.5, scale=0.3, size=(len(waveforms), len(full_cols))).astype(
        np.float32
    )
    x_full[:, 3] = rng.uniform(0.4, 1.2, size=len(waveforms)).astype(np.float32)
    x_full[:, 4] = rng.uniform(0.4, 1.2, size=len(waveforms)).astype(np.float32)
    records = np.array(["101"] * len(beats_a) + ["201"] * len(beats_b), dtype=str)

    x_q80, cols_q80 = build_patient_feature_matrix(
        x_full, waveforms, records, full_cols, feature_mode="patient_rel_q80"
    )
    assert x_q80.shape == (len(waveforms), len(morph_cols) + len(TEMPLATE_FEATURE_NAMES) + 10)
    assert cols_q80 == (
        [f"{c}_rel" for c in morph_cols]
        + list(TEMPLATE_FEATURE_NAMES)
        + [f"{c}_q80" for c in RR_BASE_COLS]
    )
    assert np.isfinite(x_q80).all()

    x_mod = x_full.copy()
    w_mod = waveforms.copy()
    x_mod[records == "201"] += 40.0
    w_mod[records == "201"] *= -3.0
    x_q80_mod, _ = build_patient_feature_matrix(
        x_mod, w_mod, records, full_cols, feature_mode="patient_rel_q80"
    )
    assert np.array_equal(x_q80[records == "101"], x_q80_mod[records == "101"])


def test_compute_record_q80_rr_features_clean_and_mode():
    rng = np.random.default_rng(61)
    base_cols = list(RR_BASE_COLS)
    idx = {name: i for i, name in enumerate(base_cols)}

    # Bimodal rhythm: 70% regular short beats (~0.5s) + 30% slow pauses (~1.5s).
    n = 100
    pre = np.concatenate([rng.normal(0.5, 0.03, 70), rng.normal(1.5, 0.05, 30)])
    post = pre.copy()
    x = np.zeros((n, len(base_cols)), dtype=np.float32)
    x[:, idx["rr_pre"]] = pre
    x[:, idx["rr_post"]] = post
    x[:, idx["rr_local_mean"]] = rng.normal(0.75, 0.08, n)
    x[:, idx["rr_global_mean"]] = rng.normal(0.75, 0.02, n)
    x[:, idx["rr_ratio"]] = 1.0
    x[:, idx["rr_pre_norm_local"]] = pre / 0.75
    x[:, idx["rr_post_norm_local"]] = post / 0.75
    x[:, idx["rr_pre_norm_global"]] = pre / 0.75
    x[:, idx["rr_local_std"]] = rng.normal(0.6, 0.1, n)
    x[:, idx["rr_rmssd"]] = rng.normal(0.8, 0.15, n)

    out_c, out_cols = compute_record_q80_rr_features(
        x, base_cols, soft_log=True, self_center_bg=True
    )
    assert out_c.shape == (n, len(base_cols))
    assert out_cols == [f"{c}_q80" for c in base_cols]
    assert np.isfinite(out_c).all()

    # Background/variability cols are self-centered at 0.0 regardless of bimodal shift.
    for col in ("rr_local_mean", "rr_global_mean", "rr_local_std", "rr_rmssd"):
        assert abs(float(np.median(out_c[:, idx[col]]))) < 1e-4
    # Beat-level rr_pre still separates short beats strongly from slow pauses.
    assert float(np.median(out_c[:70, idx["rr_pre"]])) < -1.5
    assert float(np.median(out_c[70:, idx["rr_pre"]])) >= 0.0

    # Exact multiplicative RR-scale invariance.
    x_scaled = x.copy()
    for col in (
        "rr_pre",
        "rr_post",
        "rr_local_mean",
        "rr_global_mean",
        "rr_local_std",
        "rr_rmssd",
    ):
        x_scaled[:, idx[col]] *= 1.5
    out_scaled, _ = compute_record_q80_rr_features(
        x_scaled, base_cols, soft_log=True, self_center_bg=True
    )
    assert np.allclose(out_c, out_scaled, atol=1e-5)

    single, _ = compute_record_q80_rr_features(x[:1], base_cols, soft_log=True, self_center_bg=True)
    assert single.shape == (1, len(base_cols))
    assert np.isfinite(single).all()

    beats_a, _ = _synthetic_beats(length=60)
    beats_b, _ = _synthetic_beats(length=60)
    waveforms = np.concatenate([beats_a, beats_b], axis=0)
    morph_cols = ["m0", "m1", "m2"]
    full_cols = morph_cols + list(RR_BASE_COLS)
    x_full = rng.normal(loc=0.5, scale=0.3, size=(len(waveforms), len(full_cols))).astype(
        np.float32
    )
    x_full[:, 3] = rng.uniform(0.4, 1.2, size=len(waveforms)).astype(np.float32)
    x_full[:, 4] = rng.uniform(0.4, 1.2, size=len(waveforms)).astype(np.float32)
    records = np.array(["101"] * len(beats_a) + ["201"] * len(beats_b), dtype=str)

    x_m, cols_m = build_patient_feature_matrix(
        x_full, waveforms, records, full_cols, feature_mode="patient_rel_q80_clean"
    )
    assert x_m.shape == (len(waveforms), len(morph_cols) + len(TEMPLATE_FEATURE_NAMES) + 10)
    assert cols_m == (
        [f"{c}_rel" for c in morph_cols]
        + list(TEMPLATE_FEATURE_NAMES)
        + [f"{c}_q80" for c in RR_BASE_COLS]
    )
    x_mod = x_full.copy()
    w_mod = waveforms.copy()
    x_mod[records == "201"] += 40.0
    w_mod[records == "201"] *= -3.0
    x_m_mod, _ = build_patient_feature_matrix(
        x_mod, w_mod, records, full_cols, feature_mode="patient_rel_q80_clean"
    )
    assert np.array_equal(x_m[records == "101"], x_m_mod[records == "101"])


def test_build_patient_feature_matrix_empty_q80_clean():
    morph_cols = ["m0", "m1"]
    full_cols = morph_cols + list(RR_BASE_COLS)
    x_empty = np.empty((0, len(full_cols)), dtype=np.float32)
    w_empty = np.empty((0, 32), dtype=np.float32)
    r_empty = np.empty((0,), dtype=str)
    x_out, cols_out = build_patient_feature_matrix(
        x_empty, w_empty, r_empty, full_cols, feature_mode="patient_rel_q80_clean"
    )
    assert x_out.shape == (0, len(cols_out))
    assert len(cols_out) == len(morph_cols) + len(TEMPLATE_FEATURE_NAMES) + len(RR_BASE_COLS)

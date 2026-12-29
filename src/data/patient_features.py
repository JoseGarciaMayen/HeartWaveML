from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.fft import irfft, next_fast_len, rfft

CWT_FREQS_HZ: tuple[float, ...] = (
    5.0,
    7.0710678,
    10.0,
    14.1421356,
    20.0,
    28.2842712,
    40.0,
    56.5685425,
    80.0,
)
VALID_WAVE_MODES: tuple[str, ...] = ("raw", "raw_diff", "raw_cwt_diff")
VALID_PATIENT_FEATURE_MODES: tuple[str, ...] = (
    "patient_rel",
    "hybrid",
    "patient_rel_q80",
    "patient_rel_q80_clean",
)

RR_BASE_COLS: tuple[str, ...] = (
    "rr_pre",
    "rr_post",
    "rr_ratio",
    "rr_local_mean",
    "rr_global_mean",
    "rr_pre_norm_local",
    "rr_post_norm_local",
    "rr_pre_norm_global",
    "rr_local_std",
    "rr_rmssd",
)
RR_DURATION_COLS: tuple[str, ...] = ("rr_pre", "rr_post", "rr_local_mean", "rr_global_mean")
RR_BEAT_DURATION_COLS: tuple[str, ...] = ("rr_pre", "rr_post")
RR_BG_COLS: tuple[str, ...] = ("rr_local_mean", "rr_global_mean", "rr_local_std", "rr_rmssd")
RR_RATIO_COLS: tuple[str, ...] = (
    "rr_ratio",
    "rr_pre_norm_local",
    "rr_post_norm_local",
    "rr_pre_norm_global",
)
RR_VAR_COLS: tuple[str, ...] = ("rr_local_std", "rr_rmssd")

TEMPLATE_FEATURE_NAMES: tuple[str, ...] = (
    "tmpl_corr_full",
    "tmpl_l2_full",
    "tmpl_amp_ratio_full",
    "tmpl_corr_p",
    "tmpl_l2_p",
    "tmpl_amp_ratio_p",
    "tmpl_corr_qrs",
    "tmpl_l2_qrs",
    "tmpl_amp_ratio_qrs",
    "tmpl_corr_t",
    "tmpl_l2_t",
    "tmpl_amp_ratio_t",
    "tmpl_qrs_minus_p_corr",
    "tmpl_max_xcorr",
    "tmpl_peak_diff",
)


def _safe_pearson_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a0 = a - a.mean(axis=1, keepdims=True)
    b0 = b - b.mean()
    a_norm = np.linalg.norm(a0, axis=1)
    b_norm = float(np.linalg.norm(b0))
    if b_norm < 1e-8:
        return np.where(a_norm < 1e-8, 1.0, 0.0).astype(np.float32)
    denom = a_norm * b_norm
    corr = np.where(a_norm > 1e-8, (a0 * b0).sum(axis=1) / np.maximum(denom, 1e-8), 0.0)
    return np.clip(corr, -1.0, 1.0).astype(np.float32)


def compute_record_template_features(
    waveforms: np.ndarray,
    *,
    template: np.ndarray | None = None,
) -> np.ndarray:
    """Compute matched-filter similarity features against the record median or custom template."""
    w = np.asarray(waveforms, dtype=np.float32)
    if w.ndim != 2 or w.shape[0] < 1 or w.shape[1] < 10:
        raise ValueError(f"Expected 2D waveforms with n >= 1 and L >= 10, got shape {w.shape}.")

    length = w.shape[1]
    w_zm = w - w.mean(axis=1, keepdims=True)
    if template is None:
        tmpl = np.median(w_zm, axis=0)
    else:
        t_arr = np.asarray(template, dtype=np.float32)
        if t_arr.ndim != 1 or t_arr.shape[0] != length:
            raise ValueError(f"Expected 1D template shape ({length},), got {t_arr.shape}.")
        tmpl = t_arr - t_arr.mean()

    p_end = max(2, int(round(length * 65 / 187)))
    qrs_end = max(p_end + 2, min(length - 2, int(round(length * 122 / 187))))
    regions = [(0, length), (0, p_end), (p_end, qrs_end), (qrs_end, length)]

    cols: list[np.ndarray] = []
    corr_full: np.ndarray | None = None
    corr_p: np.ndarray | None = None
    corr_qrs: np.ndarray | None = None

    for idx, (start, end) in enumerate(regions):
        seg = w_zm[:, start:end]
        t_seg = tmpl[start:end]
        corr = _safe_pearson_corr(seg, t_seg)
        t_l2 = float(np.linalg.norm(t_seg)) + 1e-6
        l2 = np.clip(np.log1p(np.linalg.norm(seg - t_seg, axis=1) / t_l2), 0.0, 10.0).astype(
            np.float32
        )
        amp_ratio = np.clip(
            np.log((np.std(seg, axis=1) + 1e-6) / (float(np.std(t_seg)) + 1e-6)),
            -5.0,
            5.0,
        ).astype(np.float32)
        cols.extend([corr, l2, amp_ratio])
        if idx == 0:
            corr_full = corr
        elif idx == 1:
            corr_p = corr
        elif idx == 2:
            corr_qrs = corr

    assert corr_full is not None and corr_p is not None and corr_qrs is not None
    qrs_minus_p_corr = (corr_qrs - corr_p).astype(np.float32)

    max_xcorr = corr_full.copy()
    for shift in (-4, -2, 2, 4):
        if abs(shift) < length // 4:
            if shift > 0:
                c = _safe_pearson_corr(w_zm[:, shift:], tmpl[:-shift])
            else:
                s = -shift
                c = _safe_pearson_corr(w_zm[:, :-s], tmpl[s:])
            max_xcorr = np.maximum(max_xcorr, c)

    center = length // 2
    peak_diff = np.clip(
        (w_zm[:, center] - tmpl[center]) / (float(np.std(tmpl)) + 1e-6),
        -10.0,
        10.0,
    ).astype(np.float32)

    cols.extend([qrs_minus_p_corr, max_xcorr, peak_diff])
    return np.column_stack(cols).astype(np.float32, copy=False)


def compute_record_relative_features(
    X_base: np.ndarray,
    *,
    center: np.ndarray | None = None,
) -> np.ndarray:
    """Robustly normalize features within a single patient record using median and MAD."""
    x = np.asarray(X_base, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] < 1:
        raise ValueError(f"Expected 2D array with n >= 1, got shape {x.shape}.")

    med = np.median(x, axis=0, keepdims=True)
    mad = np.median(np.abs(x - med), axis=0, keepdims=True)
    std = np.std(x, axis=0, keepdims=True)
    scale = np.where(mad > 1e-6, 1.4826 * mad, np.where(std > 1e-6, std, 1.0))

    if center is None:
        ref = med
    else:
        c_arr = np.asarray(center, dtype=np.float32)
        if c_arr.ndim == 1 and c_arr.shape[0] == x.shape[1]:
            ref = c_arr[None, :]
        elif c_arr.ndim == 2 and c_arr.shape == (1, x.shape[1]):
            ref = c_arr
        else:
            raise ValueError(
                f"Expected center shape ({x.shape[1]},) or (1, {x.shape[1]}), got {c_arr.shape}."
            )
    return np.clip((x - ref) / scale, -10.0, 10.0).astype(np.float32)


def compute_record_q80_rr_features(
    X_base: np.ndarray,
    base_cols: list[str],
    *,
    soft_log: bool = False,
    self_center_bg: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Scale RR features by record MAD using Q80 and 1.0 anchors instead of Q50."""
    x = np.asarray(X_base, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] < 1:
        raise ValueError(f"Expected 2D array with n >= 1, got shape {x.shape}.")
    if x.shape[1] != len(base_cols):
        raise ValueError(f"Expected {len(base_cols)} base columns, got {x.shape[1]}.")

    idx = {name: i for i, name in enumerate(base_cols)}
    if "rr_pre" not in idx:
        raise ValueError("Q80 RR features require 'rr_pre' in base_cols.")

    rr_set = set(RR_BASE_COLS)
    rr_cols = [c for c in base_cols if c in rr_set]
    pre = x[:, idx["rr_pre"]].astype(np.float64)
    med_pre = float(np.median(pre))
    mad_pre = float(np.median(np.abs(pre - med_pre)))
    std_pre = float(np.std(pre))
    scale_pre = 1.4826 * mad_pre if mad_pre > 1e-6 else (std_pre if std_pre > 1e-6 else 1.0)
    q80_pre = float(np.quantile(pre, 0.80))

    dur_set = set(RR_BEAT_DURATION_COLS if self_center_bg else RR_DURATION_COLS)
    ratio_set = set(RR_RATIO_COLS)
    bg_set = set(RR_BG_COLS)
    out_cols: list[np.ndarray] = []
    for col in rr_cols:
        vals = x[:, idx[col]].astype(np.float64)
        if self_center_bg and col in bg_set:
            med_c = float(np.median(vals))
            mad_c = float(np.median(np.abs(vals - med_c)))
            std_c = float(np.std(vals))
            scale_c = 1.4826 * mad_c if mad_c > 1e-6 else (std_c if std_c > 1e-6 else 1.0)
            z = (vals - med_c) / scale_c
            if soft_log:
                out_cols.append(np.clip(np.sign(z) * np.log1p(np.abs(z)), -5.0, 5.0))
            else:
                out_cols.append(np.clip(z, -10.0, 10.0))
        elif col in dur_set:
            z = (vals - q80_pre) / scale_pre
            if soft_log:
                out_cols.append(np.clip(np.sign(z) * np.log1p(np.abs(z)), -5.0, 5.0))
            else:
                out_cols.append(np.clip(z, -10.0, 10.0))
        elif col in ratio_set:
            med_c = float(np.median(vals))
            mad_c = float(np.median(np.abs(vals - med_c)))
            std_c = float(np.std(vals))
            scale_c = 1.4826 * mad_c if mad_c > 1e-6 else (std_c if std_c > 1e-6 else 1.0)
            z = (vals - 1.0) / scale_c
            if soft_log:
                out_cols.append(np.clip(np.sign(z) * np.log1p(np.abs(z)), -5.0, 5.0))
            else:
                out_cols.append(np.clip(z, -10.0, 10.0))
        else:
            if soft_log:
                out_cols.append(np.clip(np.log1p(np.maximum(vals, 0.0) / scale_pre), 0.0, 5.0))
            else:
                out_cols.append(np.clip(vals / scale_pre, 0.0, 10.0))

    return np.column_stack(out_cols).astype(np.float32, copy=False), [f"{c}_q80" for c in rr_cols]


def build_patient_feature_matrix(
    X_base: np.ndarray,
    waveforms: np.ndarray,
    records: np.ndarray,
    base_cols: list[str],
    *,
    feature_mode: str = "patient_rel",
) -> tuple[np.ndarray, list[str]]:
    """Build patient-normalized feature matrices with zero cross-record leakage."""
    if feature_mode not in VALID_PATIENT_FEATURE_MODES:
        expected = ", ".join(VALID_PATIENT_FEATURE_MODES)
        raise ValueError(f"Unknown feature_mode '{feature_mode}'. Expected one of: {expected}.")

    x_arr = np.asarray(X_base, dtype=np.float32)
    w_arr = np.asarray(waveforms, dtype=np.float32)
    rec_arr = np.asarray(records, dtype=str)

    if not (len(x_arr) == len(w_arr) == len(rec_arr)):
        raise ValueError(
            f"Mismatched row counts: X_base={len(x_arr)}, waveforms={len(w_arr)}, "
            f"records={len(rec_arr)}."
        )
    if x_arr.shape[1] != len(base_cols):
        raise ValueError(f"Expected {len(base_cols)} base columns, got {x_arr.shape[1]}.")

    if feature_mode in {"patient_rel", "hybrid"}:
        x_rel = np.empty_like(x_arr, dtype=np.float32)
        x_tmpl = np.empty((len(x_arr), len(TEMPLATE_FEATURE_NAMES)), dtype=np.float32)

        for rec in pd.unique(rec_arr):
            pos = np.flatnonzero(rec_arr == rec)
            x_rel[pos] = compute_record_relative_features(x_arr[pos])
            x_tmpl[pos] = compute_record_template_features(w_arr[pos])

        rel_cols = [f"{c}_rel" for c in base_cols]
        if feature_mode == "patient_rel":
            return (
                np.concatenate([x_rel, x_tmpl], axis=1),
                rel_cols + list(TEMPLATE_FEATURE_NAMES),
            )
        return (
            np.concatenate([x_arr, x_rel, x_tmpl], axis=1),
            list(base_cols) + rel_cols + list(TEMPLATE_FEATURE_NAMES),
        )

    if "rr_pre" not in base_cols:
        raise ValueError(f"feature_mode '{feature_mode}' requires 'rr_pre' in base_cols.")
    use_clean = feature_mode == "patient_rel_q80_clean"
    rr_set = set(RR_BASE_COLS)
    morph_indices = [i for i, c in enumerate(base_cols) if c not in rr_set]
    morph_cols = [base_cols[i] for i in morph_indices]
    rr_cols_present = [c for c in base_cols if c in rr_set]
    x_morph_out = np.empty((len(x_arr), len(morph_indices)), dtype=np.float32)
    x_tmpl_out = np.empty((len(x_arr), len(TEMPLATE_FEATURE_NAMES)), dtype=np.float32)
    x_rr_out = np.empty((len(x_arr), len(rr_cols_present)), dtype=np.float32)
    rr_q80_cols: list[str] = []
    for rec in pd.unique(rec_arr):
        pos = np.flatnonzero(rec_arr == rec)
        x_rec = x_arr[pos]
        w_rec = w_arr[pos]
        x_morph_out[pos] = compute_record_relative_features(x_rec[:, morph_indices])
        x_tmpl_out[pos] = compute_record_template_features(w_rec)
        x_rr_out[pos], rr_q80_cols = compute_record_q80_rr_features(
            x_rec, base_cols, soft_log=use_clean, self_center_bg=use_clean
        )
    out_cols = [f"{c}_rel" for c in morph_cols] + list(TEMPLATE_FEATURE_NAMES) + rr_q80_cols
    return np.concatenate([x_morph_out, x_tmpl_out, x_rr_out], axis=1), out_cols


def _record_channel_scale(arr: np.ndarray) -> float:
    beat_stds = np.std(arr, axis=1)
    med_std = float(np.median(beat_stds))
    if med_std > 1e-6:
        return med_std
    global_std = float(np.std(arr))
    return global_std if global_std > 1e-6 else 1.0


def compute_record_cwt_waveforms(
    waveforms: np.ndarray,
    *,
    freqs_hz: tuple[float, ...] = CWT_FREQS_HZ,
    fs: float = 360.0,
) -> np.ndarray:
    """Compute zero-phase multiscale Mexican-Hat (Ricker) CWT channels: (n, len(freqs_hz), L)."""
    w = np.asarray(waveforms, dtype=np.float32)
    if w.ndim != 2 or w.shape[0] < 1 or w.shape[1] < 10:
        raise ValueError(f"Expected 2D waveforms with n >= 1 and L >= 10, got shape {w.shape}.")
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}.")
    if len(freqs_hz) == 0:
        raise ValueError("freqs_hz must not be empty.")

    n, length = w.shape
    fc = float(np.sqrt(2.0) / (2.0 * np.pi))
    scales = [fc * float(fs) / float(f) for f in freqs_hz]
    halves = [max(1, min(int(np.ceil(4.0 * a)), length - 1)) for a in scales]
    pad = max(halves)

    w_pad = np.pad(w, ((0, 0), (pad, pad)), mode="reflect").astype(np.float32, copy=False)
    n_fft = next_fast_len(length + 4 * pad)
    w_fft = rfft(w_pad, n=n_fft, axis=1)

    out = np.empty((n, len(scales), length), dtype=np.float32)
    for idx, (a, half) in enumerate(zip(scales, halves, strict=True)):
        u = np.arange(-half, half + 1, dtype=np.float64) / a
        k = (1.0 - u * u) * np.exp(-0.5 * u * u)
        k = k - k.mean()
        norm = float(np.linalg.norm(k))
        if norm > 1e-12:
            k = k / norm
        k_fft = rfft(k.astype(np.float32), n=n_fft)
        conv = irfft(w_fft * k_fft[None, :], n=n_fft, axis=1)
        start = pad + half
        band = conv[:, start : start + length].astype(np.float32, copy=False)
        scale = _record_channel_scale(band)
        out[:, idx, :] = np.clip(band / scale, -10.0, 10.0)
    return out


def compute_record_normalized_waveforms(
    waveforms: np.ndarray,
    *,
    wave_mode: str = "raw",
    fs: float = 360.0,
    template: np.ndarray | None = None,
) -> np.ndarray:
    """Build patient-normalized waveform channels for a single record: (n, C, L)."""
    if wave_mode not in VALID_WAVE_MODES:
        expected = ", ".join(VALID_WAVE_MODES)
        raise ValueError(f"Unknown wave_mode '{wave_mode}'. Expected one of: {expected}.")

    w = np.asarray(waveforms, dtype=np.float32)
    if w.ndim != 2 or w.shape[0] < 1 or w.shape[1] < 10:
        raise ValueError(f"Expected 2D waveforms with n >= 1 and L >= 10, got shape {w.shape}.")

    w_zm = w - w.mean(axis=1, keepdims=True)
    rec_scale = _record_channel_scale(w_zm)
    w_norm = np.clip(w_zm / rec_scale, -10.0, 10.0).astype(np.float32)
    if template is None:
        tmpl = np.median(w_norm, axis=0, keepdims=True)
    else:
        t_arr = np.asarray(template, dtype=np.float32)
        if t_arr.ndim == 1 and t_arr.shape[0] == w.shape[1]:
            tmpl = t_arr[None, :]
        elif t_arr.ndim == 2 and t_arr.shape == (1, w.shape[1]):
            tmpl = t_arr
        else:
            raise ValueError(
                f"Expected template shape ({w.shape[1]},) or (1, {w.shape[1]}), got {t_arr.shape}."
            )
    w_diff = np.clip(w_norm - tmpl, -10.0, 10.0).astype(np.float32)
    if wave_mode == "raw":
        return np.stack([w_norm, w_diff], axis=1).astype(np.float32, copy=False)

    d1 = np.gradient(w_norm, axis=1).astype(np.float32)
    d1_norm = np.clip(d1 / _record_channel_scale(d1), -10.0, 10.0).astype(np.float32)
    base = np.stack([w_norm, w_diff, d1_norm], axis=1).astype(np.float32, copy=False)
    if wave_mode == "raw_diff":
        return base

    cwt = compute_record_cwt_waveforms(w_norm, fs=fs)
    return np.concatenate([base, cwt], axis=1).astype(np.float32, copy=False)


def build_patient_waveforms(
    waveforms: np.ndarray,
    records: np.ndarray,
    *,
    wave_mode: str = "raw",
    fs: float = 360.0,
) -> np.ndarray:
    """Compute patient-normalized waveform channels independently per record."""
    if wave_mode not in VALID_WAVE_MODES:
        expected = ", ".join(VALID_WAVE_MODES)
        raise ValueError(f"Unknown wave_mode '{wave_mode}'. Expected one of: {expected}.")

    w_arr = np.asarray(waveforms, dtype=np.float32)
    rec_arr = np.asarray(records, dtype=str)
    if w_arr.ndim != 2 or w_arr.shape[0] < 1 or w_arr.shape[1] < 10:
        raise ValueError(f"Expected 2D waveforms with n >= 1 and L >= 10, got shape {w_arr.shape}.")
    if len(w_arr) != len(rec_arr):
        raise ValueError(f"Mismatched row counts: waveforms={len(w_arr)}, records={len(rec_arr)}.")

    channel_counts = {"raw": 2, "raw_diff": 3, "raw_cwt_diff": 3 + len(CWT_FREQS_HZ)}
    out = np.empty((len(w_arr), channel_counts[wave_mode], w_arr.shape[1]), dtype=np.float32)
    for rec in pd.unique(rec_arr):
        pos = np.flatnonzero(rec_arr == rec)
        out[pos] = compute_record_normalized_waveforms(w_arr[pos], wave_mode=wave_mode, fs=fs)
    return out

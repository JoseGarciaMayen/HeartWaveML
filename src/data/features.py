import os

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew

_trapezoid = getattr(np, "trapezoid", np.trapz)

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


def extract_features_from_beat(beat_signal, fs=360):
    """
    Extracts features from a single heartbeat signal.
    """
    features = {}
    x = np.asarray(beat_signal, dtype=np.float64)
    length = len(x)
    if length < 10 or np.all(x == 0):
        return features

    abs_x = np.abs(x)
    sq = x * x
    mean = np.mean(x)
    var = np.var(x)
    std = np.sqrt(var)
    median = np.median(x)
    max_val = np.max(x)
    min_val = np.min(x)
    ptp = max_val - min_val
    power = np.mean(sq)
    peaks, _ = find_peaks(x, height=max_val * 0.1, distance=int(0.05 * fs))
    total_area = _trapezoid(abs_x)

    features["mean"] = mean
    features["std"] = std
    features["var"] = var
    features["median"] = median
    features["mad"] = np.median(np.abs(x - median))
    if ptp > 0.0:
        features["skewness"] = skew(x)
        features["kurtosis"] = kurtosis(x)
    else:
        features["skewness"] = 0.0
        features["kurtosis"] = 0.0
    features["max_val"] = max_val
    features["min_val"] = min_val
    features["range"] = ptp
    features["peak_to_peak"] = ptp
    features["energy"] = np.sum(sq)
    features["power"] = power
    features["rms"] = np.sqrt(power)
    features["zero_crossings"] = int(np.sum(np.diff(np.signbit(x))))
    features["mean_crossings"] = int(np.sum(np.diff(np.signbit(x - mean))))
    features["r_peak_std_ratio"] = max_val / (std + 1e-6)
    features["num_peaks"] = len(peaks)
    features["r_peak_amplitude"] = max_val
    features["r_peak_position"] = np.argmax(x) / length
    features["total_area"] = total_area

    n_segments = 5
    segment_length = length // n_segments

    for i in range(n_segments):
        start_idx = i * segment_length
        end_idx = (i + 1) * segment_length if i < n_segments - 1 else length
        segment = x[start_idx:end_idx]

        features[f"segment_{i}_mean"] = np.mean(segment)
        features[f"segment_{i}_std"] = np.std(segment)
        features[f"segment_{i}_area"] = _trapezoid(abs_x[start_idx:end_idx])

    return features


def _count_peaks_batch(wv: np.ndarray, heights: np.ndarray, distance: int) -> np.ndarray:
    """Vectorized peak counting matching scipy.signal.find_peaks(height=..., distance=...)."""
    n_rows, length = wv.shape
    if n_rows == 0 or length < 3:
        return np.zeros(n_rows, dtype=np.float64)

    mid = wv[:, 1:-1]
    left = wv[:, :-2]
    right = wv[:, 2:]
    above_h = mid >= heights[:, None]
    strict = (mid > left) & (mid > right) & above_h
    has_flat = np.any((mid > left) & (mid == right) & above_h, axis=1)

    counts = strict.sum(axis=1).astype(np.float64)
    if np.any(has_flat):
        for i in np.flatnonzero(has_flat):
            counts[i] = float(len(find_peaks(wv[i], height=heights[i], distance=distance)[0]))

    if distance > 1:
        need_dist = (~has_flat) & (counts >= 2)
        for i in np.flatnonzero(need_dist):
            pos = np.flatnonzero(strict[i]) + 1
            if np.all(np.diff(pos) >= distance):
                continue
            order = np.argsort(wv[i, pos], kind="mergesort")
            keep = np.ones(len(pos), dtype=bool)
            for k in range(len(order) - 1, -1, -1):
                idx = order[k]
                if not keep[idx]:
                    continue
                p_cur = pos[idx]
                for j in range(idx - 1, -1, -1):
                    if p_cur - pos[j] < distance:
                        keep[j] = False
                    else:
                        break
                for j in range(idx + 1, len(pos)):
                    if pos[j] - p_cur < distance:
                        keep[j] = False
                    else:
                        break
            counts[i] = float(np.count_nonzero(keep))
    return counts


def extract_features_from_beats(waveforms: np.ndarray, fs: int = 360) -> np.ndarray:
    """Vectorized extraction of the 36 morphological features for (N, L) waveforms."""
    w = np.asarray(waveforms, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D waveforms array (N, L), got shape {w.shape}.")

    n_beats, length = w.shape
    out = np.zeros((n_beats, len(MORPH_FEATURE_COLS)), dtype=np.float64)
    if n_beats == 0 or length < 10:
        return out

    valid = ~np.all(w == 0, axis=1)
    if not np.any(valid):
        return out

    wv = w[valid]
    n_valid = wv.shape[0]
    abs_wv = np.abs(wv)
    sq = wv * wv
    mean = np.mean(wv, axis=1)
    var = np.var(wv, axis=1)
    std = np.sqrt(var)
    median = np.median(wv, axis=1)
    mad = np.median(np.abs(wv - median[:, None]), axis=1)
    max_val = np.max(wv, axis=1)
    min_val = np.min(wv, axis=1)
    ptp = max_val - min_val
    energy = np.sum(sq, axis=1)
    power = np.mean(sq, axis=1)
    rms = np.sqrt(power)
    zero_crossings = np.sum(np.diff(np.signbit(wv), axis=1), axis=1)
    mean_crossings = np.sum(np.diff(np.signbit(wv - mean[:, None]), axis=1), axis=1)
    r_peak_std_ratio = max_val / (std + 1e-6)
    r_peak_position = np.argmax(wv, axis=1) / length
    total_area = _trapezoid(abs_wv, axis=1)

    skew_vals = np.zeros(n_valid, dtype=np.float64)
    kurt_vals = np.zeros(n_valid, dtype=np.float64)
    non_const = (ptp > 0.0) & (var > 1e-28)
    if np.any(non_const):
        d = wv[non_const] - mean[non_const, None]
        d2 = d * d
        m2 = var[non_const]
        m3 = np.mean(d2 * d, axis=1)
        m4 = np.mean(d2 * d2, axis=1)
        skew_vals[non_const] = np.nan_to_num(
            m3 / (m2 * np.sqrt(m2)), nan=0.0, posinf=0.0, neginf=0.0
        )
        kurt_vals[non_const] = np.nan_to_num(m4 / (m2 * m2) - 3.0, nan=0.0, posinf=0.0, neginf=0.0)

    peak_distance = int(0.05 * fs)
    num_peaks = _count_peaks_batch(wv, max_val * 0.1, peak_distance)

    out[valid, 0] = mean
    out[valid, 1] = std
    out[valid, 2] = var
    out[valid, 3] = median
    out[valid, 4] = mad
    out[valid, 5] = skew_vals
    out[valid, 6] = kurt_vals
    out[valid, 7] = max_val
    out[valid, 8] = min_val
    out[valid, 9] = ptp
    out[valid, 10] = ptp
    out[valid, 11] = energy
    out[valid, 12] = power
    out[valid, 13] = rms
    out[valid, 14] = zero_crossings
    out[valid, 15] = mean_crossings
    out[valid, 16] = r_peak_std_ratio
    out[valid, 17] = num_peaks
    out[valid, 18] = max_val
    out[valid, 19] = r_peak_position
    out[valid, 20] = total_area

    n_segments = 5
    segment_length = length // n_segments
    base = 21
    for i in range(n_segments):
        start_idx = i * segment_length
        end_idx = (i + 1) * segment_length if i < n_segments - 1 else length
        segment = wv[:, start_idx:end_idx]
        col = base + 3 * i
        out[valid, col] = np.mean(segment, axis=1)
        out[valid, col + 1] = np.std(segment, axis=1)
        out[valid, col + 2] = _trapezoid(abs_wv[:, start_idx:end_idx], axis=1)

    return out


_RR_COLS = [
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
]


def compute_rr_features_record(centers: np.ndarray, fs: float = 360.0) -> np.ndarray:
    """Compute 10 HRV-based RR features for a single ordered record using pure NumPy."""
    c_arr = np.asarray(centers, dtype=np.float64)
    n = len(c_arr)
    out = np.zeros((n, len(_RR_COLS)), dtype=np.float64)
    if n == 0:
        return out

    pre = np.empty(n, dtype=np.float64)
    post = np.empty(n, dtype=np.float64)
    if n > 1:
        intervals = (c_arr[1:] - c_arr[:-1]) / float(fs)
        pre[1:] = intervals
        post[:-1] = intervals
        pre[0] = pre[1]
        post[-1] = post[-2]
    else:
        pre[0] = 0.0
        post[0] = 0.0

    ratio = pre / (post + 1e-6)
    cs = np.cumsum(pre)
    global_mean = cs / np.arange(1, n + 1, dtype=np.float64)

    local_mean = np.empty(n, dtype=np.float64)
    k = min(n, 10)
    local_mean[:k] = cs[:k] / np.arange(1, k + 1, dtype=np.float64)
    if n > 10:
        local_mean[10:] = (cs[10:] - cs[:-10]) / 10.0

    local_std = np.zeros(n, dtype=np.float64)
    for i in range(1, min(n, 9)):
        local_std[i] = float(np.std(pre[: i + 1], ddof=1))
    if n >= 10:
        win10 = np.lib.stride_tricks.sliding_window_view(pre, 10)
        local_std[9:] = np.std(win10, axis=1, ddof=1)

    rmssd = np.zeros(n, dtype=np.float64)
    if n > 1:
        diff_sq = np.diff(pre) ** 2
        ds_cs = np.cumsum(diff_sq)
        rmssd_var = np.zeros(n, dtype=np.float64)
        for i in range(1, min(n, 5)):
            rmssd_var[i] = ds_cs[i - 1] / float(i)
        if n >= 6:
            rmssd_var[5] = ds_cs[4] / 5.0
        if n >= 7:
            rmssd_var[6:] = (ds_cs[5:] - ds_cs[:-5]) / 5.0
        rmssd = np.sqrt(np.maximum(rmssd_var, 0.0))

    out[:, 0] = pre
    out[:, 1] = post
    out[:, 2] = ratio
    out[:, 3] = local_mean
    out[:, 4] = global_mean
    out[:, 5] = pre / (local_mean + 1e-6)
    out[:, 6] = post / (local_mean + 1e-6)
    out[:, 7] = pre / (global_mean + 1e-6)
    out[:, 8] = local_std
    out[:, 9] = rmssd
    return out


def _compute_rr_features(df):
    """
    Computes 10 HRV-based RR interval features from beat_center positions
    grouped by record.
    """
    out = np.zeros((len(df), len(_RR_COLS)), dtype=np.float64)
    centers_all = df["beat_center"].to_numpy()

    for pos in df.groupby("record", sort=False).indices.values():
        out[pos] = compute_rr_features_record(centers_all[pos])

    return pd.DataFrame(out, index=df.index, columns=_RR_COLS)


def extract_features_from_dataframe():
    """
    Extracts features from a DataFrame of heartbeat signals.
    """
    df = pd.read_csv("data/interim/mitbih_combined_records.csv")
    signal_cols = [c for c in df.columns if c.startswith("sample_")]

    print("Extracting features from dataset...")
    waveforms = df[signal_cols].to_numpy(dtype=np.float64)
    features = pd.DataFrame(
        extract_features_from_beats(waveforms), columns=list(MORPH_FEATURE_COLS)
    )

    if "beat_center" in df.columns:
        rr = _compute_rr_features(df)
        features = pd.concat([features, rr.reset_index(drop=True)], axis=1)

    print("Features shape:", features.shape)

    X_concat = pd.concat(
        [
            df[signal_cols].reset_index(drop=True),
            features,
            df[["class", "record"]].reset_index(drop=True),
        ],
        axis=1,
    )

    os.makedirs("data/interim", exist_ok=True)
    X_concat.to_csv("data/interim/mitbih_features.csv", index=False)

    feat_only = features.copy()
    feat_only["class"] = df["class"].reset_index(drop=True)
    feat_only["record"] = df["record"].reset_index(drop=True)
    feat_only.to_csv("data/interim/mitbih_features_only.csv", index=False)

    print("Saved in the following archives:")
    print(" - data/interim/mitbih_features.csv")
    print(" - data/interim/mitbih_features_only.csv")

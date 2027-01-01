from __future__ import annotations

import json

import numpy as np
import torch
import wfdb

from src.models.engine import save_checkpoint
from src.models.factory import build_model
from src.training.eval_incart import (
    compute_3class_metrics,
    evaluate_incart_records,
    extract_aami_beats_360,
    load_pt_ensemble,
    pick_lead,
)


def _make_synthetic_ecg(n_samples: int, r_peaks: list[int], fs: int = 257) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / float(fs)
    sig = 0.02 * np.sin(2.0 * np.pi * 0.25 * t)
    for idx, rp in enumerate(r_peaks):
        width = 4.0
        amp = 1.2 if idx % 5 != 3 else -0.9
        sig += amp * np.exp(-0.5 * ((np.arange(n_samples) - rp) / width) ** 2)
    return sig.astype(np.float64)


def _write_synthetic_record(
    tmp_path,
    name: str,
    sig_names: list[str],
    p_signal: np.ndarray,
    r_peaks: list[int],
    symbols: list[str],
    fs: int = 257,
):
    wfdb.wrsamp(
        record_name=name,
        fs=fs,
        units=["mV"] * len(sig_names),
        sig_name=sig_names,
        p_signal=p_signal,
        write_dir=str(tmp_path),
    )
    wfdb.wrann(
        record_name=name,
        extension="atr",
        sample=np.asarray(r_peaks, dtype=np.int64),
        symbol=symbols,
        write_dir=str(tmp_path),
    )
    return tmp_path / name


def test_pick_lead_prefers_lead_ii_and_falls_back():
    assert pick_lead(["I", "V1", "II", "V5"]) == (2, "II")
    assert pick_lead(["V1", "MLII"]) == (1, "MLII")
    assert pick_lead(["V4", "V5"]) == (0, "V4")


def test_extract_aami_beats_360_resamples_filters_non_beats_and_flags_paced():
    fs = 257
    r_peaks = [10, 200, 420, 640, 860, 1080, 1300, 1520, 1740, 1960, 2295]
    symbols = ["N", "N", "A", "V", "F", "/", "~", "|", "x", "+", "N"]
    n_samples = 2300
    sig = _make_synthetic_ecg(n_samples, r_peaks, fs=fs)
    sig[425] = np.nan

    extracted = extract_aami_beats_360(sig, float(fs), np.asarray(r_peaks), symbols, window_len=187)
    assert extracted is not None
    waveforms, centers, y_all, info = extracted

    # Out-of-bounds first (10) and last (2295) beats and non-beat symbols (~, |, x, +) are dropped.
    assert waveforms.shape == (5, 187)
    assert centers.shape == (5,)
    assert np.isfinite(waveforms).all()
    assert y_all.tolist() == [0, 1, 2, 3, 4]
    assert info["paced_beats"] == 1
    assert info["is_paced_rec"] is False

    paced_symbols = ["/", "f", "/", "N"]
    paced_peaks = [250, 500, 750, 1000]
    paced_sig = _make_synthetic_ecg(1400, paced_peaks, fs=fs)
    paced_ext = extract_aami_beats_360(paced_sig, float(fs), np.asarray(paced_peaks), paced_symbols)
    assert paced_ext is not None
    assert paced_ext[3]["is_paced_rec"] is True


def test_compute_3class_metrics_exact_values_and_n_to_v_fp():
    # Ground truth: 3 N, 1 S, 2 V. Preds flip one N->V and one S->N.
    y_true = np.array([0, 0, 0, 1, 2, 2], dtype=np.int64)
    probs = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.8, 0.1, 0.1],
            [0.1, 0.1, 0.8],
            [0.7, 0.2, 0.1],
            [0.05, 0.05, 0.9],
            [0.05, 0.1, 0.85],
        ],
        dtype=np.float32,
    )
    res = compute_3class_metrics(y_true, probs)
    assert res["n_beats"] == 6
    assert np.isclose(res["accuracy"], 4.0 / 6.0)
    assert res["n_to_v_fp"] == 1
    assert res["confusion_matrix"] == [[2, 0, 1], [1, 0, 0], [0, 0, 2]]
    assert np.isclose(res["per_class"]["N"]["f1"], 2.0 * (2 / 3) * (2 / 3) / (4 / 3))
    assert np.isclose(res["per_class"]["S"]["f1"], 0.0)
    assert np.isclose(res["per_class"]["V"]["f1"], 0.8)
    assert np.isclose(res["macro_f1"], (2 / 3 + 0.0 + 0.8) / 3.0)
    assert res["per_class"]["V"]["ap"] is not None


class _DummyOnnxRunner:
    def predict_arrays(self, x_wave: np.ndarray, x_tab: np.ndarray, *, stride: int = 1):
        assert stride == 15
        n = len(x_wave)
        logits = np.zeros((n, 3), dtype=np.float32)
        logits[:, 0] = 2.0
        return logits, {"neural_ms": 0.1}


def test_evaluate_incart_records_end_to_end_synthetic(tmp_path):
    fs = 257
    peaks_ok = [250 + i * 210 for i in range(12)]
    syms_ok = ["N", "N", "N", "A", "V", "N", "F", "F", "Q", "N", "V", "N"]
    s_v1 = _make_synthetic_ecg(3200, peaks_ok, fs=fs)
    s_ii = 1.5 * s_v1
    rec_ok = _write_synthetic_record(
        tmp_path,
        "I01",
        ["V1", "II"],
        np.column_stack([s_v1, s_ii]),
        peaks_ok,
        syms_ok,
        fs=fs,
    )

    peaks_paced = [250 + i * 210 for i in range(6)]
    syms_paced = ["/", "/", "f", "/", "N", "V"]
    sp = _make_synthetic_ecg(1800, peaks_paced, fs=fs)
    rec_paced = _write_synthetic_record(
        tmp_path,
        "I02",
        ["II"],
        sp[:, None],
        peaks_paced,
        syms_paced,
        fs=fs,
    )

    cfg = {
        "n_tab": 61,
        "in_channels": 2,
        "wave_channels": [8, 8, 8, 8],
        "wave_depthwise": True,
        "wave_dim": 8,
        "tab_dim": 8,
        "temporal_type": "transformer",
        "temporal_blocks": 1,
        "num_heads": 4,
        "ff_dim": 16,
        "head_units": 8,
        "dropout": 0.0,
        "max_len": 11,
        "num_classes": 3,
    }
    model = build_model("wave_seq", cfg)
    model_dir = tmp_path / "teacher"
    save_checkpoint(
        model_dir / "folds" / "fold_0.pt",
        model,
        model_type="wave_seq",
        config=cfg,
        best_f1_macro=0.5,
        epoch=1,
        extra={
            "window": 11,
            "scaler_mean": [0.0] * 61,
            "scaler_scale": [1.0] * 61,
        },
    )

    ensemble = load_pt_ensemble(model_dir, torch.device("cpu"))
    report = evaluate_incart_records(
        [rec_ok, rec_paced],
        {"teacher": ensemble, "trf_med": _DummyOnnxRunner()},
        torch.device("cpu"),
        teacher_stride=1,
        student_stride=15,
        verbose=False,
    )

    assert report["n_records_evaluated"] == 1
    assert report["paced_records_excluded"] == ["I02"]
    assert report["lead_counts"] == {"II": 2}
    assert report["counts_aami5"] == {"N": 6, "S": 1, "V": 2, "F": 2, "Q": 1}

    # Q (1 beat) excluded from both; F (2 beats) excluded only in F_dropped.
    assert report["metrics"]["teacher"]["F_to_V"]["n_beats"] == 11
    assert report["metrics"]["teacher"]["F_dropped"]["n_beats"] == 9
    assert report["metrics"]["trf_med"]["F_to_V"]["n_beats"] == 11
    assert report["metrics"]["trf_med"]["F_dropped"]["n_beats"] == 9

    encoded = json.dumps(report)
    assert '"I02"' in encoded

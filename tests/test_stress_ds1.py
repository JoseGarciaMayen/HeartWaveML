from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.patient_features import (
    RR_BASE_COLS,
    build_patient_feature_matrix,
    build_patient_waveforms,
)
from src.data.splitter import DS1_RECORDS
from src.models.engine import save_checkpoint
from src.models.factory import build_model
from src.training.cv_wave_seq import run_wave_sequence_cv
from src.training.stress_ds1 import (
    build_majority_s_strips,
    build_s_ref_features_and_waveforms,
    evaluate_stress_ds1,
)


def _write_synthetic_ds1_csv(path, n_morph: int = 3, sig_len: int = 32) -> None:
    rng = np.random.default_rng(41)
    t = np.linspace(0.0, 1.0, sig_len, dtype=np.float32)
    n_wave = np.exp(-0.5 * ((t - 0.5) / 0.06) ** 2) + 0.25 * np.exp(-0.5 * ((t - 0.2) / 0.05) ** 2)
    s_wave = np.exp(-0.5 * ((t - 0.5) / 0.06) ** 2) - 0.25 * np.exp(-0.5 * ((t - 0.2) / 0.05) ** 2)
    v_wave = -1.2 * np.exp(-0.5 * ((t - 0.5) / 0.1) ** 2)
    templates = {0: n_wave, 1: s_wave, 2: v_wave}

    ds1_recs = sorted(DS1_RECORDS)[:6]
    rows: list[dict] = []
    for rec in ds1_recs:
        labels = [0] * 14 + [1] * 12 + [2] * 4
        rng.shuffle(labels)
        for cls in labels:
            sig = templates[cls] + rng.normal(scale=0.02, size=sig_len).astype(np.float32)
            row = {f"sample_{j}": float(sig[j]) for j in range(sig_len)}
            for j in range(n_morph):
                row[f"m{j}"] = float(rng.normal(loc=float(cls), scale=0.1))
            row["class"] = cls
            row["record"] = rec
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_build_majority_s_strips_ratio_and_order():
    rng = np.random.default_rng(7)
    rec = sorted(DS1_RECORDS)[0]
    y = np.array([0] * 40 + [1] * 14 + [0] * 20 + [2] * 6, dtype=np.int64)
    n = len(y)
    X_base = rng.normal(size=(n, 3)).astype(np.float32)
    waves = rng.normal(size=(n, 20)).astype(np.float32)
    records = np.array([rec] * n, dtype=str)

    X_m, w_m, y_m, recs_m = build_majority_s_strips(X_base, waves, y, records, min_s=10)
    assert len(y_m) == len(X_m) == len(w_m) == len(recs_m)
    assert (y_m == 2).sum() == 0
    assert (y_m == 1).sum() == 14
    assert (y_m == 0).sum() == 6
    assert abs((y_m == 1).mean() - 0.7) < 0.05

    _, _, y_m2, _ = build_majority_s_strips(X_base, waves, y, records, min_s=10)
    assert np.array_equal(y_m, y_m2)


def test_s_ref_inverts_global_reference():
    rng = np.random.default_rng(13)
    rec = sorted(DS1_RECORDS)[0]
    sig_len = 32
    t = np.linspace(0.0, 1.0, sig_len, dtype=np.float32)
    n_wave = np.exp(-0.5 * ((t - 0.5) / 0.06) ** 2) + 0.3 * np.exp(-0.5 * ((t - 0.2) / 0.05) ** 2)
    s_wave = np.exp(-0.5 * ((t - 0.5) / 0.06) ** 2) - 0.3 * np.exp(-0.5 * ((t - 0.2) / 0.05) ** 2)
    waves = np.stack([n_wave] * 20 + [s_wave] * 6, axis=0).astype(np.float32)
    waves += rng.normal(scale=0.01, size=waves.shape).astype(np.float32)
    y = np.array([0] * 20 + [1] * 6, dtype=np.int64)
    records = np.array([rec] * 26, dtype=str)
    base_cols = ["m0", "m1", "m2"]
    X_base = rng.normal(size=(26, len(base_cols))).astype(np.float32)

    for mode in ("patient_rel", "hybrid"):
        Xw_n = build_patient_waveforms(waves, records, wave_mode="raw")
        Xt_n, _ = build_patient_feature_matrix(X_base, waves, records, base_cols, feature_mode=mode)
        Xw_s, Xt_s, _ = build_s_ref_features_and_waveforms(
            X_base, waves, y, records, base_cols, feature_mode=mode, wave_mode="raw"
        )
        assert np.mean(np.abs(Xw_s[y == 1, 1])) < np.mean(np.abs(Xw_n[y == 1, 1]))
        assert not np.array_equal(Xt_n, Xt_s)
        if mode == "hybrid":
            assert np.array_equal(Xt_n[:, : len(base_cols)], Xt_s[:, : len(base_cols)])

    rr_cols = ["m0", "m1"] + list(RR_BASE_COLS)
    X_rr = rng.normal(size=(26, len(rr_cols))).astype(np.float32)
    X_rr[:, 2] = 0.85
    X_rr[:, 3] = 0.85
    for mode in ("patient_rel_q80", "patient_rel_q80_clean"):
        Xw_q80_n = build_patient_waveforms(waves, records, wave_mode="raw")
        Xt_q80_n, _ = build_patient_feature_matrix(X_rr, waves, records, rr_cols, feature_mode=mode)
        Xw_q80_s, Xt_q80_s, _ = build_s_ref_features_and_waveforms(
            X_rr, waves, y, records, rr_cols, feature_mode=mode, wave_mode="raw"
        )
        assert np.mean(np.abs(Xw_q80_s[y == 1, 1])) < np.mean(np.abs(Xw_q80_n[y == 1, 1]))
        assert np.array_equal(Xt_q80_n[:, -len(RR_BASE_COLS) :], Xt_q80_s[:, -len(RR_BASE_COLS) :])


def test_stress_ds1_rejects_non_ds1_checkpoint(tmp_path):
    csv_path = tmp_path / "ds1_stress.csv"
    _write_synthetic_ds1_csv(csv_path)
    bad_dir = tmp_path / "bad_model"
    cfg = {
        "n_tab": 18,
        "in_channels": 2,
        "wave_dim": 8,
        "tab_dim": 8,
        "temporal_type": "bilstm",
        "temporal_blocks": 1,
        "kernel_size": 3,
        "num_heads": 2,
        "ff_dim": 16,
        "dropout": 0.0,
        "num_classes": 3,
        "head_units": 8,
        "max_len": 64,
    }
    model = build_model("wave_seq", cfg)
    save_checkpoint(
        bad_dir / "folds" / "fold_0.pt",
        model,
        model_type="wave_seq",
        config=cfg,
        best_f1_macro=0.5,
        epoch=1,
        extra={
            "train_records": [sorted(DS1_RECORDS)[0]],
            "val_records": ["999"],
            "feature_mode": "patient_rel",
            "wave_mode": "raw",
            "feature_cols": [f"f{i}" for i in range(18)],
            "window": 5,
            "scaler_mean": [0.0] * 18,
            "scaler_scale": [1.0] * 18,
        },
    )

    with pytest.raises(ValueError, match="Non-DS1"):
        evaluate_stress_ds1({"bad": bad_dir}, interim_path=csv_path, device="cpu", use_amp=False)


def test_evaluate_stress_ds1_end_to_end_and_ensemble(tmp_path):
    csv_path = tmp_path / "ds1_e2e.csv"
    _write_synthetic_ds1_csv(csv_path)
    params = {
        "wave_dim": 16,
        "tab_dim": 16,
        "temporal_blocks": 2,
        "num_heads": 4,
        "ff_dim": 64,
        "head_units": 16,
        "epochs": 1,
        "batch_size": 16,
        "val_batch_size": 32,
        "train_stride": 2,
        "patience": 1,
        "use_amp": False,
    }

    dir_a = tmp_path / "bi"
    dir_b = tmp_path / "trf"
    sum_a = run_wave_sequence_cv(
        "bilstm",
        interim_path=csv_path,
        feature_mode="patient_rel",
        wave_mode="raw",
        window=5,
        n_splits=3,
        params=params,
        seed=3,
        device="cpu",
        save_dir=dir_a,
        save_folds=True,
        verbose=False,
    )
    sum_b = run_wave_sequence_cv(
        "transformer",
        interim_path=csv_path,
        feature_mode="patient_rel",
        wave_mode="raw",
        window=5,
        n_splits=3,
        params=params,
        seed=3,
        device="cpu",
        save_dir=dir_b,
        save_folds=True,
        verbose=False,
    )

    out_json = tmp_path / "stress_report.json"
    report = evaluate_stress_ds1(
        {"bi": dir_a, "trf": dir_b},
        ensembles={"ensAB": ["bi", "trf"]},
        interim_path=csv_path,
        min_s=10,
        batch_size=32,
        device="cpu",
        use_amp=False,
        save_path=out_json,
    )
    assert out_json.exists()
    assert set(report["results"].keys()) == {"bi", "trf", "ensAB"}
    assert (
        abs(report["results"]["bi"]["normal_oof"]["f1_macro"] - sum_a["oof_metrics"]["f1_macro"])
        < 1e-4
    )
    assert (
        abs(report["results"]["trf"]["normal_oof"]["f1_macro"] - sum_b["oof_metrics"]["f1_macro"])
        < 1e-4
    )
    assert "f1_NS" in report["results"]["ensAB"]["stress_majority_s"]
    assert "V_FP" in report["results"]["ensAB"]["stress_majority_s"]


def test_evaluate_stress_ds1_groups_and_combo(tmp_path):
    csv_path = tmp_path / "ds1_groups.csv"
    _write_synthetic_ds1_csv(csv_path)
    params = {
        "wave_dim": 16,
        "tab_dim": 16,
        "temporal_blocks": 1,
        "num_heads": 4,
        "ff_dim": 32,
        "head_units": 16,
        "epochs": 1,
        "batch_size": 16,
        "val_batch_size": 32,
        "train_stride": 2,
        "patience": 1,
        "use_amp": False,
    }
    dir_s1 = tmp_path / "trf_s1"
    dir_s2 = tmp_path / "trf_s2"
    for d, seed in ((dir_s1, 1), (dir_s2, 2)):
        run_wave_sequence_cv(
            "transformer",
            interim_path=csv_path,
            feature_mode="patient_rel",
            wave_mode="raw",
            window=5,
            n_splits=3,
            params=params,
            seed=seed,
            device="cpu",
            save_dir=d,
            save_folds=True,
            verbose=False,
        )

    report = evaluate_stress_ds1(
        {"s1": dir_s1, "s2": dir_s2},
        groups={"trf": ["s1", "s2"]},
        interim_path=csv_path,
        min_s=10,
        batch_size=32,
        device="cpu",
        use_amp=False,
    )
    for k in ("s1", "s2"):
        r = report["results"][k]
        exp_combo = (
            0.50 * r["normal_oof"]["f1_macro"]
            + 0.30 * r["stress_s_ref"]["f1_macro"]
            + 0.20 * r["stress_majority_s"]["f1_NS"]
        )
        assert r["DS1_combo"] == pytest.approx(exp_combo)
        assert r["norm_V_FP"] == r["normal_oof"]["confusion_matrix"][0][2]

    g = report["groups"]["trf"]
    assert g["members"] == ["s1", "s2"]
    exp_mean = np.mean([report["results"]["s1"]["DS1_combo"], report["results"]["s2"]["DS1_combo"]])
    exp_std = np.std(
        [report["results"]["s1"]["DS1_combo"], report["results"]["s2"]["DS1_combo"]], ddof=0
    )
    assert g["metrics"]["DS1_combo"]["mean"] == pytest.approx(exp_mean)
    assert g["metrics"]["DS1_combo"]["std"] == pytest.approx(exp_std)


def test_stress_ds1_loads_each_checkpoint_once_and_reuses_normal(tmp_path, monkeypatch):
    import src.training.stress_ds1 as stress_ds1

    csv_path = tmp_path / "ds1_once.csv"
    _write_synthetic_ds1_csv(csv_path)
    params = {
        "wave_dim": 16,
        "tab_dim": 16,
        "temporal_blocks": 2,
        "num_heads": 4,
        "ff_dim": 64,
        "head_units": 16,
        "epochs": 1,
        "batch_size": 16,
        "val_batch_size": 32,
        "train_stride": 2,
        "patience": 1,
        "use_amp": False,
    }
    model_dir = tmp_path / "trf"
    run_wave_sequence_cv(
        "transformer",
        interim_path=csv_path,
        feature_mode="patient_rel",
        wave_mode="raw",
        window=5,
        n_splits=3,
        params=params,
        seed=3,
        device="cpu",
        save_dir=model_dir,
        save_folds=True,
        verbose=False,
    )

    orig_load = stress_ds1.load_checkpoint
    calls = []

    def spy_load(path, device="cpu"):
        calls.append(str(path))
        return orig_load(path, device=device)

    monkeypatch.setattr(stress_ds1, "load_checkpoint", spy_load)
    evaluate_stress_ds1(
        {"trf": model_dir}, interim_path=csv_path, min_s=10, device="cpu", use_amp=False
    )
    assert len(calls) == 3

    X_base, waves, y, recs, base_cols = stress_ds1.load_ds1_raw_arrays(csv_path)
    nw = build_patient_waveforms(waves, recs, wave_mode="raw")
    nt, nc = build_patient_feature_matrix(
        X_base, waves, recs, base_cols, feature_mode="patient_rel"
    )
    xw_a, xt_a, cols_a = build_s_ref_features_and_waveforms(
        X_base, waves, y, recs, base_cols, feature_mode="patient_rel", wave_mode="raw"
    )
    xw_b, xt_b, cols_b = build_s_ref_features_and_waveforms(
        X_base,
        waves,
        y,
        recs,
        base_cols,
        feature_mode="patient_rel",
        wave_mode="raw",
        normal_wave=nw,
        normal_tab=nt,
        normal_cols=nc,
    )
    assert cols_a == cols_b
    assert np.array_equal(xw_a, xw_b)
    assert np.array_equal(xt_a, xt_b)

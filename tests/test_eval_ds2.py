from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

import src.training.eval_ds2 as eval_ds2
from src.data.splitter import DS1_RECORDS, DS2_RECORDS
from src.models.engine import save_checkpoint
from src.models.factory import build_model
from src.training.cv_seq import run_sequence_cv
from src.training.cv_wave_seq import run_wave_sequence_cv
from src.training.eval_ds2 import (
    _print_ds2_report,
    apply_saved_scaler,
    evaluate_milestones_ds2,
    predict_fold_ensemble_ds2,
)


def _write_synthetic_ds1_ds2_csv(path, n_base: int = 4, sig_len: int = 32) -> int:
    rng = np.random.default_rng(23)
    ds1_recs = sorted(DS1_RECORDS)[:6]
    ds2_recs = sorted(DS2_RECORDS)[:3]

    rows: list[dict] = []
    ds2_total = 0
    for rec in ds1_recs + ds2_recs:
        is_ds2 = rec in ds2_recs
        for i in range(15):
            row = {f"sample_{j}": float(rng.normal()) for j in range(sig_len)}
            for j in range(n_base):
                row[f"f{j}"] = float(rng.normal(0.5 if is_ds2 else 0.0, 1.0))
            row["class"] = i % 3
            row["record"] = rec
            rows.append(row)
            if is_ds2:
                ds2_total += 1

    pd.DataFrame(rows).to_csv(path, index=False)
    return ds2_total


def test_apply_saved_scaler_matches_sklearn():
    rng = np.random.default_rng(3)
    X = rng.normal(loc=2.0, scale=3.5, size=(40, 5)).astype(np.float32)
    scaler = StandardScaler().fit(X)
    extra = {
        "scaler_mean": scaler.mean_.astype(float).tolist(),
        "scaler_scale": scaler.scale_.astype(float).tolist(),
    }
    scaled = apply_saved_scaler(X, extra)
    ref = scaler.transform(X).astype(np.float32)
    assert np.allclose(scaled, ref, atol=1e-6)


def test_predict_fold_ensemble_rejects_ds2_leakage(tmp_path):
    model_dir = tmp_path / "leaky_model"
    cfg = {
        "n_features": 4,
        "d_model": 8,
        "num_heads": 2,
        "ff_dim": 16,
        "num_blocks": 1,
        "dropout": 0.1,
        "num_classes": 3,
    }
    model = build_model("transformer", cfg)
    ds2_rec = sorted(DS2_RECORDS)[0]
    save_checkpoint(
        model_dir / "folds" / "fold_0.pt",
        model,
        model_type="transformer",
        config=cfg,
        best_f1_macro=0.5,
        epoch=1,
        extra={
            "fold": 0,
            "train_records": [sorted(DS1_RECORDS)[0], ds2_rec],
            "val_records": [sorted(DS1_RECORDS)[1]],
            "feature_mode": "base",
            "feature_cols": ["f0", "f1", "f2", "f3"],
            "window": 5,
            "scaler_mean": [0.0, 0.0, 0.0, 0.0],
            "scaler_scale": [1.0, 1.0, 1.0, 1.0],
        },
    )

    with pytest.raises(ValueError, match="DS2 leakage"):
        predict_fold_ensemble_ds2(model_dir, device="cpu")


def test_evaluate_milestones_ds2_end_to_end_cpu(tmp_path):
    csv_path = tmp_path / "synthetic_full.csv"
    ds2_total = _write_synthetic_ds1_ds2_csv(csv_path, n_base=4, sig_len=32)
    expected_ds2_recs = set(sorted(DS2_RECORDS)[:3])

    tr_dir = tmp_path / "tr_base"
    run_sequence_cv(
        "transformer",
        interim_path=csv_path,
        feature_mode="base",
        window=5,
        n_splits=3,
        params={
            "d_model": 16,
            "num_heads": 2,
            "ff_dim": 32,
            "num_blocks": 1,
            "epochs": 1,
            "batch_size": 8,
            "patience": 1,
            "learning_rate": 1e-3,
        },
        seed=5,
        device="cpu",
        save_dir=tr_dir,
        save_folds=True,
        verbose=False,
    )

    ws_dir = tmp_path / "ws_bilstm"
    run_wave_sequence_cv(
        "bilstm",
        interim_path=csv_path,
        feature_mode="patient_rel",
        wave_mode="raw",
        window=5,
        n_splits=3,
        params={
            "wave_dim": 16,
            "tab_dim": 16,
            "temporal_blocks": 2,
            "num_heads": 4,
            "ff_dim": 64,
            "head_units": 16,
            "epochs": 1,
            "batch_size": 8,
            "val_batch_size": 16,
            "train_stride": 2,
            "patience": 1,
            "use_amp": False,
        },
        seed=7,
        device="cpu",
        save_dir=ws_dir,
        save_folds=True,
        verbose=False,
    )

    out_dir = tmp_path / "ds2_out"
    report = evaluate_milestones_ds2(
        {"tr_base": tr_dir, "ws_bilstm": ws_dir},
        {"ens_mix": ["tr_base", "ws_bilstm"]},
        primary_name="ens_mix",
        interim_path=csv_path,
        save_dir=out_dir,
        device="cpu",
        batch_size=16,
        use_amp=False,
        verbose=False,
    )

    assert report["n_beats"] == ds2_total
    assert report["n_records"] == 3
    assert set(report["models"]["tr_base"]["per_record"].keys()) == expected_ds2_recs
    assert set(report["ensembles"]["ens_mix"]["per_record"].keys()) == expected_ds2_recs

    report_path = out_dir / "ds2_report.json"
    logits_path = out_dir / "ds2_logits.npz"
    assert report_path.exists()
    assert logits_path.exists()

    loaded = json.loads(report_path.read_text())
    assert loaded["primary"] == "ens_mix"

    npz = np.load(logits_path, allow_pickle=False)
    for key in ("tr_base", "ws_bilstm", "ens_mix"):
        assert npz[key].shape == (ds2_total, 3)
        assert np.isfinite(npz[key]).all()
    assert np.allclose(npz["ens_mix"], 0.5 * (npz["tr_base"] + npz["ws_bilstm"]), atol=1e-6)
    assert set(np.unique(npz["records"]).tolist()) == expected_ds2_recs


def test_print_ds2_report_sorts_records_by_abnormal_beats(capsys):
    report = {
        "primary": "m1",
        "n_beats": 30,
        "n_records": 3,
        "class_counts": [21, 6, 3],
        "models": {
            "m1": {
                "f1_macro": 0.8,
                "f1_N": 0.9,
                "f1_S": 0.7,
                "f1_V": 0.8,
                "precision": [0.9, 0.7, 0.8],
                "recall": [0.9, 0.7, 0.8],
                "ap_S": 0.7,
                "ap_V": 0.8,
                "per_record": {
                    "101": {"true": [8, 1, 1], "tp": [8, 1, 1], "fp": [0, 0, 0]},
                    "102": {"true": [5, 5, 0], "tp": [5, 4, 0], "fp": [0, 1, 0]},
                    "100": {"true": [8, 0, 2], "tp": [8, 0, 2], "fp": [0, 0, 0]},
                },
            }
        },
        "ensembles": {},
    }
    _print_ds2_report(report)
    out = capsys.readouterr().out
    assert "[per-record S/V breakdown for m1]" in out
    rec_lines = [line.strip() for line in out.splitlines() if ": S=" in line]
    assert [line.split(":", 1)[0] for line in rec_lines] == ["102", "100", "101"]


def test_predict_fold_ensemble_loads_each_checkpoint_once(tmp_path, monkeypatch):
    csv_path = tmp_path / "synthetic_full.csv"
    _write_synthetic_ds1_ds2_csv(csv_path, n_base=4, sig_len=32)

    model_dir = tmp_path / "tf_2fold"
    cfg = {
        "n_features": 4,
        "d_model": 8,
        "num_heads": 2,
        "ff_dim": 16,
        "num_blocks": 1,
        "dropout": 0.1,
        "num_classes": 3,
    }
    ds1_recs = sorted(DS1_RECORDS)
    for fold in range(2):
        model = build_model("transformer", cfg)
        save_checkpoint(
            model_dir / "folds" / f"fold_{fold}.pt",
            model,
            model_type="transformer",
            config=cfg,
            best_f1_macro=0.5,
            epoch=1,
            extra={
                "fold": fold,
                "train_records": [ds1_recs[0]],
                "val_records": [ds1_recs[1]],
                "feature_mode": "base",
                "feature_cols": ["f0", "f1", "f2", "f3"],
                "window": 5,
                "scaler_mean": [0.0, 0.0, 0.0, 0.0],
                "scaler_scale": [1.0, 1.0, 1.0, 1.0],
            },
        )

    orig_load = eval_ds2.load_checkpoint
    calls = []

    def spy_load(path, device="cpu"):
        calls.append(str(path))
        return orig_load(path, device=device)

    monkeypatch.setattr(eval_ds2, "load_checkpoint", spy_load)

    predict_fold_ensemble_ds2(model_dir, interim_path=csv_path, device="cpu", use_amp=False)

    assert len(calls) == 2

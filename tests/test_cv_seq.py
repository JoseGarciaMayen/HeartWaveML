from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data.splitter import DS1_RECORDS, DS2_RECORDS
from src.models.engine import load_checkpoint
from src.training.cv_seq import METRIC_KEYS, run_sequence_cv


def _write_synthetic_interim_csv(path, n_features: int = 8) -> int:
    rng = np.random.default_rng(12)
    ds1_recs = sorted(DS1_RECORDS)[:6]
    ds2_rec = sorted(DS2_RECORDS)[0]

    rows: list[dict] = []
    ds1_total = 0
    for rec in ds1_recs:
        for i in range(18):
            row = {f"f{j}": float(rng.normal()) for j in range(n_features)}
            row["class"] = i % 3
            row["record"] = rec
            rows.append(row)
            ds1_total += 1

    # Distractor DS2 record that must be excluded completely from CV.
    for i in range(12):
        row = {f"f{j}": float(rng.normal(10.0, 1.0)) for j in range(n_features)}
        row["class"] = i % 3
        row["record"] = ds2_rec
        rows.append(row)

    pd.DataFrame(rows).to_csv(path, index=False)
    return ds1_total


def test_run_sequence_cv_cpu_and_artifacts(tmp_path):
    csv_path = tmp_path / "interim.csv"
    ds1_total = _write_synthetic_interim_csv(csv_path)
    out_dir = tmp_path / "cv_out"

    summary = run_sequence_cv(
        "transformer",
        interim_path=csv_path,
        window=5,
        n_splits=3,
        params={
            "d_model": 16,
            "num_heads": 2,
            "ff_dim": 32,
            "num_blocks": 1,
            "epochs": 2,
            "batch_size": 8,
            "patience": 2,
            "learning_rate": 1e-3,
        },
        seed=7,
        device="cpu",
        save_dir=out_dir,
        verbose=False,
    )

    assert len(summary["folds"]) == 3
    assert summary["n_oof"] == ds1_total
    for key in METRIC_KEYS:
        assert 0.0 <= summary["fold_mean"][key] <= 1.0
        assert 0.0 <= summary["fold_std"][key] <= 1.0
        assert 0.0 <= summary["oof_metrics"][key] <= 1.0

    summary_path = out_dir / "cv_summary.json"
    oof_path = out_dir / "oof_predictions.npz"
    assert summary_path.exists()
    assert oof_path.exists()

    loaded_summary = json.loads(summary_path.read_text())
    assert loaded_summary["n_oof"] == ds1_total

    oof = np.load(oof_path, allow_pickle=False)
    assert oof["logits"].shape == (ds1_total, 3)
    assert oof["y_true"].shape == (ds1_total,)
    assert oof["records"].shape == (ds1_total,)
    assert oof["folds"].shape == (ds1_total,)
    assert set(np.unique(oof["folds"]).tolist()) == {0, 1, 2}
    assert set(np.unique(oof["records"]).tolist()).issubset(DS1_RECORDS)


def test_run_sequence_cv_with_focal_center_adamw_cosine(tmp_path):
    csv_path = tmp_path / "interim.csv"
    ds1_total = _write_synthetic_interim_csv(csv_path)
    out_dir = tmp_path / "cv_focal_center"

    summary = run_sequence_cv(
        "transformer",
        interim_path=csv_path,
        window=5,
        n_splits=3,
        params={
            "d_model": 16,
            "num_heads": 2,
            "ff_dim": 32,
            "num_blocks": 1,
            "epochs": 2,
            "batch_size": 8,
            "patience": 2,
            "learning_rate": 1e-3,
            "loss": "focal",
            "weight_power": 0.5,
            "focal_gamma": 2.0,
            "loss_scope": "center",
            "optimizer": "adamw",
            "weight_decay": 1e-2,
            "scheduler": "cosine",
        },
        seed=11,
        device="cpu",
        save_dir=out_dir,
        verbose=False,
    )

    loaded = json.loads((out_dir / "cv_summary.json").read_text())
    assert loaded["params"]["loss"] == "focal"
    assert loaded["params"]["weight_power"] == 0.5
    assert loaded["params"]["loss_scope"] == "center"
    assert loaded["params"]["optimizer"] == "adamw"
    assert loaded["params"]["weight_decay"] == 1e-2
    assert loaded["params"]["scheduler"] == "cosine"
    assert summary["n_oof"] == ds1_total

    oof = np.load(out_dir / "oof_predictions.npz", allow_pickle=False)
    assert oof["logits"].shape == (ds1_total, 3)
    assert oof["y_true"].shape == (ds1_total,)
    assert np.isfinite(oof["logits"]).all()


def test_run_sequence_cv_patient_rel_feature_mode(tmp_path):
    rng = np.random.default_rng(19)
    ds1_recs = sorted(DS1_RECORDS)[:6]
    n_base = 4
    rows: list[dict] = []
    for rec in ds1_recs:
        for i in range(18):
            row = {f"sample_{j}": float(rng.normal()) for j in range(30)}
            for j in range(n_base):
                row[f"f{j}"] = float(rng.normal())
            row["class"] = i % 3
            row["record"] = rec
            rows.append(row)

    csv_path = tmp_path / "full_interim.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    out_dir = tmp_path / "cv_patrel"

    summary = run_sequence_cv(
        "transformer",
        interim_path=csv_path,
        feature_mode="patient_rel",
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
        save_dir=out_dir,
        verbose=False,
    )

    loaded = json.loads((out_dir / "cv_summary.json").read_text())
    assert loaded["feature_mode"] == "patient_rel"
    assert loaded["n_features"] == n_base + 15
    assert summary["n_oof"] == 6 * 18


def test_run_sequence_cv_save_folds(tmp_path):
    csv_path = tmp_path / "interim.csv"
    _write_synthetic_interim_csv(csv_path)
    out_dir = tmp_path / "cv_saved_folds"

    with pytest.raises(ValueError, match="save_dir"):
        run_sequence_cv(
            "transformer",
            interim_path=csv_path,
            window=5,
            n_splits=3,
            save_folds=True,
            save_dir=None,
            device="cpu",
            verbose=False,
        )

    run_sequence_cv(
        "transformer",
        interim_path=csv_path,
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
        seed=7,
        device="cpu",
        save_dir=out_dir,
        save_folds=True,
        verbose=False,
    )

    for k in range(3):
        ckpt = load_checkpoint(out_dir / "folds" / f"fold_{k}.pt", device="cpu")
        extra = ckpt["extra"]
        assert ckpt["model_type"] == "transformer"
        assert extra["fold"] == k
        assert extra["feature_mode"] == "base"
        assert extra["window"] == 5
        assert len(extra["feature_cols"]) == 8
        assert len(extra["scaler_mean"]) == 8
        assert len(extra["scaler_scale"]) == 8

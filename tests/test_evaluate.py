import json

import numpy as np
import pandas as pd
import pytest

import src.evaluate as ev


def test_compute_metrics_missing_class_uses_fixed_labels():
    y_true = np.array([0, 0, 2, 2])
    y_pred = np.array([0, 0, 2, 2])
    metrics = ev._compute_metrics(y_true, y_pred)
    assert metrics["f1_N"] == pytest.approx(1.0)
    assert metrics["f1_S"] == pytest.approx(0.0)
    assert metrics["f1_V"] == pytest.approx(1.0)
    assert metrics["f1_macro"] == pytest.approx(2.0 / 3.0)
    assert metrics["f2_macro"] == pytest.approx(2.0 / 3.0)


def test_evaluate_all_caches_datasets_and_models(tmp_path, monkeypatch):
    csv_calls = []
    seq_calls = []
    load_calls = []

    def fake_csv(path):
        csv_calls.append(path)
        return pd.DataFrame({"f0": [0.0, 1.0, 2.0]}), pd.Series([0, 1, 2])

    def fake_seq(split):
        seq_calls.append(split)
        return np.zeros((3, 5, 2), dtype=np.float32), np.array([0, 1, 2])

    def fake_load(path):
        load_calls.append(path)
        return object()

    m1 = tmp_path / "m1.pt"
    m2 = tmp_path / "m2.pt"
    s1 = tmp_path / "s1.pt"
    s2 = tmp_path / "s2.pt"
    for p in (m1, m2, s1, s2):
        p.write_text("ok")

    cfg = {
        "m1": {
            "model_path": str(m1),
            "data_path": lambda s: f"{s}.csv",
            "predict": lambda m, x: [0, 1, 2],
        },
        "m2": {
            "model_path": str(m2),
            "data_path": lambda s: f"{s}.csv",
            "predict": lambda m, x: [0, 1, 2],
        },
        "s1": {"model_path": str(s1), "load_data": fake_seq, "predict": lambda m, x: [0, 1, 2]},
        "s2": {"model_path": str(s2), "load_data": fake_seq, "predict": lambda m, x: [0, 1, 2]},
    }
    monkeypatch.setattr(ev, "EVAL_CONFIG", cfg)
    monkeypatch.setattr(ev, "CANDIDATES_DIR", str(tmp_path / "candidates"))
    monkeypatch.setattr(ev, "DEFAULT_METRICS_PATH", str(tmp_path / "metrics.json"))
    monkeypatch.setattr(ev, "load_csv_split", fake_csv)
    monkeypatch.setattr(ev, "_load_model", fake_load)
    monkeypatch.setattr(ev, "_save_artifacts", lambda name, metrics: None)
    monkeypatch.setattr(ev, "update_metrics_file", lambda *a, **k: None)

    results = ev.evaluate_all()

    assert set(results.keys()) == {"m1", "m2", "s1", "s2"}
    assert csv_calls == ["test.csv", "cv.csv"]
    assert seq_calls == ["test", "cv"]
    assert load_calls == [str(m1), str(m2), str(s1), str(s2)]


def test_promote_candidate_dir_and_cleanup(tmp_path, monkeypatch):
    prod_dir = tmp_path / "wave_seq_transformer"
    prod_dir.mkdir()
    (prod_dir / "cv_summary.json").write_text(json.dumps({"oof_metrics": {"f1_macro": 0.70}}))

    cand_root = tmp_path / "candidates"
    cand_dir = cand_root / "wave_seq_transformer"
    cand_dir.mkdir(parents=True)
    (cand_dir / "cv_summary.json").write_text(json.dumps({"oof_metrics": {"f1_macro": 0.85}}))

    monkeypatch.setattr(ev, "CANDIDATES_DIR", str(cand_root))
    monkeypatch.setattr(
        ev,
        "EVAL_CONFIG",
        {"wave_seq_transformer": {"model_path": str(prod_dir), "is_fold_ensemble": True}},
    )

    def fake_eval(key, model_path=None, split="test", **kwargs):
        data = json.loads((ev.Path(model_path) / "cv_summary.json").read_text())
        return {"f1_macro": float(data["oof_metrics"]["f1_macro"])}

    monkeypatch.setattr(ev, "evaluate_model", fake_eval)

    cv_f1 = ev.promote_candidate("wave_seq_transformer")

    assert cv_f1 == pytest.approx(0.85)
    assert not cand_dir.exists()
    promoted = json.loads((prod_dir / "cv_summary.json").read_text())
    assert promoted["oof_metrics"]["f1_macro"] == pytest.approx(0.85)


def test_evaluate_cv_requires_fold_checkpoints(tmp_path, monkeypatch):
    bundle_dir = tmp_path / "wave_seq_transformer"
    bundle_dir.mkdir()
    (bundle_dir / "cv_summary.json").write_text(json.dumps({"oof_metrics": {"f1_macro": 0.8}}))
    monkeypatch.setattr(
        ev,
        "EVAL_CONFIG",
        {"wave_seq_transformer": {"model_path": str(bundle_dir), "is_fold_ensemble": True}},
    )
    with pytest.raises(FileNotFoundError, match="No fold checkpoints"):
        ev.evaluate_model("wave_seq_transformer", model_path=str(bundle_dir), split="cv")


def test_promote_candidate_preserves_prod_if_candidate_missing_folds(tmp_path, monkeypatch):
    prod_dir = tmp_path / "wave_seq_transformer"
    (prod_dir / "folds").mkdir(parents=True)
    (prod_dir / "folds" / "fold_0.pt").write_bytes(b"prod")
    (prod_dir / "cv_summary.json").write_text(json.dumps({"oof_metrics": {"f1_macro": 0.70}}))

    cand_root = tmp_path / "candidates"
    cand_dir = cand_root / "wave_seq_transformer"
    cand_dir.mkdir(parents=True)
    (cand_dir / "cv_summary.json").write_text(json.dumps({"oof_metrics": {"f1_macro": 0.99}}))

    monkeypatch.setattr(ev, "CANDIDATES_DIR", str(cand_root))
    monkeypatch.setattr(
        ev,
        "EVAL_CONFIG",
        {"wave_seq_transformer": {"model_path": str(prod_dir), "is_fold_ensemble": True}},
    )

    assert ev.promote_candidate("wave_seq_transformer") is None
    assert (prod_dir / "folds" / "fold_0.pt").read_bytes() == b"prod"
    assert not cand_dir.exists()


def test_promote_candidate_replaces_corrupt_prod(tmp_path, monkeypatch):
    prod_dir = tmp_path / "wave_seq_transformer"
    prod_dir.mkdir()
    (prod_dir / "cv_summary.json").write_text("{corrupt")

    cand_root = tmp_path / "candidates"
    cand_dir = cand_root / "wave_seq_transformer"
    (cand_dir / "folds").mkdir(parents=True)
    (cand_dir / "folds" / "fold_0.pt").write_bytes(b"cand")
    (cand_dir / "cv_summary.json").write_text(json.dumps({"oof_metrics": {"f1_macro": 0.82}}))

    monkeypatch.setattr(ev, "CANDIDATES_DIR", str(cand_root))
    monkeypatch.setattr(
        ev,
        "EVAL_CONFIG",
        {"wave_seq_transformer": {"model_path": str(prod_dir), "is_fold_ensemble": True}},
    )

    def fake_eval(key, model_path=None, split="test", **kwargs):
        data = json.loads((ev.Path(model_path) / "cv_summary.json").read_text())
        return {"f1_macro": float(data["oof_metrics"]["f1_macro"])}

    monkeypatch.setattr(ev, "evaluate_model", fake_eval)
    assert ev.promote_candidate("wave_seq_transformer") == pytest.approx(0.82)
    assert (prod_dir / "folds" / "fold_0.pt").read_bytes() == b"cand"

import pytest

import src.evaluate as evaluate_module
import src.pipeline as pipeline_module


def test_main_defaults(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline_module, "train", lambda m: calls.append(("train", m)))
    monkeypatch.setattr(pipeline_module, "evaluate", lambda m: calls.append(("evaluate", m)))
    monkeypatch.setattr(pipeline_module, "tune", lambda m: calls.append(("tune", m)))
    monkeypatch.setattr(pipeline_module, "run", lambda m: calls.append(("run", m)))

    pipeline_module.main(["train"])
    pipeline_module.main(["evaluate"])
    pipeline_module.main(["tune"])
    pipeline_module.main(["run"])

    assert calls == [
        ("train", "wave_seq_transformer"),
        ("evaluate", "all"),
        ("tune", "xgb"),
        ("run", "wave_seq_transformer"),
    ]


def test_main_data_and_serve(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline_module, "data", lambda mode: calls.append(("data", mode)))
    monkeypatch.setattr(
        pipeline_module, "serve", lambda host, port: calls.append(("serve", host, port))
    )

    pipeline_module.main(["data"])
    pipeline_module.main(["data", "--mode", "feat"])
    pipeline_module.main(["serve", "--host", "127.0.0.1", "--port", "9000"])

    assert calls == [
        ("data", "deterministic"),
        ("data", "feat"),
        ("serve", "127.0.0.1", 9000),
    ]


@pytest.mark.parametrize(
    "argv",
    [
        ["data", "xgb"],
        ["serve", "xgb"],
        ["train", "unknown_model"],
    ],
)
def test_main_invalid_args(argv):
    with pytest.raises(SystemExit):
        pipeline_module.main(argv)


def test_run_skips_tune_without_tuner(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline_module, "tune", lambda m: calls.append(("tune", m)))
    monkeypatch.setattr(pipeline_module, "train", lambda m: calls.append(("train", m)))
    monkeypatch.setattr(pipeline_module, "evaluate", lambda m: calls.append(("evaluate", m)))

    pipeline_module.run("wave_seq_transformer")
    pipeline_module.run("xgb")

    assert calls == [
        ("train", "wave_seq_transformer"),
        ("evaluate", "wave_seq_transformer"),
        ("tune", "xgb"),
        ("train", "xgb"),
        ("evaluate", "xgb"),
    ]


def test_tune_validation_and_all(monkeypatch):
    with pytest.raises(SystemExit):
        pipeline_module.tune("wave_seq_transformer")

    calls = []
    monkeypatch.setattr(pipeline_module, "tune", lambda m: calls.append(m))
    pipeline_module.main(["tune", "all"])

    assert calls == ["xgb"]


def test_evaluate_single_updates_metrics(monkeypatch):
    calls = []

    def fake_evaluate_model(model_key, split="test", **kwargs):
        calls.append(("eval", model_key, split))
        return {"f1_macro": 0.79 if split == "cv" else 0.84}

    def fake_update(model_key, test_res, cv_f1):
        calls.append(("update", model_key, test_res, cv_f1))

    monkeypatch.setattr(evaluate_module, "evaluate_model", fake_evaluate_model)
    monkeypatch.setattr(evaluate_module, "update_metrics_file", fake_update)

    pipeline_module.evaluate("wave_seq_transformer")

    assert calls == [
        ("eval", "wave_seq_transformer", "test"),
        ("eval", "wave_seq_transformer", "cv"),
        ("update", "wave_seq_transformer", {"f1_macro": 0.84}, 0.79),
    ]


def test_train_wave_seq_saves_to_candidates_dir(monkeypatch):
    captured = {}

    def fake_run_cv(**kwargs):
        captured.update(kwargs)

    import src.training.cv_wave_seq as cv_wave_seq

    monkeypatch.setattr(cv_wave_seq, "run_wave_sequence_cv", fake_run_cv)

    pipeline_module._train_wave_seq_transformer()

    assert captured["save_dir"] == "src/saved_models/candidates/wave_seq_transformer"
    assert captured["save_folds"] is True


def test_train_wave_seq_clears_stale_candidate_folds(tmp_path, monkeypatch):
    import src.evaluate as ev
    import src.training.cv_wave_seq as cv_wave_seq

    cand_dir = tmp_path / "wave_seq_transformer"
    folds_dir = cand_dir / "folds"
    folds_dir.mkdir(parents=True)
    stale = folds_dir / "fold_9.pt"
    stale.write_bytes(b"stale")

    monkeypatch.setattr(ev, "CANDIDATES_DIR", str(tmp_path))
    monkeypatch.setattr(cv_wave_seq, "run_wave_sequence_cv", lambda **kwargs: None)

    pipeline_module._train_wave_seq_transformer()
    assert not stale.exists()


def test_data_no_feat_skips_generate_sequences(monkeypatch):
    import sys
    import types

    calls = []
    fake_dl = types.SimpleNamespace(download_and_extract=lambda: calls.append("dl"))
    fake_gd = types.SimpleNamespace(generateData=lambda data: calls.append(("gd", data)))
    fake_gs = types.SimpleNamespace(generate_sequences=lambda: calls.append("gs"))
    monkeypatch.setitem(sys.modules, "src.data.download_dataset", fake_dl)
    monkeypatch.setitem(sys.modules, "src.data.generate_data", fake_gd)
    monkeypatch.setitem(sys.modules, "src.data.generate_sequences", fake_gs)

    pipeline_module.data(mode="no_feat")
    assert calls == ["dl", ("gd", "no_feat")]

    calls.clear()
    pipeline_module.data(mode="deterministic")
    assert calls == ["dl", ("gd", "deterministic"), "gs"]


def test_evaluate_single_reuses_promoted_cv_f1(monkeypatch):
    calls = []
    seen_caches = []

    def fake_promote(model_key, **kwargs):
        calls.append(("promote", model_key))
        seen_caches.append((kwargs.get("data_cache"), kwargs.get("model_cache")))
        return 0.81

    def fake_evaluate_model(model_key, split="test", **kwargs):
        calls.append(("eval", model_key, split))
        seen_caches.append((kwargs.get("data_cache"), kwargs.get("model_cache")))
        return {"f1_macro": 0.84}

    def fake_update(model_key, test_res, cv_f1):
        calls.append(("update", model_key, test_res, cv_f1))

    monkeypatch.setattr(evaluate_module, "promote_candidate", fake_promote)
    monkeypatch.setattr(evaluate_module, "evaluate_model", fake_evaluate_model)
    monkeypatch.setattr(evaluate_module, "update_metrics_file", fake_update)

    pipeline_module.evaluate("wave_seq_transformer")

    assert calls == [
        ("promote", "wave_seq_transformer"),
        ("eval", "wave_seq_transformer", "test"),
        ("update", "wave_seq_transformer", {"f1_macro": 0.84}, 0.81),
    ]
    assert len(seen_caches) == 2
    assert seen_caches[0][0] is seen_caches[1][0] and isinstance(seen_caches[0][0], dict)
    assert seen_caches[0][1] is seen_caches[1][1] and isinstance(seen_caches[0][1], dict)

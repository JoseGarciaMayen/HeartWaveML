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

    def fake_evaluate_model(model_key, split="test"):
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


def test_evaluate_single_reuses_promoted_cv_f1(monkeypatch):
    calls = []

    def fake_promote(model_key):
        calls.append(("promote", model_key))
        return 0.81

    def fake_evaluate_model(model_key, split="test"):
        calls.append(("eval", model_key, split))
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

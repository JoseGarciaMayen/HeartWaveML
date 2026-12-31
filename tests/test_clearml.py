from __future__ import annotations

import importlib
import sys
import types

import pandas as pd
import pytest

import src.tracking as tracking
from src.models.engine import _log_clearml_epoch


def test_log_clearml_epoch_merges_loss_series():
    recorded = []

    class FakeLogger:
        def report_scalar(self, title, series, value, iteration):
            recorded.append((title, series, value, iteration))

    class FakeTask:
        def get_logger(self):
            return FakeLogger()

    _log_clearml_epoch(
        2,
        {"epoch": 2.0, "train_loss": 0.5, "val_loss": 0.4, "val_f1_macro": 0.8},
        clearml_task=FakeTask(),
        title_prefix="fold_0/",
    )
    assert ("fold_0/loss", "train", 0.5, 1) in recorded
    assert ("fold_0/loss", "val", 0.4, 1) in recorded
    assert ("fold_0/f1_macro", "val", 0.8, 1) in recorded


def test_tracking_log_helpers_noop_without_clearml(monkeypatch):
    monkeypatch.setitem(sys.modules, "clearml", None)
    tracking.clearml_log_params({"a": 1})
    tracking.clearml_log_metrics({"m": 0.5})


def test_tuner_base_load_data(tmp_path):
    pytest.importorskip("optuna")
    from src.tuning.tuner import TunerBase

    class DummyTuner(TunerBase):
        def objective(self, trial, task=None) -> float:
            return 0.0

    train_csv = tmp_path / "train.csv"
    cv_csv = tmp_path / "cv.csv"
    pd.DataFrame({"f0": [1.0, 2.0], "class": [0, 1]}).to_csv(train_csv, index=False)
    pd.DataFrame({"f0": [3.0], "class": [2]}).to_csv(cv_csv, index=False)

    X_tr, y_tr, X_cv, y_cv = DummyTuner("dummy", n_trials=1).load_data(str(train_csv), str(cv_csv))
    assert list(X_tr.columns) == ["f0"]
    assert y_tr.tolist() == [0, 1]
    assert len(X_cv) == 1 and y_cv.tolist() == [2]


def test_trainer_xgb_get_params_falls_back_when_unconfigured(monkeypatch):
    pytest.importorskip("xgboost")
    import src.training.train_xgb as train_xgb

    monkeypatch.setattr(train_xgb, "_clearml_configured", lambda: False)
    trainer = train_xgb.TrainerXGB()
    params = trainer.get_params()
    assert params == train_xgb.DEFAULT_XGB_PARAMS


def test_model_pipeline_optional_tuning(monkeypatch):
    class FakePipelineController:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.params = {}
            self.steps = []

        def add_parameter(self, name, default=None, description=None):
            self.params[name] = default

        def get_parameters(self):
            return dict(self.params)

        def set_default_execution_queue(self, queue):
            self.queue = queue

        def add_function_step(self, name, **kwargs):
            self.steps.append((name, kwargs))

    fake_task = types.SimpleNamespace(force_requirements_env_freeze=lambda **kwargs: None)
    fake_clearml = types.SimpleNamespace(
        PipelineController=FakePipelineController,
        Task=fake_task,
    )
    monkeypatch.setitem(sys.modules, "clearml", fake_clearml)
    sys.modules.pop("src.pipelines.model_pipeline", None)
    mp = importlib.import_module("src.pipelines.model_pipeline")

    pipe_default = mp.build_pipeline("wave_seq_transformer")
    assert [name for name, _ in pipe_default.steps] == ["train", "evaluate"]

    pipe_xgb = mp.build_pipeline("xgb", run_tuning=True)
    assert [name for name, _ in pipe_xgb.steps] == ["tune", "train", "evaluate"]

    with pytest.raises(ValueError, match="has no tuner"):
        mp.build_pipeline("wave_seq_transformer", run_tuning=True)

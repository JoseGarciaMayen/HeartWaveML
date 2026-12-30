import argparse
import importlib


def _train_wave_seq_transformer():
    from src.config import WAVE_SEQ
    from src.training.cv_wave_seq import run_wave_sequence_cv

    meta_keys = {
        "model_dir",
        "temporal_type",
        "feature_mode",
        "wave_mode",
        "window",
        "n_splits",
        "seed",
    }
    params = {k: v for k, v in WAVE_SEQ.items() if k not in meta_keys}
    run_wave_sequence_cv(
        temporal_type=str(WAVE_SEQ.get("temporal_type", "transformer")),
        feature_mode=str(WAVE_SEQ.get("feature_mode", "patient_rel_q80_clean")),
        wave_mode=str(WAVE_SEQ.get("wave_mode", "raw")),
        window=int(WAVE_SEQ.get("window", 45)),
        n_splits=int(WAVE_SEQ.get("n_splits", 5)),
        seed=int(WAVE_SEQ.get("seed", 42)),
        params=params,
        save_dir=str(WAVE_SEQ.get("model_dir", "src/saved_models/wave_seq_transformer")),
        save_folds=True,
    )


MODELS = {
    "cnn_mlp": {
        "train_fn": lambda: importlib.import_module("src.training.train_cnn_mlp").train_cnn_mlp(),
    },
    "seq2seq": {
        "train_fn": lambda: importlib.import_module("src.training.train_seq").train_sequence_model(
            "seq2seq"
        ),
    },
    "transformer": {
        "train_fn": lambda: importlib.import_module("src.training.train_seq").train_sequence_model(
            "transformer"
        ),
    },
    "wave_seq_transformer": {
        "train_fn": _train_wave_seq_transformer,
    },
    "tcn": {
        "train_fn": lambda: importlib.import_module("src.training.train_seq").train_sequence_model(
            "tcn"
        ),
    },
    "xgb": {
        "tuner": ("src.tuning.tune_xgb", "TunerXGB"),
        "trainer": ("src.training.train_xgb", "TrainerXGB"),
        "tune_kwargs": lambda: {
            "pruner": importlib.import_module("optuna").pruners.MedianPruner(
                n_startup_trials=5, n_warmup_steps=10
            )
        },
    },
}


def _load_class(module_path: str, class_name: str):
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def tune(model_key: str):
    cfg = MODELS[model_key]
    if "tuner" not in cfg:
        raise SystemExit(
            f"'{model_key}' has no tuner. Configure its settings in config.yaml instead."
        )
    cls = _load_class(*cfg["tuner"])
    kwargs = cfg["tune_kwargs"]() if "tune_kwargs" in cfg else {}
    print(f"\n--- Tuning {model_key} ---")
    cls().run(**kwargs)


def train(model_key: str):
    cfg = MODELS[model_key]
    print(f"\n--- Training {model_key} ---")
    if "train_fn" in cfg:
        cfg["train_fn"]()
        return
    cls = _load_class(*cfg["trainer"])
    cls().train()


def run(model_key: str):
    tune(model_key)
    train(model_key)


def evaluate(model_key: str):
    import src.evaluate as ev

    print(f"\n--- Evaluating {model_key} ---")
    if model_key == "all":
        ev.evaluate_all()
    else:
        if model_key not in ev.EVAL_CONFIG:
            raise SystemExit(
                f"'{model_key}' not in EVAL_CONFIG. Choose from: {', '.join(ev.EVAL_CONFIG)}"
            )
        ev.evaluate_model(model_key)


def main():
    parser = argparse.ArgumentParser(
        prog="pipeline",
        description="Tune, train, and evaluate ECG classification models.",
    )
    parser.add_argument("command", choices=["tune", "train", "run", "evaluate"])
    parser.add_argument(
        "model",
        help=f"Model to use: {', '.join(MODELS)} or 'all'",
    )
    args = parser.parse_args()

    if args.command == "evaluate":
        evaluate(args.model)
        return

    if args.model != "all" and args.model not in MODELS:
        parser.error(f"Unknown model '{args.model}'. Choose from: {', '.join(MODELS)} or 'all'")

    keys = list(MODELS) if args.model == "all" else [args.model]
    action = {"tune": tune, "train": train, "run": run}[args.command]
    for key in keys:
        action(key)


if __name__ == "__main__":
    main()

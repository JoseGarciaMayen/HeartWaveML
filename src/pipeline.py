import argparse
import importlib

DEFAULT_MODEL = "wave_seq_transformer"
DEFAULT_TUNE_MODEL = "xgb"
DEFAULT_EVAL_MODEL = "all"


def _train_wave_seq_transformer():
    from pathlib import Path

    from src.config import WAVE_SEQ
    from src.evaluate import CANDIDATES_DIR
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
    prod_dir = Path(str(WAVE_SEQ.get("model_dir", "src/saved_models/wave_seq_transformer")))
    cand_dir = Path(CANDIDATES_DIR) / prod_dir.name
    stale_folds_dir = cand_dir / "folds"
    if stale_folds_dir.is_dir():
        for old_ckpt in stale_folds_dir.glob("fold_*.pt"):
            old_ckpt.unlink()
    run_wave_sequence_cv(
        temporal_type=str(WAVE_SEQ.get("temporal_type", "transformer")),
        feature_mode=str(WAVE_SEQ.get("feature_mode", "patient_rel_q80_clean")),
        wave_mode=str(WAVE_SEQ.get("wave_mode", "raw")),
        window=int(WAVE_SEQ.get("window", 45)),
        n_splits=int(WAVE_SEQ.get("n_splits", 5)),
        seed=int(WAVE_SEQ.get("seed", 42)),
        params=params,
        save_dir=str(cand_dir),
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


def data(mode: str = "deterministic") -> None:
    from src.data.download_dataset import download_and_extract
    from src.data.generate_data import generateData
    from src.data.generate_sequences import generate_sequences

    print("\n--- Preparing dataset ---")
    download_and_extract()
    generateData(data=mode)
    if mode != "no_feat":
        generate_sequences()


def serve(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    from src.api import app

    uvicorn.run(app, host=host, port=port)


def tune(model_key: str = DEFAULT_TUNE_MODEL):
    cfg = MODELS[model_key]
    if "tuner" not in cfg:
        raise SystemExit(
            f"'{model_key}' has no tuner. Configure its settings in config.yaml instead."
        )
    cls = _load_class(*cfg["tuner"])
    kwargs = cfg["tune_kwargs"]() if "tune_kwargs" in cfg else {}
    print(f"\n--- Tuning {model_key} ---")
    cls().run(**kwargs)


def train(model_key: str = DEFAULT_MODEL):
    cfg = MODELS[model_key]
    print(f"\n--- Training {model_key} ---")
    if "train_fn" in cfg:
        cfg["train_fn"]()
        return
    cls = _load_class(*cfg["trainer"])
    cls().train()


def run(model_key: str = DEFAULT_MODEL):
    if "tuner" in MODELS[model_key]:
        tune(model_key)
    train(model_key)
    evaluate(model_key)


def evaluate(model_key: str = DEFAULT_EVAL_MODEL):
    import src.evaluate as ev

    print(f"\n--- Evaluating {model_key} ---")
    if model_key == "all":
        ev.evaluate_all()
    else:
        if model_key not in ev.EVAL_CONFIG:
            raise SystemExit(
                f"'{model_key}' not in EVAL_CONFIG. Choose from: {', '.join(ev.EVAL_CONFIG)}"
            )
        data_cache: dict = {}
        model_cache: dict = {}
        cv_f1 = ev.promote_candidate(model_key, data_cache=data_cache, model_cache=model_cache)
        prod_path = ev.EVAL_CONFIG[model_key]["model_path"]
        import os

        if cv_f1 is None and not os.path.exists(prod_path):
            raise FileNotFoundError(
                f"No production artifact for '{model_key}' at '{prod_path}' after candidate check."
            )
        test_res = ev.evaluate_model(
            model_key, split="test", data_cache=data_cache, model_cache=model_cache
        )
        if cv_f1 is None:
            cv_f1 = ev.evaluate_model(
                model_key, split="cv", data_cache=data_cache, model_cache=model_cache
            )["f1_macro"]
        ev.update_metrics_file(model_key, test_res, cv_f1)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        prog="pipeline",
        description="Prepare data, tune, train, evaluate, and serve ECG classification models.",
    )
    parser.add_argument("command", choices=["data", "tune", "train", "run", "evaluate", "serve"])
    parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help=f"Model to use: {', '.join(MODELS)} or 'all'",
    )
    parser.add_argument(
        "--mode",
        default="deterministic",
        choices=["deterministic", "no_feat", "feat", "all"],
        help="Dataset generation mode for 'data' (default: deterministic)",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Bind host for 'serve' (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port for 'serve' (default: 8000)",
    )
    args = parser.parse_args(argv)

    if args.command == "data":
        if args.model is not None:
            parser.error("'data' does not accept a model argument.")
        data(mode=args.mode)
        return

    if args.command == "serve":
        if args.model is not None:
            parser.error("'serve' does not accept a model argument.")
        serve(host=args.host, port=args.port)
        return

    if args.command == "evaluate":
        evaluate(args.model or DEFAULT_EVAL_MODEL)
        return

    default_target = DEFAULT_TUNE_MODEL if args.command == "tune" else DEFAULT_MODEL
    target = args.model or default_target
    if target != "all" and target not in MODELS:
        parser.error(f"Unknown model '{target}'. Choose from: {', '.join(MODELS)} or 'all'")

    if target == "all":
        keys = (
            [k for k, v in MODELS.items() if "tuner" in v]
            if args.command == "tune"
            else list(MODELS)
        )
    else:
        keys = [target]

    action = {"tune": tune, "train": train, "run": run}[args.command]
    for key in keys:
        action(key)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.models.datasets import BeatDataset, make_dataloader
from src.models.engine import evaluate_loader, fit, resolve_device, seed_everything
from src.models.factory import build_model
from src.models.losses import FocalLoss, class_weights_tensor
from src.tracking import (
    clearml_log_metrics,
    clearml_log_params,
    finish_clearml,
    init_clearml,
)

DEFAULT_TRAIN_CSV = "data/processed/feat/mitbih_train_features.csv"
DEFAULT_CV_CSV = "data/processed/feat/mitbih_cv_features.csv"
DEFAULT_TEST_CSV = "data/processed/feat/mitbih_test_features.csv"
DEFAULT_CHECKPOINT_PATH = "src/saved_models/candidates/modelCNNMLP.pt"
METRICS_PATH = "src/saved_models/metrics/metrics.json"

DEFAULT_CNN_MLP_CONFIG: dict = {
    "filters": 64,
    "filter_multiplier": 2,
    "mlp_units": [512, 256, 128],
    "dropout": 0.1136,
    "gamma": 0.8394,
    "l2": 0.0001301,
    "learning_rate": 0.0001275,
    "epochs": 50,
    "batch_size": 128,
    "patience": 10,
}


def _load_baseline(model_type: str = "cnn_mlp") -> dict | None:
    path = Path(METRICS_PATH)
    if not path.exists():
        return None
    with path.open() as f:
        data = json.load(f)
    return data.get(model_type)


def _print_summary(
    best_epoch: int,
    cv_metrics: dict[str, float],
    test_metrics: dict[str, float] | None,
    checkpoint_path: str | None,
) -> None:
    print(
        f"\n[cnn_mlp] best_epoch={best_epoch} checkpoint={checkpoint_path}\n"
        f"  CV   - f1_macro={cv_metrics['f1_macro']:.4f} "
        f"(N={cv_metrics['f1_N']:.4f} S={cv_metrics['f1_S']:.4f} V={cv_metrics['f1_V']:.4f}) "
        f"acc={cv_metrics['accuracy']:.4f}"
    )
    if test_metrics is not None:
        print(
            f"  Test - f1_macro={test_metrics['f1_macro']:.4f} "
            f"(N={test_metrics['f1_N']:.4f} S={test_metrics['f1_S']:.4f} V={test_metrics['f1_V']:.4f}) "
            f"acc={test_metrics['accuracy']:.4f}"
        )
    baseline = _load_baseline("cnn_mlp")
    if baseline is not None:
        print(
            f"  Saved baseline - CV f1_macro={baseline.get('cv_f1_macro', float('nan')):.4f} | "
            f"Test f1_macro={baseline.get('f1_macro', float('nan')):.4f} "
            f"(N={baseline.get('f1_N', float('nan')):.4f} "
            f"S={baseline.get('f1_S', float('nan')):.4f} "
            f"V={baseline.get('f1_V', float('nan')):.4f}) "
            f"acc={baseline.get('accuracy', float('nan')):.4f}"
        )


def train_cnn_mlp(
    *,
    train_csv: str | Path = DEFAULT_TRAIN_CSV,
    cv_csv: str | Path = DEFAULT_CV_CSV,
    test_csv: str | Path = DEFAULT_TEST_CSV,
    params: dict | None = None,
    seed: int = 42,
    device: str | None = None,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    eval_test: bool = True,
    verbose: bool = True,
) -> dict:
    cfg = dict(DEFAULT_CNN_MLP_CONFIG)
    if params:
        cfg.update(params)

    seed_everything(seed)
    target_device = resolve_device(device)
    pin_memory = target_device.type == "cuda"

    train_ds = BeatDataset.from_csv(train_csv)
    val_ds = BeatDataset.from_csv(cv_csv)

    train_loader = make_dataloader(
        train_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        seed=seed,
        pin_memory=pin_memory,
    )
    val_loader = make_dataloader(
        val_ds,
        batch_size=512,
        shuffle=False,
        pin_memory=pin_memory,
    )

    signal_len = int(train_ds.x_signal.shape[-1])
    n_tab = int(train_ds.x_tab.shape[1])
    model_config = {
        "signal_len": signal_len,
        "n_tab": n_tab,
        "num_classes": 3,
        "filters": int(cfg["filters"]),
        "filter_multiplier": int(cfg["filter_multiplier"]),
        "mlp_units": [int(u) for u in cfg["mlp_units"]],
        "dropout": float(cfg["dropout"]),
        "bn_eps": 1e-3,
        "bn_momentum": 0.01,
    }
    model = build_model("cnn_mlp", model_config)

    cw = class_weights_tensor(train_ds.y, device=target_device)
    loss_fn = FocalLoss(gamma=float(cfg["gamma"]), weight=cw)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=2.0 * float(cfg["l2"]),
    )

    if verbose:
        print(f"Training cnn_mlp on {target_device} (seed={seed}) with config: {cfg}")

    task = init_clearml("cnn_mlp_training", tags=["cnn_mlp"])
    if task is not None:
        clearml_log_params(
            {**cfg, "seed": seed, "signal_len": signal_len, "n_tab": n_tab}, task=task
        )

    test_metrics: dict[str, float] | None = None
    failed = False
    try:
        result = fit(
            model,
            train_loader,
            val_loader,
            optimizer,
            loss_fn,
            epochs=int(cfg["epochs"]),
            device=target_device,
            center_idx=None,
            dual_input=True,
            patience=int(cfg["patience"]),
            checkpoint_path=Path(checkpoint_path),
            model_type="cnn_mlp",
            model_config=model_config,
            verbose=verbose,
            clearml_task=task,
        )

        if eval_test and Path(test_csv).exists():
            test_ds = BeatDataset.from_csv(test_csv, signal_len=signal_len)
            test_loader = make_dataloader(
                test_ds,
                batch_size=512,
                shuffle=False,
                pin_memory=pin_memory,
            )
            test_metrics = evaluate_loader(
                model,
                test_loader,
                target_device,
                center_idx=None,
                dual_input=True,
                loss_fn=None,
            )

        if task is not None:
            logged = {f"val_{k}": v for k, v in result.best_metrics.items()}
            if test_metrics is not None:
                logged.update({f"test_{k}": v for k, v in test_metrics.items()})
            clearml_log_metrics(logged, task=task)
    except BaseException:
        failed = True
        raise
    finally:
        finish_clearml(task, failed=failed)

    if verbose:
        _print_summary(result.best_epoch, result.best_metrics, test_metrics, result.checkpoint_path)

    return {
        "model_type": "cnn_mlp",
        "best_epoch": result.best_epoch,
        "cv_metrics": result.best_metrics,
        "test_metrics": test_metrics,
        "checkpoint_path": result.checkpoint_path,
        "model_config": model_config,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CNN-MLP on ECG beat CSVs.")
    parser.add_argument("--train-csv", default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--cv-csv", default=DEFAULT_CV_CSV)
    parser.add_argument("--test-csv", default=DEFAULT_TEST_CSV)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--l2", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-path", default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--no-test", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "gamma": args.gamma,
        "l2": args.l2,
        "dropout": args.dropout,
        "patience": args.patience,
    }
    params = {k: v for k, v in overrides.items() if v is not None}
    return train_cnn_mlp(
        train_csv=args.train_csv,
        cv_csv=args.cv_csv,
        test_csv=args.test_csv,
        params=params,
        seed=args.seed,
        device=args.device,
        checkpoint_path=args.save_path,
        eval_test=not args.no_test,
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from src.models.datasets import EcgWindowDataset, make_dataloader
from src.models.engine import evaluate_loader, fit, resolve_device, seed_everything
from src.models.factory import build_model
from src.models.losses import SequenceCrossEntropyLoss, class_weights_tensor
from src.tracking import (
    clearml_log_metrics,
    clearml_log_params,
    finish_clearml,
    init_clearml,
)

DEFAULT_SEQ_DIR = "data/processed/seq"
DEFAULT_CANDIDATES_DIR = "src/saved_models/candidates"
METRICS_PATH = "src/saved_models/metrics/metrics.json"

DEFAULT_CONFIGS: dict[str, dict] = {
    "tcn": {
        "filters": 64,
        "kernel_size": 3,
        "num_blocks": 4,
        "dropout": 0.2,
        "learning_rate": 1e-3,
        "epochs": 50,
        "batch_size": 256,
        "patience": 10,
    },
    "transformer": {
        "d_model": 32,
        "num_heads": 2,
        "ff_dim": 128,
        "num_blocks": 1,
        "dropout": 0.2115,
        "learning_rate": 0.002489,
        "epochs": 50,
        "batch_size": 256,
        "patience": 10,
    },
    "seq2seq": {
        "units1": 216,
        "units2": 69,
        "dense_units": 26,
        "dropout": 0.2498,
        "learning_rate": 0.0005581,
        "epochs": 50,
        "batch_size": 128,
        "patience": 10,
    },
}

DEFAULT_CHECKPOINT_NAMES: dict[str, str] = {
    "tcn": "modelTCN.pt",
    "transformer": "modelTransformer.pt",
    "seq2seq": "modelSeq2Seq.pt",
}


def build_sequence_model(
    model_type: str,
    n_features: int,
    params: dict,
) -> tuple[nn.Module, dict]:
    if model_type == "tcn":
        model_config = {
            "n_features": int(n_features),
            "filters": int(params["filters"]),
            "kernel_size": int(params["kernel_size"]),
            "num_blocks": int(params["num_blocks"]),
            "dropout": float(params["dropout"]),
            "num_classes": int(params.get("num_classes", 3)),
            "head_units": int(params.get("head_units", 32)),
        }
        return build_model(model_type, model_config), model_config

    if model_type == "transformer":
        model_config = {
            "n_features": int(n_features),
            "d_model": int(params["d_model"]),
            "num_heads": int(params["num_heads"]),
            "ff_dim": int(params["ff_dim"]),
            "num_blocks": int(params["num_blocks"]),
            "dropout": float(params["dropout"]),
            "num_classes": int(params.get("num_classes", 3)),
            "head_units": int(params.get("head_units", 32)),
            "max_len": int(params.get("max_len", 512)),
            "layer_norm_eps": float(params.get("layer_norm_eps", 1e-3)),
        }
        return build_model(model_type, model_config), model_config

    if model_type == "seq2seq":
        model_config = {
            "n_features": int(n_features),
            "units1": int(params["units1"]),
            "units2": int(params["units2"]),
            "dense_units": int(params["dense_units"]),
            "dropout": float(params["dropout"]),
            "num_classes": int(params.get("num_classes", 3)),
        }
        return build_model(model_type, model_config), model_config

    raise ValueError(
        f"Unknown model_type '{model_type}'. Expected one of: tcn, transformer, seq2seq."
    )


def _load_baseline(model_type: str) -> dict | None:
    path = Path(METRICS_PATH)
    if not path.exists():
        return None
    with path.open() as f:
        data = json.load(f)
    return data.get(model_type)


def _print_summary(
    model_type: str,
    best_epoch: int,
    cv_metrics: dict[str, float],
    test_metrics: dict[str, float] | None,
    checkpoint_path: str | None,
) -> None:
    print(
        f"\n[{model_type}] best_epoch={best_epoch} checkpoint={checkpoint_path}\n"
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
    baseline = _load_baseline(model_type)
    if baseline is not None:
        print(
            f"  Saved baseline - CV f1_macro={baseline.get('cv_f1_macro', float('nan')):.4f} | "
            f"Test f1_macro={baseline.get('f1_macro', float('nan')):.4f} "
            f"(N={baseline.get('f1_N', float('nan')):.4f} "
            f"S={baseline.get('f1_S', float('nan')):.4f} "
            f"V={baseline.get('f1_V', float('nan')):.4f}) "
            f"acc={baseline.get('accuracy', float('nan')):.4f}"
        )


def train_sequence_model(
    model_type: str,
    *,
    seq_dir: str | Path = DEFAULT_SEQ_DIR,
    params: dict | None = None,
    seed: int = 42,
    device: str | None = None,
    checkpoint_path: str | Path | None = None,
    eval_test: bool = True,
    verbose: bool = True,
) -> dict:
    if model_type not in DEFAULT_CONFIGS:
        raise ValueError(
            f"Unknown model_type '{model_type}'. Expected one of: tcn, transformer, seq2seq."
        )

    cfg = dict(DEFAULT_CONFIGS[model_type])
    if params:
        cfg.update(params)

    seed_everything(seed)
    target_device = resolve_device(device)
    pin_memory = target_device.type == "cuda"

    train_ds = EcgWindowDataset.from_npy(seq_dir, "train")
    val_ds = EcgWindowDataset.from_npy(seq_dir, "cv")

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

    n_features = int(train_ds.X.shape[2])
    center_idx = int(train_ds.X.shape[1]) // 2
    model, model_config = build_sequence_model(model_type, n_features, cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["learning_rate"]))

    out_path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else Path(DEFAULT_CANDIDATES_DIR) / DEFAULT_CHECKPOINT_NAMES[model_type]
    )

    cw = class_weights_tensor(train_ds.y_center, device=target_device)
    loss_fn = SequenceCrossEntropyLoss(weight=cw)

    if verbose:
        print(f"Training {model_type} on {target_device} (seed={seed}) with config: {cfg}")

    task = init_clearml(f"{model_type}_training", tags=[model_type])
    if task is not None:
        clearml_log_params({**cfg, "seed": seed, "n_features": n_features}, task=task)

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
            center_idx=center_idx,
            patience=int(cfg["patience"]),
            grad_clip=cfg.get("grad_clip"),
            checkpoint_path=out_path,
            model_type=model_type,
            model_config=model_config,
            verbose=verbose,
            clearml_task=task,
        )

        if eval_test and (Path(seq_dir) / "test_X.npy").exists():
            test_ds = EcgWindowDataset.from_npy(seq_dir, "test")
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
                center_idx=center_idx,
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
        _print_summary(
            model_type,
            result.best_epoch,
            result.best_metrics,
            test_metrics,
            result.checkpoint_path,
        )

    return {
        "model_type": model_type,
        "best_epoch": result.best_epoch,
        "cv_metrics": result.best_metrics,
        "test_metrics": test_metrics,
        "checkpoint_path": result.checkpoint_path,
        "model_config": model_config,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train TCN, Transformer, or Seq2Seq BiLSTM on ECG windows."
    )
    parser.add_argument("--model", required=True, choices=["tcn", "transformer", "seq2seq"])
    parser.add_argument("--seq-dir", default=DEFAULT_SEQ_DIR)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-path", default=None)
    parser.add_argument("--no-test", action="store_true")
    parser.add_argument("--filters", type=int, default=None)
    parser.add_argument("--kernel-size", type=int, default=None)
    parser.add_argument("--num-blocks", type=int, default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--ff-dim", type=int, default=None)
    parser.add_argument("--units1", type=int, default=None)
    parser.add_argument("--units2", type=int, default=None)
    parser.add_argument("--dense-units", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "dropout": args.dropout,
        "patience": args.patience,
        "grad_clip": args.grad_clip,
        "filters": args.filters,
        "kernel_size": args.kernel_size,
        "num_blocks": args.num_blocks,
        "d_model": args.d_model,
        "num_heads": args.num_heads,
        "ff_dim": args.ff_dim,
        "units1": args.units1,
        "units2": args.units2,
        "dense_units": args.dense_units,
    }
    params = {k: v for k, v in overrides.items() if v is not None}
    return train_sequence_model(
        args.model,
        seq_dir=args.seq_dir,
        params=params,
        seed=args.seed,
        device=args.device,
        checkpoint_path=args.save_path,
        eval_test=not args.no_test,
    )


if __name__ == "__main__":
    main()

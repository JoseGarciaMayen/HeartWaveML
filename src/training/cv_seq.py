from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data.cv import VALID_FEATURE_MODES, iter_sequence_folds, load_ds1_dataset
from src.models.datasets import EcgWindowDataset, make_dataloader
from src.models.engine import (
    compute_metrics,
    fit,
    predict_logits,
    resolve_device,
    save_checkpoint,
    seed_everything,
)
from src.models.losses import build_sequence_loss
from src.training.train_seq import DEFAULT_CONFIGS, build_sequence_model

METRIC_KEYS = ("f1_macro", "f1_N", "f1_S", "f1_V", "accuracy")
DEFAULT_TRAIN_CONTROLS: dict[str, str | float] = {
    "loss": "ce",
    "weight_power": 1.0,
    "focal_gamma": 2.0,
    "label_smoothing": 0.0,
    "loss_scope": "seq",
    "optimizer": "adam",
    "weight_decay": 0.0,
    "scheduler": "none",
}


def _build_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    opt_name = str(cfg["optimizer"])
    lr = float(cfg["learning_rate"])
    weight_decay = float(cfg["weight_decay"])
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer '{opt_name}'. Expected one of: adam, adamw.")


def _build_scheduler(optimizer: torch.optim.Optimizer, cfg: dict):
    sched_name = str(cfg["scheduler"])
    if sched_name == "none":
        return None
    if sched_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(int(cfg["epochs"]), 1),
            eta_min=float(cfg["learning_rate"]) * 0.01,
        )
    if sched_name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=4,
        )
    raise ValueError(f"Unknown scheduler '{sched_name}'. Expected one of: none, cosine, plateau.")


def _print_cv_summary(
    model_type: str,
    window: int,
    n_splits: int,
    fold_results: list[dict],
    fold_mean: dict[str, float],
    fold_std: dict[str, float],
    oof_metrics: dict[str, float],
    save_dir: Path | None,
    feature_mode: str = "base",
) -> None:
    print(
        f"\n=== DS1 {n_splits}-Fold Patient-Wise CV: {model_type} "
        f"(W={window}, features={feature_mode}) ==="
    )
    for fr in fold_results:
        m = fr["metrics"]
        recs = ",".join(fr["val_records"])
        print(
            f"  Fold {fr['fold']} (ep={fr['best_epoch']:2d}, "
            f"N={fr['n_N']:5d}, S={fr['n_S']:3d}, V={fr['n_V']:4d}, recs=[{recs}]): "
            f"f1_macro={m['f1_macro']:.4f} "
            f"(N={m['f1_N']:.4f} S={m['f1_S']:.4f} V={m['f1_V']:.4f}) "
            f"acc={m['accuracy']:.4f}"
        )
    print(
        f"  Fold Mean +- Std: "
        f"f1_macro={fold_mean['f1_macro']:.4f} +- {fold_std['f1_macro']:.4f} | "
        f"N={fold_mean['f1_N']:.4f} +- {fold_std['f1_N']:.4f} | "
        f"S={fold_mean['f1_S']:.4f} +- {fold_std['f1_S']:.4f} | "
        f"V={fold_mean['f1_V']:.4f} +- {fold_std['f1_V']:.4f} | "
        f"acc={fold_mean['accuracy']:.4f} +- {fold_std['accuracy']:.4f}"
    )
    print(
        f"  Pooled OOF:       "
        f"f1_macro={oof_metrics['f1_macro']:.4f} "
        f"(N={oof_metrics['f1_N']:.4f} S={oof_metrics['f1_S']:.4f} V={oof_metrics['f1_V']:.4f}) "
        f"acc={oof_metrics['accuracy']:.4f}"
    )
    if save_dir is not None:
        print(f"  Saved CV artifacts to: {save_dir}")


def run_sequence_cv(
    model_type: str,
    *,
    interim_path: str | Path | None = None,
    feature_mode: str = "base",
    window: int = 45,
    n_splits: int = 5,
    params: dict | None = None,
    seed: int = 42,
    device: str | None = None,
    save_dir: str | Path | None = None,
    save_folds: bool = False,
    verbose: bool = True,
    fold_verbose: bool = False,
) -> dict:
    if save_folds and save_dir is None:
        raise ValueError("save_folds=True requires save_dir to be set.")
    if model_type not in DEFAULT_CONFIGS:
        expected = ", ".join(sorted(DEFAULT_CONFIGS))
        raise ValueError(f"Unknown model_type '{model_type}'. Expected one of: {expected}.")

    cfg = {**DEFAULT_CONFIGS[model_type], **DEFAULT_TRAIN_CONTROLS}
    if params:
        cfg.update(params)

    loss_scope = str(cfg["loss_scope"])
    if loss_scope not in {"seq", "center"}:
        raise ValueError(f"Unknown loss_scope '{loss_scope}'. Expected one of: seq, center.")
    opt_name = str(cfg["optimizer"])
    if opt_name not in {"adam", "adamw"}:
        raise ValueError(f"Unknown optimizer '{opt_name}'. Expected one of: adam, adamw.")
    sched_name = str(cfg["scheduler"])
    if sched_name not in {"none", "cosine", "plateau"}:
        raise ValueError(
            f"Unknown scheduler '{sched_name}'. Expected one of: none, cosine, plateau."
        )
    use_seq_targets = loss_scope == "seq"

    target_device = resolve_device(device)
    pin_memory = target_device.type == "cuda"
    center_idx = window // 2

    X_raw, y, records, feature_cols = load_ds1_dataset(interim_path, feature_mode=feature_mode)

    fold_results: list[dict] = []
    oof_logits_list: list[np.ndarray] = []
    oof_y_list: list[np.ndarray] = []
    oof_records_list: list[np.ndarray] = []
    oof_folds_list: list[np.ndarray] = []

    for fold in iter_sequence_folds(X_raw, y, records, window=window, n_splits=n_splits):
        fold_seed = seed + fold.fold
        seed_everything(fold_seed)

        train_ds = EcgWindowDataset(
            fold.X_train,
            fold.y_train_center,
            y_seq=fold.y_train_seq if use_seq_targets else None,
        )
        val_ds = EcgWindowDataset(
            fold.X_val,
            fold.y_val_center,
            y_seq=fold.y_val_seq if use_seq_targets else None,
        )

        train_loader = make_dataloader(
            train_ds,
            batch_size=int(cfg["batch_size"]),
            shuffle=True,
            seed=fold_seed,
            pin_memory=pin_memory,
        )
        val_loader = make_dataloader(
            val_ds,
            batch_size=512,
            shuffle=False,
            pin_memory=pin_memory,
        )

        n_features = int(fold.X_train.shape[2])
        model, model_config = build_sequence_model(model_type, n_features, cfg)
        loss_fn = build_sequence_loss(
            str(cfg["loss"]),
            train_ds.y_center,
            device=target_device,
            weight_power=float(cfg["weight_power"]),
            focal_gamma=float(cfg["focal_gamma"]),
            label_smoothing=float(cfg["label_smoothing"]),
        )
        optimizer = _build_optimizer(model, cfg)
        scheduler = _build_scheduler(optimizer, cfg)

        if verbose:
            print(
                f"\n[CV {fold.fold + 1}/{n_splits}] {model_type} on {target_device} "
                f"(val_recs={fold.val_records}, n_train={len(train_ds)}, n_val={len(val_ds)})"
            )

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
            scheduler=scheduler,
            checkpoint_path=None,
            model_type=model_type,
            model_config=model_config,
            verbose=fold_verbose,
        )

        if save_folds and save_dir is not None:
            assert fold.scaler is not None
            save_checkpoint(
                Path(save_dir) / "folds" / f"fold_{fold.fold}.pt",
                model,
                model_type=model_type,
                config=model_config,
                best_f1_macro=result.best_f1_macro,
                epoch=result.best_epoch,
                extra={
                    "fold": int(fold.fold),
                    "train_records": list(fold.train_records),
                    "val_records": list(fold.val_records),
                    "feature_mode": str(feature_mode),
                    "feature_cols": list(feature_cols),
                    "window": int(window),
                    "scaler_mean": fold.scaler.mean_.astype(float).tolist(),
                    "scaler_scale": fold.scaler.scale_.astype(float).tolist(),
                },
            )

        val_logits, val_y = predict_logits(model, val_loader, target_device, center_idx=center_idx)
        metrics = compute_metrics(val_y, np.argmax(val_logits, axis=1))
        counts = np.bincount(val_y, minlength=3)

        fold_results.append(
            {
                "fold": int(fold.fold),
                "val_records": list(fold.val_records),
                "n_val": int(len(val_y)),
                "n_N": int(counts[0]),
                "n_S": int(counts[1]),
                "n_V": int(counts[2]),
                "best_epoch": int(result.best_epoch),
                "metrics": {k: float(metrics[k]) for k in METRIC_KEYS},
            }
        )
        oof_logits_list.append(val_logits)
        oof_y_list.append(val_y)
        oof_records_list.append(np.asarray(fold.val_beat_records, dtype=str))
        oof_folds_list.append(np.full(len(val_y), fold.fold, dtype=np.int64))

        del model, optimizer, scheduler, train_ds, val_ds, train_loader, val_loader
        if target_device.type == "cuda":
            torch.cuda.empty_cache()

    oof_logits = np.concatenate(oof_logits_list, axis=0)
    oof_y = np.concatenate(oof_y_list, axis=0)
    oof_records = np.concatenate(oof_records_list, axis=0)
    oof_folds = np.concatenate(oof_folds_list, axis=0)

    oof_metrics = {
        k: float(v) for k, v in compute_metrics(oof_y, np.argmax(oof_logits, axis=1)).items()
    }
    fold_mean = {k: float(np.mean([fr["metrics"][k] for fr in fold_results])) for k in METRIC_KEYS}
    fold_std = {
        k: float(np.std([fr["metrics"][k] for fr in fold_results], ddof=0)) for k in METRIC_KEYS
    }

    out_dir = Path(save_dir) if save_dir is not None else None
    summary = {
        "model_type": model_type,
        "feature_mode": str(feature_mode),
        "n_features": int(X_raw.shape[1]),
        "window": int(window),
        "n_splits": int(n_splits),
        "seed": int(seed),
        "params": dict(cfg),
        "n_oof": int(len(oof_y)),
        "fold_mean": fold_mean,
        "fold_std": fold_std,
        "oof_metrics": oof_metrics,
        "folds": fold_results,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "cv_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        np.savez_compressed(
            out_dir / "oof_predictions.npz",
            logits=oof_logits,
            y_true=oof_y,
            records=oof_records,
            folds=oof_folds,
        )

    if verbose:
        _print_cv_summary(
            model_type,
            window,
            n_splits,
            fold_results,
            fold_mean,
            fold_std,
            oof_metrics,
            out_dir,
            feature_mode=feature_mode,
        )

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run patient-wise GroupKFold cross-validation on DS1 for sequence models."
    )
    parser.add_argument("--model", required=True, choices=["tcn", "transformer", "seq2seq"])
    parser.add_argument("--interim-path", default=None)
    parser.add_argument(
        "--feature-mode",
        choices=list(VALID_FEATURE_MODES),
        default="base",
    )
    parser.add_argument("--window", type=int, default=45)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--loss", choices=["ce", "focal"], default=None)
    parser.add_argument("--weight-power", type=float, default=None)
    parser.add_argument("--focal-gamma", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--loss-scope", choices=["seq", "center"], default=None)
    parser.add_argument("--optimizer", choices=["adam", "adamw"], default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--scheduler", choices=["none", "cosine", "plateau"], default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--save-folds", action="store_true")
    parser.add_argument("--fold-verbose", action="store_true")
    parser.add_argument("--quiet", action="store_true")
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
        "loss": args.loss,
        "weight_power": args.weight_power,
        "focal_gamma": args.focal_gamma,
        "label_smoothing": args.label_smoothing,
        "loss_scope": args.loss_scope,
        "optimizer": args.optimizer,
        "weight_decay": args.weight_decay,
        "scheduler": args.scheduler,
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
    return run_sequence_cv(
        args.model,
        interim_path=args.interim_path,
        feature_mode=args.feature_mode,
        window=args.window,
        n_splits=args.n_splits,
        params=params,
        seed=args.seed,
        device=args.device,
        save_dir=args.save_dir,
        save_folds=args.save_folds,
        verbose=not args.quiet,
        fold_verbose=args.fold_verbose,
    )


if __name__ == "__main__":
    main()

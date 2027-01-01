from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch

from src.data.cv import (
    iter_wave_sequence_folds,
    load_ds1_beat_subclasses,
    load_ds1_wave_dataset,
)
from src.data.patient_features import (
    TEMPLATE_FEATURE_NAMES,
    VALID_PATIENT_FEATURE_MODES,
    VALID_WAVE_MODES,
)
from src.models.datasets import WaveSeqBatchLoader
from src.models.engine import (
    compute_metrics,
    fit,
    predict_logits,
    resolve_device,
    save_checkpoint,
    seed_everything,
)
from src.models.factory import build_model
from src.models.losses import build_sequence_loss
from src.models.wave_seq import MF_SUBCLASSES_11, compute_inmodel_mf_templates
from src.tracking import (
    clearml_log_metrics,
    clearml_log_params,
    finish_clearml,
    init_clearml,
)
from src.training.cv_seq import (
    METRIC_KEYS,
    _build_optimizer,
    _build_scheduler,
    _print_cv_summary,
)

DEFAULT_WAVE_SEQ_CONFIG: dict[str, int | float | str | bool] = {
    "wave_dim": 48,
    "tab_dim": 48,
    "temporal_type": "tcn",
    "kernel_size": 3,
    "num_heads": 4,
    "ff_dim": 192,
    "dropout": 0.2,
    "head_units": 48,
    "learning_rate": 1e-3,
    "epochs": 35,
    "batch_size": 64,
    "val_batch_size": 256,
    "train_stride": 4,
    "patience": 10,
    "grad_clip": 1.0,
    "loss": "ce",
    "weight_power": 0.5,
    "focal_gamma": 2.0,
    "label_smoothing": 0.0,
    "loss_scope": "seq",
    "optimizer": "adamw",
    "weight_decay": 1e-2,
    "scheduler": "cosine",
    "use_amp": True,
    "ref_drop_prob": 0.0,
    "ref_shift_prob": 0.0,
    "s_burst_prob": 0.0,
    "use_matched_filter": False,
    "mf_channels": 11,
    "mf_kernel_size": 32,
}


def run_wave_sequence_cv(
    temporal_type: str = "tcn",
    *,
    interim_path: str | Path | None = None,
    feature_mode: str = "patient_rel",
    wave_mode: str = "raw",
    window: int = 31,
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
    if temporal_type not in {"tcn", "transformer", "bilstm"}:
        raise ValueError(
            f"Unknown temporal_type '{temporal_type}'. Expected one of: tcn, transformer, bilstm."
        )

    cfg: dict = {
        **DEFAULT_WAVE_SEQ_CONFIG,
        "temporal_type": temporal_type,
        "temporal_blocks": 4 if temporal_type == "tcn" else 2,
    }
    if params:
        cfg.update(params)
    cfg["temporal_type"] = temporal_type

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

    if wave_mode not in VALID_WAVE_MODES:
        expected = ", ".join(VALID_WAVE_MODES)
        raise ValueError(f"Unknown wave_mode '{wave_mode}'. Expected one of: {expected}.")

    ref_drop_prob = float(cfg["ref_drop_prob"])
    ref_shift_prob = float(cfg["ref_shift_prob"])
    s_burst_prob = float(cfg["s_burst_prob"])
    use_ref_or_burst = ref_drop_prob > 0.0 or ref_shift_prob > 0.0 or s_burst_prob > 0.0
    use_matched_filter = bool(cfg.get("use_matched_filter", False))
    mf_channels = int(cfg.get("mf_channels", 11))
    mf_kernel_size = int(cfg.get("mf_kernel_size", 32))
    if use_matched_filter and mf_channels != len(MF_SUBCLASSES_11):
        raise ValueError(
            f"Template-initialized matched filter requires mf_channels={len(MF_SUBCLASSES_11)}, "
            f"got {mf_channels}."
        )

    use_seq_targets = loss_scope == "seq"
    use_amp = bool(cfg["use_amp"])
    target_device = resolve_device(device)
    if target_device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    center_idx = window // 2

    X_wave, X_tab, y, records, feature_cols = load_ds1_wave_dataset(
        interim_path, feature_mode=feature_mode, wave_mode=wave_mode
    )
    ds1_subclasses = (
        load_ds1_beat_subclasses(interim_path, records=records) if use_matched_filter else None
    )
    if use_matched_filter and ds1_subclasses is None:
        warnings.warn(
            "DS1 .atr subclass annotations unavailable; falling back to 3-class parent "
            "matched-filter templates.",
            UserWarning,
            stacklevel=2,
        )
    n_tab = int(X_tab.shape[1])
    in_channels = int(X_wave.shape[1])
    morph_rel_indices = [i for i, c in enumerate(feature_cols) if c.endswith("_rel")]
    tmpl_indices = (
        [feature_cols.index(c) for c in TEMPLATE_FEATURE_NAMES]
        if all(c in feature_cols for c in TEMPLATE_FEATURE_NAMES)
        else []
    )

    fold_results: list[dict] = []
    oof_logits_list: list[np.ndarray] = []
    oof_y_list: list[np.ndarray] = []
    oof_records_list: list[np.ndarray] = []
    oof_folds_list: list[np.ndarray] = []

    task = init_clearml(
        f"wave_seq_{temporal_type}_cv",
        tags=[f"wave_seq_{temporal_type}", feature_mode, wave_mode],
    )
    if task is not None:
        clearml_log_params(
            {
                **cfg,
                "feature_mode": str(feature_mode),
                "wave_mode": str(wave_mode),
                "window": int(window),
                "n_splits": int(n_splits),
                "seed": int(seed),
            },
            task=task,
        )

    failed = False
    try:
        for fold in iter_wave_sequence_folds(
            X_wave, X_tab, y, records, window=window, n_splits=n_splits
        ):
            fold_seed = seed + fold.fold
            seed_everything(fold_seed)

            assert fold.scaler is not None
            model_config = {
                "n_tab": n_tab,
                "in_channels": in_channels,
                "wave_dim": int(cfg["wave_dim"]),
                "tab_dim": int(cfg["tab_dim"]),
                "temporal_type": temporal_type,
                "temporal_blocks": int(cfg["temporal_blocks"]),
                "kernel_size": int(cfg["kernel_size"]),
                "num_heads": int(cfg["num_heads"]),
                "ff_dim": int(cfg["ff_dim"]),
                "dropout": float(cfg["dropout"]),
                "num_classes": 3,
                "head_units": int(cfg["head_units"]),
                "max_len": max(512, int(window)),
            }
            if use_matched_filter:
                model_config["use_matched_filter"] = True
                model_config["mf_channels"] = mf_channels
                model_config["mf_kernel_size"] = mf_kernel_size
            model = build_model("wave_seq", model_config).to(target_device)
            if use_matched_filter:
                assert fold.train_indices is not None
                tr_subs = None if ds1_subclasses is None else ds1_subclasses[fold.train_indices]
                templates = compute_inmodel_mf_templates(
                    fold.X_train_wave,
                    fold.y_train,
                    tr_subs,
                    kernel_size=mf_kernel_size,
                )
                model.init_mf_templates(templates)

            # Reset RNG before loaders and training so batch/dropout order is invariant to model init.
            seed_everything(fold_seed)
            train_loader = WaveSeqBatchLoader(
                fold.X_train_wave,
                fold.X_train_tab,
                fold.y_train,
                fold.train_window_idxs,
                batch_size=int(cfg["batch_size"]),
                device=target_device,
                shuffle=True,
                seed=fold_seed,
                use_seq_targets=use_seq_targets,
                stride=int(cfg["train_stride"]),
                ref_drop_prob=ref_drop_prob,
                ref_shift_prob=ref_shift_prob,
                morph_rel_indices=morph_rel_indices if use_ref_or_burst else None,
                tmpl_indices=tmpl_indices if use_ref_or_burst else None,
                scaler_mean=fold.scaler.mean_ if use_ref_or_burst else None,
                scaler_scale=fold.scaler.scale_ if use_ref_or_burst else None,
                s_burst_prob=s_burst_prob,
                beat_records=fold.train_beat_records if s_burst_prob > 0.0 else None,
                s_burst_invert_prob=float(cfg.get("s_burst_invert_prob", 0.75)),
            )
            val_loader = WaveSeqBatchLoader(
                fold.X_val_wave,
                fold.X_val_tab,
                fold.y_val,
                fold.val_window_idxs,
                batch_size=int(cfg["val_batch_size"]),
                device=target_device,
                shuffle=False,
                use_seq_targets=use_seq_targets,
                stride=1,
            )
            loss_fn = build_sequence_loss(
                str(cfg["loss"]),
                fold.y_train,
                device=target_device,
                weight_power=float(cfg["weight_power"]),
                focal_gamma=float(cfg["focal_gamma"]),
                label_smoothing=float(cfg["label_smoothing"]),
            )
            optimizer = _build_optimizer(model, cfg)
            scheduler = _build_scheduler(optimizer, cfg)

            if verbose:
                print(
                    f"\n[CV {fold.fold + 1}/{n_splits}] wave_seq_{temporal_type} on {target_device} "
                    f"(wave_mode={wave_mode}, in_ch={in_channels}, val_recs={fold.val_records}, "
                    f"n_train={len(fold.y_train)}, n_val={len(fold.y_val)}, "
                    f"stride={cfg['train_stride']})"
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
                dual_input=True,
                patience=int(cfg["patience"]),
                grad_clip=cfg.get("grad_clip"),
                scheduler=scheduler,
                use_amp=use_amp,
                checkpoint_path=None,
                model_type="wave_seq",
                model_config=model_config,
                verbose=fold_verbose,
                clearml_task=task,
                log_prefix=f"fold_{fold.fold}/",
            )

            if save_folds and save_dir is not None:
                assert fold.scaler is not None
                save_checkpoint(
                    Path(save_dir) / "folds" / f"fold_{fold.fold}.pt",
                    model,
                    model_type="wave_seq",
                    config=model_config,
                    best_f1_macro=result.best_f1_macro,
                    epoch=result.best_epoch,
                    extra={
                        "fold": int(fold.fold),
                        "train_records": list(fold.train_records),
                        "val_records": list(fold.val_records),
                        "feature_mode": str(feature_mode),
                        "wave_mode": str(wave_mode),
                        "feature_cols": list(feature_cols),
                        "window": int(window),
                        "scaler_mean": fold.scaler.mean_.astype(float).tolist(),
                        "scaler_scale": fold.scaler.scale_.astype(float).tolist(),
                    },
                )

            val_logits, val_y = predict_logits(
                model,
                val_loader,
                target_device,
                center_idx=center_idx,
                dual_input=True,
                use_amp=use_amp,
            )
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

            del model, optimizer, scheduler, train_loader, val_loader
            if target_device.type == "cuda":
                torch.cuda.empty_cache()

        oof_logits = np.concatenate(oof_logits_list, axis=0)
        oof_y = np.concatenate(oof_y_list, axis=0)
        oof_records = np.concatenate(oof_records_list, axis=0)
        oof_folds = np.concatenate(oof_folds_list, axis=0)

        oof_metrics = {
            k: float(v) for k, v in compute_metrics(oof_y, np.argmax(oof_logits, axis=1)).items()
        }
        fold_mean = {
            k: float(np.mean([fr["metrics"][k] for fr in fold_results])) for k in METRIC_KEYS
        }
        fold_std = {
            k: float(np.std([fr["metrics"][k] for fr in fold_results], ddof=0)) for k in METRIC_KEYS
        }

        if task is not None:
            clearml_log_metrics(
                {
                    **{f"oof_{k}": v for k, v in oof_metrics.items()},
                    **{f"fold_mean_{k}": v for k, v in fold_mean.items()},
                    **{f"fold_std_{k}": v for k, v in fold_std.items()},
                },
                task=task,
            )
    except BaseException:
        failed = True
        raise
    finally:
        finish_clearml(task, failed=failed)

    out_dir = Path(save_dir) if save_dir is not None else None
    summary = {
        "model_type": f"wave_seq_{temporal_type}",
        "feature_mode": str(feature_mode),
        "wave_mode": str(wave_mode),
        "n_features": n_tab,
        "in_channels": in_channels,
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
            f"wave_seq_{temporal_type}",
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
        description="Run patient-wise GroupKFold CV on DS1 for WaveSeqNet."
    )
    parser.add_argument("--temporal", choices=["tcn", "transformer", "bilstm"], default="tcn")
    parser.add_argument("--interim-path", default=None)
    parser.add_argument(
        "--feature-mode",
        choices=list(VALID_PATIENT_FEATURE_MODES),
        default="patient_rel",
    )
    parser.add_argument("--wave-mode", choices=list(VALID_WAVE_MODES), default="raw")
    parser.add_argument("--window", type=int, default=31)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--val-batch-size", type=int, default=None)
    parser.add_argument("--train-stride", type=int, default=None)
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
    parser.add_argument("--temporal-blocks", type=int, default=None)
    parser.add_argument("--wave-dim", type=int, default=None)
    parser.add_argument("--tab-dim", type=int, default=None)
    parser.add_argument("--ref-drop-prob", type=float, default=None)
    parser.add_argument("--ref-shift-prob", type=float, default=None)
    parser.add_argument("--s-burst-prob", type=float, default=None)
    parser.add_argument(
        "--matched-filter",
        dest="use_matched_filter",
        action="store_true",
        default=None,
    )
    parser.add_argument(
        "--no-matched-filter",
        dest="use_matched_filter",
        action="store_false",
    )
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--save-folds", action="store_true")
    parser.add_argument("--fold-verbose", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "val_batch_size": args.val_batch_size,
        "train_stride": args.train_stride,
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
        "temporal_blocks": args.temporal_blocks,
        "wave_dim": args.wave_dim,
        "tab_dim": args.tab_dim,
        "ref_drop_prob": args.ref_drop_prob,
        "ref_shift_prob": args.ref_shift_prob,
        "s_burst_prob": args.s_burst_prob,
        "use_matched_filter": args.use_matched_filter,
    }
    params = {k: v for k, v in overrides.items() if v is not None}
    if args.no_amp:
        params["use_amp"] = False

    return run_wave_sequence_cv(
        args.temporal,
        interim_path=args.interim_path,
        feature_mode=args.feature_mode,
        wave_mode=args.wave_mode,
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

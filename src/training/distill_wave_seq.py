from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from src.data.cv import (
    build_record_window_indices,
    iter_wave_sequence_folds,
    load_ds1_beat_subclasses,
    load_ds1_wave_dataset,
)
from src.data.patient_features import (
    TEMPLATE_FEATURE_NAMES,
    VALID_PATIENT_FEATURE_MODES,
    VALID_WAVE_MODES,
)
from src.data.splitter import DS2_RECORDS
from src.models.datasets import WaveSeqBatchLoader
from src.models.engine import (
    compute_metrics,
    evaluate_loader,
    predict_logits,
    resolve_device,
    save_checkpoint,
    seed_everything,
)
from src.models.factory import build_model, load_model
from src.models.losses import class_weights_tensor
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

DEFAULT_DISTILL_CONFIG: dict[str, int | float | str | bool | list[int]] = {
    "wave_channels": [16, 24, 32, 32],
    "wave_depthwise": False,
    "tcn_depthwise": False,
    "wave_dim": 24,
    "tab_dim": 24,
    "temporal_type": "transformer",
    "temporal_blocks": 2,
    "kernel_size": 3,
    "num_heads": 4,
    "ff_dim": 96,
    "dropout": 0.15,
    "head_units": 32,
    "max_len": 45,
    "learning_rate": 1e-3,
    "epochs": 35,
    "batch_size": 64,
    "val_batch_size": 256,
    "train_stride": 4,
    "patience": 10,
    "grad_clip": 1.0,
    "weight_power": 0.5,
    "label_smoothing": 0.0,
    "loss_scope": "seq",
    "optimizer": "adamw",
    "weight_decay": 1e-2,
    "scheduler": "cosine",
    "use_amp": True,
    "ref_drop_prob": 0.10,
    "ref_shift_prob": 0.05,
    "s_burst_prob": 0.15,
    "s_burst_invert_prob": 0.75,
    "kd_alpha": 0.5,
    "kd_temperature": 2.0,
    "student_tab_mode": "all",
    "use_matched_filter": False,
    "mf_channels": 11,
    "mf_kernel_size": 32,
}


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def select_student_tab_indices(
    feature_cols: list[str],
    student_tab_mode: str = "all",
) -> list[int] | None:
    """Return column indices kept by the student, or None to keep all features."""
    if student_tab_mode == "all":
        return None
    if student_tab_mode == "rr_only":
        indices = [i for i, c in enumerate(feature_cols) if c.endswith("_q80")]
        if len(indices) != 10:
            raise ValueError(f"Expected 10 *_q80 RR features for rr_only mode, got {len(indices)}.")
        return indices
    raise ValueError(
        f"Unknown student_tab_mode '{student_tab_mode}'. Expected one of: all, rr_only."
    )


class SequenceDistillationLoss(nn.Module):
    """Weighted CE + temperature-scaled KL distillation loss over (B, C) or (B, W, C) logits."""

    def __init__(
        self,
        weight: torch.Tensor | list[float] | None = None,
        *,
        kd_alpha: float = 0.5,
        temperature: float = 2.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if not (0.0 <= kd_alpha <= 1.0):
            raise ValueError(f"kd_alpha must be in [0.0, 1.0], got {kd_alpha}.")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0.0, got {temperature}.")
        self.kd_alpha = float(kd_alpha)
        self.temperature = float(temperature)
        self.label_smoothing = float(label_smoothing)
        if weight is not None:
            self.register_buffer("weight", torch.as_tensor(weight, dtype=torch.float32))
        else:
            self.weight = None

    def forward(
        self,
        student_logits: torch.Tensor,
        target: torch.Tensor,
        teacher_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        flat_s = student_logits.reshape(-1, student_logits.size(-1)).float()
        flat_y = target.reshape(-1).long()
        l_hard = F.cross_entropy(
            flat_s,
            flat_y,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
        )
        if self.kd_alpha == 0.0 or teacher_logits is None:
            return l_hard

        flat_t = teacher_logits.reshape(-1, teacher_logits.size(-1)).detach().float()
        temp = self.temperature
        log_p_s = F.log_softmax(flat_s / temp, dim=-1)
        log_p_t = F.log_softmax(flat_t / temp, dim=-1)
        p_t = log_p_t.exp()
        kl_tok = (p_t * (log_p_t - log_p_s)).sum(dim=-1) * (temp * temp)
        if self.weight is not None:
            tok_w = self.weight[flat_y]
            l_kd = (kl_tok * tok_w).sum() / tok_w.sum().clamp_min(1e-8)
        else:
            l_kd = kl_tok.mean()
        return (1.0 - self.kd_alpha) * l_hard + self.kd_alpha * l_kd


def _select_loss_logits(
    logits: torch.Tensor,
    y_target: torch.Tensor,
    center_idx: int | None,
) -> torch.Tensor:
    if center_idx is not None and logits.ndim == 3 and y_target.ndim == 1:
        return logits[:, center_idx, :]
    return logits


def _compute_teacher_logits(
    teachers: list[tuple[nn.Module, torch.Tensor | None, torch.Tensor | None]],
    xw: torch.Tensor,
    xt: torch.Tensor,
    *,
    amp_enabled: bool,
) -> torch.Tensor:
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_enabled):
        total: torch.Tensor | None = None
        for t_model, ratio, shift in teachers:
            xt_in = xt if (ratio is None or shift is None) else (xt * ratio + shift)
            t_out = t_model(xw, xt_in).float()
            total = t_out if total is None else (total + t_out)
        assert total is not None
        if len(teachers) > 1:
            total = total / float(len(teachers))
        return total


def train_one_epoch_distill(
    model: nn.Module,
    loader: WaveSeqBatchLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: SequenceDistillationLoss,
    device: str | torch.device,
    *,
    teachers: list[tuple[nn.Module, torch.Tensor | None, torch.Tensor | None]] | None = None,
    student_tab_indices: torch.Tensor | None = None,
    center_idx: int | None = None,
    grad_clip: float | None = None,
    use_amp: bool = False,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    target_device = resolve_device(device)
    amp_enabled = bool(use_amp and target_device.type == "cuda")
    model.train()
    use_kd = bool(teachers) and loss_fn.kd_alpha > 0.0

    total_loss_t = torch.zeros((), device=target_device, dtype=torch.float64)
    total_samples = 0

    for batch in loader:
        xw = batch[0].to(target_device, non_blocking=True)
        xt = batch[1].to(target_device, non_blocking=True)
        y_eval = batch[2].to(target_device, non_blocking=True)
        y_target = batch[3].to(target_device, non_blocking=True) if len(batch) >= 4 else y_eval

        teacher_logits: torch.Tensor | None = None
        if use_kd:
            assert teachers is not None
            t_raw = _compute_teacher_logits(teachers, xw, xt, amp_enabled=amp_enabled)
            teacher_logits = _select_loss_logits(t_raw, y_target, center_idx)

        xt_s = xt if student_tab_indices is None else xt.index_select(-1, student_tab_indices)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            s_raw = model(xw, xt_s)
            s_loss_logits = _select_loss_logits(s_raw, y_target, center_idx)
        loss = loss_fn(s_loss_logits, y_target, teacher_logits=teacher_logits)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        bsz = int(y_eval.size(0))
        total_loss_t += loss.detach().double() * bsz
        total_samples += bsz

    return float(total_loss_t.item()) / max(total_samples, 1)


def _build_student_model_config(
    cfg: dict,
    *,
    temporal_type: str,
    n_tab: int,
    in_channels: int,
    window: int,
) -> dict:
    wave_channels = [int(c) for c in cfg["wave_channels"]]
    model_cfg = {
        "n_tab": int(n_tab),
        "in_channels": int(in_channels),
        "wave_dim": int(cfg["wave_dim"]),
        "tab_dim": int(cfg["tab_dim"]),
        "temporal_type": str(temporal_type),
        "temporal_blocks": int(cfg["temporal_blocks"]),
        "kernel_size": int(cfg["kernel_size"]),
        "num_heads": int(cfg["num_heads"]),
        "ff_dim": int(cfg["ff_dim"]),
        "dropout": float(cfg["dropout"]),
        "num_classes": 3,
        "head_units": int(cfg["head_units"]),
        "max_len": max(int(window), int(cfg.get("max_len", window))),
        "wave_channels": wave_channels,
        "wave_depthwise": bool(cfg["wave_depthwise"]),
        "tcn_depthwise": bool(cfg["tcn_depthwise"]),
    }
    if bool(cfg.get("use_matched_filter", False)):
        model_cfg["use_matched_filter"] = True
        model_cfg["mf_channels"] = int(cfg.get("mf_channels", 11))
        model_cfg["mf_kernel_size"] = int(cfg.get("mf_kernel_size", 32))
    return model_cfg


def _assert_no_ds2_in_teacher(extra: dict, path: Path) -> None:
    tr = {str(r) for r in extra.get("train_records", ())}
    va = {str(r) for r in extra.get("val_records", ())}
    leaked = (tr | va) & DS2_RECORDS
    if leaked:
        raise ValueError(f"DS2 leakage detected in teacher {path}: {sorted(leaked)}.")


def run_distill_cv(
    temporal_type: str = "transformer",
    *,
    teacher_dir: str | Path = "src/saved_models/wave_seq_transformer",
    interim_path: str | Path | None = None,
    feature_mode: str = "patient_rel_q80_clean",
    wave_mode: str = "raw",
    window: int = 45,
    n_splits: int = 5,
    params: dict | None = None,
    seed: int = 42,
    device: str | None = None,
    save_dir: str | Path | None = None,
    save_folds: bool = False,
    verbose: bool = True,
    fold_verbose: bool = False,
    use_clearml: bool = False,
) -> dict:
    """Run strictly leakage-free fold-aligned KD CV on DS1 (fold k teacher -> fold k student)."""
    if save_folds and save_dir is None:
        raise ValueError("save_folds=True requires save_dir to be set.")
    if temporal_type not in {"tcn", "transformer", "bilstm"}:
        raise ValueError(
            f"Unknown temporal_type '{temporal_type}'. Expected one of: tcn, transformer, bilstm."
        )
    if feature_mode not in VALID_PATIENT_FEATURE_MODES:
        expected = ", ".join(VALID_PATIENT_FEATURE_MODES)
        raise ValueError(f"Unknown feature_mode '{feature_mode}'. Expected one of: {expected}.")
    if wave_mode not in VALID_WAVE_MODES:
        expected = ", ".join(VALID_WAVE_MODES)
        raise ValueError(f"Unknown wave_mode '{wave_mode}'. Expected one of: {expected}.")

    cfg: dict = {
        **DEFAULT_DISTILL_CONFIG,
        "temporal_type": temporal_type,
        "temporal_blocks": 4 if temporal_type == "tcn" else 2,
    }
    if params:
        cfg.update(params)
    cfg["temporal_type"] = temporal_type
    kd_alpha = float(cfg["kd_alpha"])
    kd_temp = float(cfg["kd_temperature"])
    use_seq_targets = str(cfg["loss_scope"]) == "seq"
    use_amp = bool(cfg["use_amp"])
    target_device = resolve_device(device)
    if target_device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    center_idx = window // 2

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
    student_tab_mode = str(cfg.get("student_tab_mode", "all"))
    s_tab_idx = select_student_tab_indices(feature_cols, student_tab_mode)
    s_tab_idx_t = (
        None
        if s_tab_idx is None
        else torch.tensor(s_tab_idx, dtype=torch.long, device=target_device)
    )
    student_feature_cols = (
        list(feature_cols) if s_tab_idx is None else [feature_cols[i] for i in s_tab_idx]
    )
    n_tab = int(len(student_feature_cols))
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
    student_params = 0

    task = None
    if use_clearml:
        task = init_clearml(
            f"distill_wave_seq_{temporal_type}_cv",
            tags=[f"distill_{temporal_type}", feature_mode, wave_mode],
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
                    "teacher_dir": str(teacher_dir),
                },
                task=task,
            )

    failed = False
    try:
        teacher_root = Path(teacher_dir)
        for fold in iter_wave_sequence_folds(
            X_wave, X_tab, y, records, window=window, n_splits=n_splits
        ):
            fold_seed = seed + fold.fold
            seed_everything(fold_seed)
            assert fold.scaler is not None

            teachers: list[tuple[nn.Module, torch.Tensor | None, torch.Tensor | None]] = []
            teacher_model: nn.Module | None = None
            if kd_alpha > 0.0:
                t_path = teacher_root / "folds" / f"fold_{fold.fold}.pt"
                teacher_model, t_payload = load_model(t_path, device=target_device)
                t_extra = t_payload.get("extra", {})
                _assert_no_ds2_in_teacher(t_extra, t_path)
                if list(t_extra["train_records"]) != list(fold.train_records):
                    raise ValueError(
                        f"Fold {fold.fold} train_records mismatch vs teacher {t_path}."
                    )
                if list(t_extra["val_records"]) != list(fold.val_records):
                    raise ValueError(f"Fold {fold.fold} val_records mismatch vs teacher {t_path}.")
                if str(t_extra["feature_mode"]) != str(feature_mode):
                    raise ValueError(f"Fold {fold.fold} feature_mode mismatch vs teacher {t_path}.")
                if str(t_extra.get("wave_mode", "raw")) != str(wave_mode):
                    raise ValueError(f"Fold {fold.fold} wave_mode mismatch vs teacher {t_path}.")
                if int(t_extra["window"]) != int(window):
                    raise ValueError(f"Fold {fold.fold} window mismatch vs teacher {t_path}.")
                if not np.allclose(fold.scaler.mean_, t_extra["scaler_mean"], atol=1e-5):
                    raise ValueError(f"Fold {fold.fold} scaler_mean mismatch vs teacher {t_path}.")
                if not np.allclose(fold.scaler.scale_, t_extra["scaler_scale"], atol=1e-5):
                    raise ValueError(f"Fold {fold.fold} scaler_scale mismatch vs teacher {t_path}.")
                teacher_model.eval()
                teachers.append((teacher_model, None, None))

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
            val_tab_in = fold.X_val_tab if s_tab_idx is None else fold.X_val_tab[:, s_tab_idx]
            val_loader = WaveSeqBatchLoader(
                fold.X_val_wave,
                val_tab_in,
                fold.y_val,
                fold.val_window_idxs,
                batch_size=int(cfg["val_batch_size"]),
                device=target_device,
                shuffle=False,
                use_seq_targets=use_seq_targets,
                stride=1,
            )

            model_config = _build_student_model_config(
                cfg,
                temporal_type=temporal_type,
                n_tab=n_tab,
                in_channels=in_channels,
                window=window,
            )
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
            student_params = count_parameters(model)

            weight_power = float(cfg["weight_power"])
            cw = (
                None
                if weight_power == 0.0
                else class_weights_tensor(fold.y_train, device=target_device, power=weight_power)
            )
            loss_fn = SequenceDistillationLoss(
                weight=cw,
                kd_alpha=kd_alpha,
                temperature=kd_temp,
                label_smoothing=float(cfg["label_smoothing"]),
            ).to(target_device)
            optimizer = _build_optimizer(model, cfg)
            scheduler = _build_scheduler(optimizer, cfg)
            scaler = torch.amp.GradScaler(
                "cuda", enabled=bool(use_amp and target_device.type == "cuda")
            )

            if verbose:
                print(
                    f"\n[Distill CV {fold.fold + 1}/{n_splits}] {temporal_type} "
                    f"params={student_params:,} kd_alpha={kd_alpha} T={kd_temp} "
                    f"val_recs={fold.val_records}"
                )

            best_f1_macro = -1.0
            best_epoch = 0
            best_state: dict[str, torch.Tensor] | None = None
            no_improve = 0
            epochs = int(cfg["epochs"])
            patience = int(cfg["patience"])
            grad_clip = cfg.get("grad_clip")

            for epoch in range(1, epochs + 1):
                train_loss = train_one_epoch_distill(
                    model,
                    train_loader,
                    optimizer,
                    loss_fn,
                    target_device,
                    teachers=teachers,
                    student_tab_indices=s_tab_idx_t,
                    center_idx=center_idx,
                    grad_clip=None if grad_clip is None else float(grad_clip),
                    use_amp=use_amp,
                    scaler=scaler,
                )
                val_metrics = evaluate_loader(
                    model,
                    val_loader,
                    target_device,
                    center_idx=center_idx,
                    dual_input=True,
                    loss_fn=None,
                    use_amp=use_amp,
                )
                if fold_verbose:
                    print(
                        f"  Epoch {epoch}/{epochs} - train_loss={train_loss:.4f} "
                        f"val_f1_macro={val_metrics['f1_macro']:.4f} "
                        f"(N={val_metrics['f1_N']:.4f} S={val_metrics['f1_S']:.4f} "
                        f"V={val_metrics['f1_V']:.4f})"
                    )
                if scheduler is not None:
                    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        scheduler.step(val_metrics["f1_macro"])
                    else:
                        scheduler.step()
                if val_metrics["f1_macro"] > best_f1_macro:
                    best_f1_macro = val_metrics["f1_macro"]
                    best_epoch = epoch
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        if fold_verbose:
                            print(f"  [EarlyStopping] stopped at epoch {epoch} (best {best_epoch})")
                        break

            if best_state is not None:
                model.load_state_dict(best_state)

            if save_folds and save_dir is not None:
                s_mean = fold.scaler.mean_ if s_tab_idx is None else fold.scaler.mean_[s_tab_idx]
                s_scale = fold.scaler.scale_ if s_tab_idx is None else fold.scaler.scale_[s_tab_idx]
                save_checkpoint(
                    Path(save_dir) / "folds" / f"fold_{fold.fold}.pt",
                    model,
                    model_type="wave_seq",
                    config=model_config,
                    best_f1_macro=best_f1_macro,
                    epoch=best_epoch,
                    extra={
                        "fold": int(fold.fold),
                        "train_records": list(fold.train_records),
                        "val_records": list(fold.val_records),
                        "feature_mode": str(feature_mode),
                        "wave_mode": str(wave_mode),
                        "student_tab_mode": student_tab_mode,
                        "feature_cols": list(student_feature_cols),
                        "window": int(window),
                        "scaler_mean": s_mean.astype(float).tolist(),
                        "scaler_scale": s_scale.astype(float).tolist(),
                        "kd_alpha": kd_alpha,
                        "kd_temperature": kd_temp,
                        "teacher_dir": str(teacher_dir) if kd_alpha > 0.0 else None,
                        "n_params": student_params,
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
                    "best_epoch": int(best_epoch),
                    "metrics": {k: float(metrics[k]) for k in METRIC_KEYS},
                }
            )
            oof_logits_list.append(val_logits)
            oof_y_list.append(val_y)
            oof_records_list.append(np.asarray(fold.val_beat_records, dtype=str))
            oof_folds_list.append(np.full(len(val_y), fold.fold, dtype=np.int64))

            del model, teacher_model, teachers, optimizer, scheduler, train_loader, val_loader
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
        "model_type": f"distill_wave_seq_{temporal_type}",
        "feature_mode": str(feature_mode),
        "wave_mode": str(wave_mode),
        "student_tab_mode": student_tab_mode,
        "student_feature_cols": list(student_feature_cols),
        "n_features": n_tab,
        "in_channels": in_channels,
        "n_params": int(student_params),
        "window": int(window),
        "n_splits": int(n_splits),
        "seed": int(seed),
        "kd_alpha": kd_alpha,
        "kd_temperature": kd_temp,
        "teacher_dir": str(teacher_dir) if kd_alpha > 0.0 else None,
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
            f"distill_wave_seq_{temporal_type} (params={student_params:,}, kd={kd_alpha})",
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


def train_full_ds1_student(
    temporal_type: str = "transformer",
    *,
    teacher_dir: str | Path = "src/saved_models/wave_seq_transformer",
    interim_path: str | Path | None = None,
    feature_mode: str = "patient_rel_q80_clean",
    wave_mode: str = "raw",
    window: int = 45,
    epochs: int = 16,
    params: dict | None = None,
    seed: int = 42,
    device: str | None = None,
    save_dir: str | Path = "src/saved_models/compression/students/student",
    verbose: bool = True,
) -> dict:
    """Train a single student on 100% of DS1 using the 5-fold teacher ensemble online."""
    if temporal_type not in {"tcn", "transformer", "bilstm"}:
        raise ValueError(
            f"Unknown temporal_type '{temporal_type}'. Expected one of: tcn, transformer, bilstm."
        )
    cfg: dict = {
        **DEFAULT_DISTILL_CONFIG,
        "temporal_type": temporal_type,
        "temporal_blocks": 4 if temporal_type == "tcn" else 2,
    }
    if params:
        cfg.update(params)
    cfg["temporal_type"] = temporal_type
    cfg["epochs"] = int(epochs)
    cfg["scheduler"] = "cosine"
    kd_alpha = float(cfg["kd_alpha"])
    kd_temp = float(cfg["kd_temperature"])
    use_seq_targets = str(cfg["loss_scope"]) == "seq"
    use_amp = bool(cfg["use_amp"])
    target_device = resolve_device(device)
    if target_device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    seed_everything(seed)

    use_matched_filter = bool(cfg.get("use_matched_filter", False))
    mf_channels = int(cfg.get("mf_channels", 11))
    mf_kernel_size = int(cfg.get("mf_kernel_size", 32))
    if use_matched_filter and mf_channels != len(MF_SUBCLASSES_11):
        raise ValueError(
            f"Template-initialized matched filter requires mf_channels={len(MF_SUBCLASSES_11)}, "
            f"got {mf_channels}."
        )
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
    student_tab_mode = str(cfg.get("student_tab_mode", "all"))
    s_tab_idx = select_student_tab_indices(feature_cols, student_tab_mode)
    s_tab_idx_t = (
        None
        if s_tab_idx is None
        else torch.tensor(s_tab_idx, dtype=torch.long, device=target_device)
    )
    student_feature_cols = (
        list(feature_cols) if s_tab_idx is None else [feature_cols[i] for i in s_tab_idx]
    )
    rec_set = set(np.asarray(records, dtype=str).tolist())
    if rec_set & DS2_RECORDS:
        raise ValueError(
            f"DS2 leakage detected in full DS1 loader: {sorted(rec_set & DS2_RECORDS)}."
        )

    full_scaler = StandardScaler()
    x_tab_scaled = full_scaler.fit_transform(X_tab).astype(np.float32)
    full_mean = full_scaler.mean_.astype(np.float64)
    full_scale = np.where(full_scaler.scale_ > 0.0, full_scaler.scale_, 1.0).astype(np.float64)
    win_idxs = build_record_window_indices(records, window)

    teachers: list[tuple[nn.Module, torch.Tensor | None, torch.Tensor | None]] = []
    teacher_models: list[nn.Module] = []
    if kd_alpha > 0.0:
        ckpt_paths = sorted((Path(teacher_dir) / "folds").glob("fold_*.pt"))
        if not ckpt_paths:
            raise FileNotFoundError(f"No teacher folds found under {Path(teacher_dir) / 'folds'}.")
        for t_path in ckpt_paths:
            t_model, t_payload = load_model(t_path, device=target_device)
            t_extra = t_payload.get("extra", {})
            _assert_no_ds2_in_teacher(t_extra, t_path)
            if str(t_extra["feature_mode"]) != str(feature_mode):
                raise ValueError(f"feature_mode mismatch vs teacher {t_path}.")
            if str(t_extra.get("wave_mode", "raw")) != str(wave_mode):
                raise ValueError(f"wave_mode mismatch vs teacher {t_path}.")
            if int(t_extra["window"]) != int(window):
                raise ValueError(f"window mismatch vs teacher {t_path}.")
            t_mean = np.asarray(t_extra["scaler_mean"], dtype=np.float64)
            t_scale_raw = np.asarray(t_extra["scaler_scale"], dtype=np.float64)
            t_scale = np.where(t_scale_raw > 0.0, t_scale_raw, 1.0)
            ratio = (full_scale / t_scale).astype(np.float32)
            shift = ((full_mean - t_mean) / t_scale).astype(np.float32)
            ratio_t = torch.as_tensor(ratio, dtype=torch.float32, device=target_device)
            shift_t = torch.as_tensor(shift, dtype=torch.float32, device=target_device)
            t_model.eval()
            teacher_models.append(t_model)
            teachers.append((t_model, ratio_t, shift_t))

    ref_drop_prob = float(cfg["ref_drop_prob"])
    ref_shift_prob = float(cfg["ref_shift_prob"])
    s_burst_prob = float(cfg["s_burst_prob"])
    use_ref_or_burst = ref_drop_prob > 0.0 or ref_shift_prob > 0.0 or s_burst_prob > 0.0
    morph_rel_indices = [i for i, c in enumerate(feature_cols) if c.endswith("_rel")]
    tmpl_indices = (
        [feature_cols.index(c) for c in TEMPLATE_FEATURE_NAMES]
        if all(c in feature_cols for c in TEMPLATE_FEATURE_NAMES)
        else []
    )

    train_loader = WaveSeqBatchLoader(
        X_wave,
        x_tab_scaled,
        y,
        win_idxs,
        batch_size=int(cfg["batch_size"]),
        device=target_device,
        shuffle=True,
        seed=seed,
        use_seq_targets=use_seq_targets,
        stride=int(cfg["train_stride"]),
        ref_drop_prob=ref_drop_prob,
        ref_shift_prob=ref_shift_prob,
        morph_rel_indices=morph_rel_indices if use_ref_or_burst else None,
        tmpl_indices=tmpl_indices if use_ref_or_burst else None,
        scaler_mean=full_scaler.mean_ if use_ref_or_burst else None,
        scaler_scale=full_scaler.scale_ if use_ref_or_burst else None,
        s_burst_prob=s_burst_prob,
        beat_records=records if s_burst_prob > 0.0 else None,
        s_burst_invert_prob=float(cfg.get("s_burst_invert_prob", 0.75)),
    )

    model_config = _build_student_model_config(
        cfg,
        temporal_type=temporal_type,
        n_tab=int(len(student_feature_cols)),
        in_channels=int(X_wave.shape[1]),
        window=window,
    )
    model = build_model("wave_seq", model_config).to(target_device)
    if use_matched_filter:
        templates = compute_inmodel_mf_templates(
            X_wave,
            y,
            ds1_subclasses,
            kernel_size=mf_kernel_size,
        )
        model.init_mf_templates(templates)
    n_params = count_parameters(model)

    weight_power = float(cfg["weight_power"])
    cw = (
        None
        if weight_power == 0.0
        else class_weights_tensor(y, device=target_device, power=weight_power)
    )
    loss_fn = SequenceDistillationLoss(
        weight=cw,
        kd_alpha=kd_alpha,
        temperature=kd_temp,
        label_smoothing=float(cfg["label_smoothing"]),
    ).to(target_device)
    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_scheduler(optimizer, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(use_amp and target_device.type == "cuda"))

    if verbose:
        print(
            f"\n[Full DS1 Student] {temporal_type} params={n_params:,} "
            f"teachers={len(teachers)} epochs={epochs} kd_alpha={kd_alpha} T={kd_temp}"
        )

    history: list[dict[str, float]] = []
    grad_clip = cfg.get("grad_clip")
    for epoch in range(1, int(epochs) + 1):
        train_loss = train_one_epoch_distill(
            model,
            train_loader,
            optimizer,
            loss_fn,
            target_device,
            teachers=teachers,
            student_tab_indices=s_tab_idx_t,
            center_idx=window // 2,
            grad_clip=None if grad_clip is None else float(grad_clip),
            use_amp=use_amp,
            scaler=scaler,
        )
        if scheduler is not None:
            scheduler.step()
        history.append({"epoch": float(epoch), "train_loss": float(train_loss)})
        if verbose and (epoch == 1 or epoch % 4 == 0 or epoch == int(epochs)):
            print(f"  Epoch {epoch:2d}/{int(epochs)} - train_loss={train_loss:.4f}")

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "student.pt"
    s_mean = full_scaler.mean_ if s_tab_idx is None else full_scaler.mean_[s_tab_idx]
    s_scale = full_scaler.scale_ if s_tab_idx is None else full_scaler.scale_[s_tab_idx]
    save_checkpoint(
        ckpt_path,
        model,
        model_type="wave_seq",
        config=model_config,
        best_f1_macro=0.0,
        epoch=int(epochs),
        extra={
            "feature_mode": str(feature_mode),
            "wave_mode": str(wave_mode),
            "student_tab_mode": student_tab_mode,
            "feature_cols": list(student_feature_cols),
            "window": int(window),
            "scaler_mean": s_mean.astype(float).tolist(),
            "scaler_scale": s_scale.astype(float).tolist(),
            "train_records": sorted(rec_set),
            "val_records": [],
            "kd_alpha": kd_alpha,
            "kd_temperature": kd_temp,
            "teacher_dir": str(teacher_dir) if kd_alpha > 0.0 else None,
            "n_params": int(n_params),
            "epochs": int(epochs),
        },
    )

    summary = {
        "model_type": f"student_wave_seq_{temporal_type}",
        "checkpoint_path": str(ckpt_path),
        "feature_mode": str(feature_mode),
        "wave_mode": str(wave_mode),
        "student_tab_mode": student_tab_mode,
        "student_feature_cols": list(student_feature_cols),
        "window": int(window),
        "epochs": int(epochs),
        "n_params": int(n_params),
        "n_teachers": len(teachers),
        "kd_alpha": kd_alpha,
        "kd_temperature": kd_temp,
        "teacher_dir": str(teacher_dir) if kd_alpha > 0.0 else None,
        "config": model_config,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    del model, teacher_models, teachers, optimizer, scheduler, train_loader
    if target_device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def _parse_int_list(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"Expected 4 comma-separated ints, got '{raw}'.")
    return [int(p) for p in parts]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Knowledge distillation for compact WaveSeqNet students (DS1 only)."
    )
    parser.add_argument("--mode", choices=["cv", "full"], default="cv")
    parser.add_argument(
        "--temporal", choices=["tcn", "transformer", "bilstm"], default="transformer"
    )
    parser.add_argument("--teacher-dir", default="src/saved_models/wave_seq_transformer")
    parser.add_argument("--interim-path", default=None)
    parser.add_argument(
        "--feature-mode",
        choices=list(VALID_PATIENT_FEATURE_MODES),
        default="patient_rel_q80_clean",
    )
    parser.add_argument("--wave-mode", choices=list(VALID_WAVE_MODES), default="raw")
    parser.add_argument("--window", type=int, default=45)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--wave-channels", type=_parse_int_list, default=None)
    parser.add_argument("--wave-depthwise", action="store_true")
    parser.add_argument("--tcn-depthwise", action="store_true")
    parser.add_argument("--wave-dim", type=int, default=None)
    parser.add_argument("--tab-dim", type=int, default=None)
    parser.add_argument("--temporal-blocks", type=int, default=None)
    parser.add_argument("--kernel-size", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--ff-dim", type=int, default=None)
    parser.add_argument("--head-units", type=int, default=None)
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--val-batch-size", type=int, default=None)
    parser.add_argument("--train-stride", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--weight-power", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--ref-drop-prob", type=float, default=None)
    parser.add_argument("--ref-shift-prob", type=float, default=None)
    parser.add_argument("--s-burst-prob", type=float, default=None)
    parser.add_argument("--kd-alpha", type=float, default=None)
    parser.add_argument("--kd-temperature", type=float, default=None)
    parser.add_argument("--student-tab-mode", choices=["all", "rr_only"], default=None)
    parser.add_argument("--matched-filter", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--save-folds", action="store_true")
    parser.add_argument("--fold-verbose", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--clearml", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    overrides = {
        "wave_channels": args.wave_channels,
        "wave_dim": args.wave_dim,
        "tab_dim": args.tab_dim,
        "temporal_blocks": args.temporal_blocks,
        "kernel_size": args.kernel_size,
        "num_heads": args.num_heads,
        "ff_dim": args.ff_dim,
        "head_units": args.head_units,
        "max_len": args.max_len,
        "dropout": args.dropout,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "val_batch_size": args.val_batch_size,
        "train_stride": args.train_stride,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "grad_clip": args.grad_clip,
        "weight_power": args.weight_power,
        "label_smoothing": args.label_smoothing,
        "ref_drop_prob": args.ref_drop_prob,
        "ref_shift_prob": args.ref_shift_prob,
        "s_burst_prob": args.s_burst_prob,
        "kd_alpha": args.kd_alpha,
        "kd_temperature": args.kd_temperature,
        "student_tab_mode": args.student_tab_mode,
    }
    params = {k: v for k, v in overrides.items() if v is not None}
    if args.wave_depthwise:
        params["wave_depthwise"] = True
    if args.tcn_depthwise:
        params["tcn_depthwise"] = True
    if args.matched_filter:
        params["use_matched_filter"] = True
    if args.no_amp:
        params["use_amp"] = False

    if args.mode == "full":
        return train_full_ds1_student(
            args.temporal,
            teacher_dir=args.teacher_dir,
            interim_path=args.interim_path,
            feature_mode=args.feature_mode,
            wave_mode=args.wave_mode,
            window=args.window,
            epochs=int(args.epochs or 16),
            params=params,
            seed=args.seed,
            device=args.device,
            save_dir=args.save_dir or "src/saved_models/compression/students/student",
            verbose=not args.quiet,
        )

    return run_distill_cv(
        args.temporal,
        teacher_dir=args.teacher_dir,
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
        use_clearml=args.clearml,
    )


if __name__ == "__main__":
    main()

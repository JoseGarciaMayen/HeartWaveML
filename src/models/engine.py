from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class TrainResult:
    best_f1_macro: float
    best_epoch: int
    best_metrics: dict[str, float]
    history: list[dict[str, float]]
    checkpoint_path: str | None


def _forward_batch(
    model: nn.Module,
    batch: Sequence[torch.Tensor],
    device: torch.device,
    *,
    dual_input: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if dual_input:
        x_sig = batch[0].to(device, non_blocking=True)
        x_tab = batch[1].to(device, non_blocking=True)
        y_eval = batch[2].to(device, non_blocking=True)
        y_target = batch[3].to(device, non_blocking=True) if len(batch) >= 4 else y_eval
        return model(x_sig, x_tab), y_eval, y_target

    x = batch[0].to(device, non_blocking=True)
    y_center = batch[1].to(device, non_blocking=True)
    y_target = batch[2].to(device, non_blocking=True) if len(batch) >= 3 else y_center
    return model(x), y_center, y_target


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    f1_per = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    return {
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)
        ),
        "f1_N": float(f1_per[0]),
        "f1_S": float(f1_per[1]),
        "f1_V": float(f1_per[2]),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def _select_loss_logits(
    logits: torch.Tensor,
    y_target: torch.Tensor,
    *,
    center_idx: int | None,
    dual_input: bool,
) -> torch.Tensor:
    if center_idx is not None and logits.ndim == 3 and y_target.ndim == 1:
        return logits[:, center_idx, :]
    return logits


def _collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device,
    *,
    center_idx: int | None = None,
    dual_input: bool = False,
    loss_fn=None,
    use_amp: bool = False,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    target_device = resolve_device(device)
    amp_enabled = bool(use_amp and target_device.type == "cuda")
    model.eval()
    logits_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    total_loss_t = torch.zeros((), device=target_device, dtype=torch.float64)
    total_samples = 0

    if (
        dual_input
        and hasattr(model, "encode_beats")
        and hasattr(model, "forward_temporal")
        and hasattr(loader, "window_idxs")
        and hasattr(loader, "waveforms")
        and hasattr(loader, "features")
        and hasattr(loader, "y_center")
        and getattr(loader, "stride", 1) == 1
        and not getattr(loader, "shuffle", False)
    ):
        n_total = int(loader.y_center.size(0))
        beat_chunk = 2048
        eval_batch = max(int(getattr(loader, "batch_size", 128)), 1)
        use_seq = bool(getattr(loader, "use_seq_targets", False))
        with torch.inference_mode():
            emb_chunks: list[torch.Tensor] = []
            for start in range(0, n_total, beat_chunk):
                end = min(start + beat_chunk, n_total)
                xw = loader.waveforms[start:end].to(target_device, non_blocking=True)
                xt = loader.features[start:end].to(target_device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    emb_chunks.append(model.encode_beats(xw, xt))
            beat_embs = torch.cat(emb_chunks, dim=0)

            for start in range(0, n_total, eval_batch):
                end = min(start + eval_batch, n_total)
                w_idx_raw = loader.window_idxs[start:end]
                w_idx = w_idx_raw.to(target_device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    logits = model.forward_temporal(beat_embs[w_idx])
                    if loss_fn is not None:
                        y_target = (
                            loader.y_center[w_idx_raw] if use_seq else loader.y_center[start:end]
                        ).to(target_device, non_blocking=True)
                        loss_logits = _select_loss_logits(
                            logits, y_target, center_idx=center_idx, dual_input=True
                        )
                        loss = loss_fn(loss_logits, y_target)
                        batch_size = end - start
                        total_loss_t += loss.detach().double() * batch_size
                        total_samples += batch_size

                eval_logits = (
                    logits[:, center_idx, :]
                    if (center_idx is not None and logits.ndim == 3)
                    else logits
                )
                logits_chunks.append(eval_logits.detach().float().cpu().numpy())

        y_all = loader.y_center.detach().cpu().numpy()
        avg_loss = (
            float(total_loss_t.item()) / max(total_samples, 1) if loss_fn is not None else None
        )
        return np.concatenate(logits_chunks, axis=0), y_all, avg_loss

    with torch.inference_mode():
        for batch in loader:
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits, y_eval, y_target = _forward_batch(
                    model, batch, target_device, dual_input=dual_input
                )
                if loss_fn is not None:
                    loss_logits = _select_loss_logits(
                        logits, y_target, center_idx=center_idx, dual_input=dual_input
                    )
                    loss = loss_fn(loss_logits, y_target)
                    batch_size = int(y_eval.size(0))
                    total_loss_t += loss.detach().double() * batch_size
                    total_samples += batch_size

            eval_logits = (
                logits[:, center_idx, :]
                if (center_idx is not None and logits.ndim == 3)
                else logits
            )
            logits_chunks.append(eval_logits.detach().float().cpu().numpy())
            y_chunks.append(y_eval.detach().cpu().numpy())

    avg_loss = float(total_loss_t.item()) / max(total_samples, 1) if loss_fn is not None else None
    return np.concatenate(logits_chunks, axis=0), np.concatenate(y_chunks, axis=0), avg_loss


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    device: str | torch.device,
    *,
    center_idx: int | None = None,
    dual_input: bool = False,
    grad_clip: float | None = None,
    use_amp: bool = False,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    target_device = resolve_device(device)
    amp_enabled = bool(use_amp and target_device.type == "cuda")
    model.train()
    total_loss_t = torch.zeros((), device=target_device, dtype=torch.float64)
    total_samples = 0

    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits, y_eval, y_target = _forward_batch(
                model, batch, target_device, dual_input=dual_input
            )
            loss_logits = _select_loss_logits(
                logits, y_target, center_idx=center_idx, dual_input=dual_input
            )
            loss = loss_fn(loss_logits, y_target)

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

        batch_size = int(y_eval.size(0))
        total_loss_t += loss.detach().double() * batch_size
        total_samples += batch_size

    return float(total_loss_t.item()) / max(total_samples, 1)


def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device,
    *,
    center_idx: int | None = None,
    dual_input: bool = False,
    use_amp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    logits, y_true, _ = _collect_predictions(
        model,
        loader,
        device,
        center_idx=center_idx,
        dual_input=dual_input,
        loss_fn=None,
        use_amp=use_amp,
    )
    return logits, y_true


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device,
    *,
    center_idx: int | None = None,
    dual_input: bool = False,
    loss_fn=None,
    use_amp: bool = False,
) -> dict[str, float]:
    all_logits, y_true, avg_loss = _collect_predictions(
        model,
        loader,
        device,
        center_idx=center_idx,
        dual_input=dual_input,
        loss_fn=loss_fn,
        use_amp=use_amp,
    )
    metrics = compute_metrics(y_true, np.argmax(all_logits, axis=1))
    if avg_loss is not None:
        metrics["val_loss"] = avg_loss
    return metrics


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    model_type: str,
    config: dict,
    best_f1_macro: float,
    epoch: int,
    extra: dict | None = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": str(model_type),
        "config": dict(config),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "best_f1_macro": float(best_f1_macro),
        "epoch": int(epoch),
        "extra": dict(extra or {}),
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict:
    return torch.load(path, map_location=device, weights_only=True)


def apply_saved_scaler(X: np.ndarray, extra: dict) -> np.ndarray:
    """Scale features using mean and scale vectors saved inside a fold checkpoint."""
    x_arr = np.asarray(X, dtype=np.float64)
    mean = np.asarray(extra["scaler_mean"], dtype=np.float64)
    scale = np.asarray(extra["scaler_scale"], dtype=np.float64)
    if x_arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {x_arr.shape}.")
    if mean.ndim != 1 or scale.ndim != 1 or len(mean) != len(scale) or len(mean) != x_arr.shape[1]:
        raise ValueError(
            f"Scaler shape mismatch: X has {x_arr.shape[1]} features, "
            f"mean={mean.shape}, scale={scale.shape}."
        )
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    return ((x_arr - mean[None, :]) / safe_scale[None, :]).astype(np.float32)


def _log_clearml_epoch(
    epoch: int,
    row: dict[str, float],
    clearml_task=None,
    title_prefix: str = "",
) -> None:
    task = clearml_task
    if task is None:
        try:
            from clearml import Task

            task = Task.current_task()
        except ImportError:
            return
    if task is None:
        return
    logger = task.get_logger()
    for key, value in row.items():
        if key == "epoch":
            continue
        if key == "train_loss":
            series, title = "train", f"{title_prefix}loss"
        elif key == "val_loss":
            series, title = "val", f"{title_prefix}loss"
        elif key.startswith("val_"):
            series, title = "val", f"{title_prefix}{key[4:]}"
        elif key.startswith("train_"):
            series, title = "train", f"{title_prefix}{key[6:]}"
        else:
            series, title = "train", f"{title_prefix}{key}"
        logger.report_scalar(title=title, series=series, value=float(value), iteration=epoch - 1)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    *,
    epochs: int,
    device: str | torch.device | None = None,
    center_idx: int | None = None,
    dual_input: bool = False,
    patience: int = 10,
    grad_clip: float | None = None,
    scheduler=None,
    use_amp: bool = False,
    checkpoint_path: str | Path | None = None,
    model_type: str = "unknown",
    model_config: dict | None = None,
    verbose: bool = True,
    clearml_task=None,
    log_prefix: str = "",
) -> TrainResult:
    target_device = resolve_device(device)
    model.to(target_device)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(use_amp and target_device.type == "cuda"))

    best_f1_macro = -1.0
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    no_improve = 0
    saved_path: str | None = None

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            target_device,
            center_idx=center_idx,
            dual_input=dual_input,
            grad_clip=grad_clip,
            use_amp=use_amp,
            scaler=scaler,
        )
        val_metrics = evaluate_loader(
            model,
            val_loader,
            target_device,
            center_idx=center_idx,
            dual_input=dual_input,
            loss_fn=loss_fn,
            use_amp=use_amp,
        )

        row: dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "val_f1_macro": val_metrics["f1_macro"],
            "val_f1_N": val_metrics["f1_N"],
            "val_f1_S": val_metrics["f1_S"],
            "val_f1_V": val_metrics["f1_V"],
            "val_accuracy": val_metrics["accuracy"],
        }
        if "val_loss" in val_metrics:
            row["val_loss"] = val_metrics["val_loss"]
        history.append(row)
        _log_clearml_epoch(epoch, row, clearml_task=clearml_task, title_prefix=log_prefix)

        if verbose:
            val_loss_str = f" val_loss={row['val_loss']:.4f}" if "val_loss" in row else ""
            print(
                f"Epoch {epoch}/{epochs} - train_loss={train_loss:.4f}{val_loss_str} "
                f"val_f1_macro={row['val_f1_macro']:.4f} "
                f"(N={row['val_f1_N']:.4f} S={row['val_f1_S']:.4f} V={row['val_f1_V']:.4f})"
            )

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics["f1_macro"])
            else:
                scheduler.step()

        if val_metrics["f1_macro"] > best_f1_macro:
            best_f1_macro = val_metrics["f1_macro"]
            best_epoch = epoch
            best_metrics = dict(val_metrics)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            if checkpoint_path is not None:
                saved = save_checkpoint(
                    checkpoint_path,
                    model,
                    model_type=model_type,
                    config=model_config or {},
                    best_f1_macro=best_f1_macro,
                    epoch=best_epoch,
                )
                saved_path = str(saved)
        else:
            no_improve += 1
            if no_improve >= patience:
                if verbose:
                    print(f"[EarlyStopping] stopped at epoch {epoch} (best epoch {best_epoch})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        if verbose:
            print(f"[BestF1] restored epoch {best_epoch} (val_f1_macro={best_f1_macro:.4f})")

    return TrainResult(
        best_f1_macro=best_f1_macro,
        best_epoch=best_epoch,
        best_metrics=best_metrics,
        history=history,
        checkpoint_path=saved_path,
    )

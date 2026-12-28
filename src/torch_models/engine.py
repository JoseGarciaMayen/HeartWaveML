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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if dual_input:
        x_sig, x_tab, y = batch[:3]
        logits = model(
            x_sig.to(device, non_blocking=True),
            x_tab.to(device, non_blocking=True),
        )
        return logits, y.to(device, non_blocking=True), None, None

    x = batch[0].to(device, non_blocking=True)
    y_center = batch[1].to(device, non_blocking=True)
    y_seq = batch[2].to(device, non_blocking=True) if len(batch) >= 3 else None
    sw = batch[3].to(device, non_blocking=True) if len(batch) >= 4 else None
    logits = model(x)
    return logits, y_center, y_seq, sw


def _compute_batch_loss(
    loss_fn,
    logits: torch.Tensor,
    y_center: torch.Tensor,
    y_seq: torch.Tensor | None,
    sw: torch.Tensor | None,
) -> torch.Tensor:
    if y_seq is not None:
        return loss_fn(logits, y_seq, sw) if sw is not None else loss_fn(logits, y_seq)
    return loss_fn(logits, y_center)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    device: str | torch.device,
    *,
    dual_input: bool = False,
    grad_clip: float | None = None,
) -> float:
    target_device = resolve_device(device)
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        logits, y_center, y_seq, sw = _forward_batch(
            model, batch, target_device, dual_input=dual_input
        )
        loss = _compute_batch_loss(loss_fn, logits, y_center, y_seq, sw)
        loss.backward()
        if grad_clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        batch_size = int(y_center.size(0))
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device,
    *,
    center_idx: int | None = None,
    dual_input: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    target_device = resolve_device(device)
    model.eval()
    logits_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []

    with torch.inference_mode():
        for batch in loader:
            logits, y_center, _, _ = _forward_batch(
                model, batch, target_device, dual_input=dual_input
            )
            if not dual_input and center_idx is not None:
                logits = logits[:, center_idx, :]
            logits_chunks.append(logits.detach().cpu().numpy())
            y_chunks.append(y_center.detach().cpu().numpy())

    return np.concatenate(logits_chunks, axis=0), np.concatenate(y_chunks, axis=0)


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device,
    *,
    center_idx: int | None = None,
    dual_input: bool = False,
    loss_fn=None,
) -> dict[str, float]:
    target_device = resolve_device(device)
    model.eval()
    logits_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    total_loss = 0.0
    total_samples = 0

    with torch.inference_mode():
        for batch in loader:
            logits, y_center, y_seq, sw = _forward_batch(
                model, batch, target_device, dual_input=dual_input
            )
            if loss_fn is not None:
                loss = _compute_batch_loss(loss_fn, logits, y_center, y_seq, sw)
                batch_size = int(y_center.size(0))
                total_loss += float(loss.item()) * batch_size
                total_samples += batch_size

            eval_logits = (
                logits[:, center_idx, :] if (not dual_input and center_idx is not None) else logits
            )
            logits_chunks.append(eval_logits.detach().cpu().numpy())
            y_chunks.append(y_center.detach().cpu().numpy())

    all_logits = np.concatenate(logits_chunks, axis=0)
    y_true = np.concatenate(y_chunks, axis=0)
    y_pred = np.argmax(all_logits, axis=1)

    f1_per = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    metrics: dict[str, float] = {
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)
        ),
        "f1_N": float(f1_per[0]),
        "f1_S": float(f1_per[1]),
        "f1_V": float(f1_per[2]),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    if loss_fn is not None:
        metrics["val_loss"] = total_loss / max(total_samples, 1)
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


def _log_clearml_epoch(epoch: int, row: dict[str, float], clearml_task=None) -> None:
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
        series, title = ("val", key[4:]) if key.startswith("val_") else ("train", key)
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
    checkpoint_path: str | Path | None = None,
    model_type: str = "unknown",
    model_config: dict | None = None,
    verbose: bool = True,
    clearml_task=None,
) -> TrainResult:
    target_device = resolve_device(device)
    model.to(target_device)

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
            dual_input=dual_input,
            grad_clip=grad_clip,
        )
        val_metrics = evaluate_loader(
            model,
            val_loader,
            target_device,
            center_idx=center_idx,
            dual_input=dual_input,
            loss_fn=loss_fn,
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
        _log_clearml_epoch(epoch, row, clearml_task=clearml_task)

        if verbose:
            val_loss_str = f" val_loss={row['val_loss']:.4f}" if "val_loss" in row else ""
            print(
                f"Epoch {epoch}/{epochs} - train_loss={train_loss:.4f}{val_loss_str} "
                f"val_f1_macro={row['val_f1_macro']:.4f} "
                f"(N={row['val_f1_N']:.4f} S={row['val_f1_S']:.4f} V={row['val_f1_V']:.4f})"
            )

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

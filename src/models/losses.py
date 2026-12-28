from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import get_class_weights


def class_weights_tensor(
    y,
    device: str | torch.device | None = None,
    power: float = 1.0,
) -> torch.Tensor:
    """Build a float32 tensor of balanced class weights ordered by class index."""
    if power < 0:
        raise ValueError(f"power must be >= 0, got {power}")
    cw = get_class_weights(y)
    ordered = [float(cw[k]) ** float(power) for k in sorted(cw.keys())]
    tensor = torch.tensor(ordered, dtype=torch.float32)
    if device is not None:
        tensor = tensor.to(device)
    return tensor


def build_sequence_loss(
    loss_name: str,
    y,
    *,
    device: str | torch.device | None = None,
    weight_power: float = 1.0,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.0,
) -> nn.Module:
    """Build a sequence loss module ('ce' or 'focal') with optional power-damped class weights."""
    if weight_power < 0:
        raise ValueError(f"weight_power must be >= 0, got {weight_power}")
    weight = (
        None if weight_power == 0.0 else class_weights_tensor(y, device=device, power=weight_power)
    )
    if loss_name == "ce":
        criterion: nn.Module = SequenceCrossEntropyLoss(
            weight=weight, label_smoothing=label_smoothing
        )
    elif loss_name == "focal":
        if label_smoothing != 0.0:
            raise ValueError("label_smoothing is only supported for loss_name='ce'")
        criterion = FocalLoss(gamma=focal_gamma, weight=weight)
    else:
        raise ValueError(f"Unknown loss_name '{loss_name}'. Expected one of: ce, focal.")
    if device is not None:
        criterion = criterion.to(device)
    return criterion


class FocalLoss(nn.Module):
    """Multi-class focal loss operating on raw logits (2D or N-D with classes last)."""

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | list[float] | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Unsupported reduction '{reduction}', expected mean/sum/none")
        self.gamma = float(gamma)
        self.reduction = reduction
        if weight is not None:
            self.register_buffer("weight", torch.as_tensor(weight, dtype=torch.float32))
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        orig_shape = target.shape
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_target = target.reshape(-1).long()

        log_probs = F.log_softmax(flat_logits, dim=-1)
        log_pt = log_probs.gather(1, flat_target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        # Clamp away from 0 when 0 < gamma < 1 to avoid NaN gradients at pt == 1.
        min_base = 1e-7 if 0.0 < self.gamma < 1.0 else 0.0
        one_minus_pt = (1.0 - pt).clamp(min=min_base)

        ce = F.nll_loss(log_probs, flat_target, weight=self.weight, reduction="none")
        loss = (one_minus_pt**self.gamma) * ce

        if self.reduction == "none":
            return loss.view(orig_shape)
        if self.reduction == "sum":
            return loss.sum()
        return loss.mean()


class SequenceCrossEntropyLoss(nn.Module):
    """Cross-entropy over (B, C) or (B, W, C) logits with classes last."""

    def __init__(
        self,
        weight: torch.Tensor | list[float] | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.label_smoothing = float(label_smoothing)
        if weight is not None:
            self.register_buffer("weight", torch.as_tensor(weight, dtype=torch.float32))
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target.reshape(-1).long(),
            weight=self.weight,
            label_smoothing=self.label_smoothing,
        )

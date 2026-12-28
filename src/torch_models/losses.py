from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import get_class_weights


def class_weights_tensor(y, device: str | torch.device | None = None) -> torch.Tensor:
    """Build a float32 tensor of balanced class weights ordered by class index."""
    cw = get_class_weights(y)
    ordered = [float(cw[k]) for k in sorted(cw.keys())]
    tensor = torch.tensor(ordered, dtype=torch.float32)
    if device is not None:
        tensor = tensor.to(device)
    return tensor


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


def weighted_sequence_cross_entropy(
    logits: torch.Tensor,
    target_seq: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-entropy over (B, W, C) sequence logits weighted per (B, W) position."""
    per_pos = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target_seq.reshape(-1).long(),
        weight=class_weights,
        reduction="none",
    ).view_as(target_seq)
    if sample_weights is not None:
        return (per_pos * sample_weights.to(per_pos.dtype)).mean()
    return per_pos.mean()

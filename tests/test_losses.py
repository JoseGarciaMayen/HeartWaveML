from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.models.losses import (
    FocalLoss,
    SequenceCrossEntropyLoss,
    build_sequence_loss,
    class_weights_tensor,
)
from src.utils import get_class_weights


def test_focal_loss_gamma_zero_matches_cross_entropy_2d_and_3d():
    torch.manual_seed(0)
    logits_2d = torch.randn(16, 3)
    target_2d = torch.randint(0, 3, (16,))
    weight = torch.tensor([0.5, 4.0, 1.5], dtype=torch.float32)

    assert torch.allclose(
        FocalLoss(gamma=0.0)(logits_2d, target_2d),
        nn.CrossEntropyLoss()(logits_2d, target_2d),
        atol=1e-6,
    )
    # FocalLoss reduces by batch mean, not weight.sum().
    weighted_ce_mean = nn.CrossEntropyLoss(weight=weight, reduction="none")(
        logits_2d, target_2d
    ).mean()
    assert torch.allclose(
        FocalLoss(gamma=0.0, weight=weight)(logits_2d, target_2d),
        weighted_ce_mean,
        atol=1e-6,
    )

    logits_3d = torch.randn(4, 7, 3)
    target_3d = torch.randint(0, 3, (4, 7))
    ce_3d = nn.CrossEntropyLoss()(logits_3d.reshape(-1, 3), target_3d.reshape(-1))
    assert torch.allclose(FocalLoss(gamma=0.0)(logits_3d, target_3d), ce_3d, atol=1e-6)


def test_focal_loss_downweights_easy_examples():
    criterion = FocalLoss(gamma=2.0, reduction="none")
    easy_logits = torch.tensor([[5.0, -5.0, -5.0]], dtype=torch.float32)
    hard_logits = torch.tensor([[-2.0, 2.0, 0.0]], dtype=torch.float32)
    target = torch.tensor([0], dtype=torch.long)

    easy_focal = criterion(easy_logits, target)
    hard_focal = criterion(hard_logits, target)
    easy_ce = nn.CrossEntropyLoss(reduction="none")(easy_logits, target)
    hard_ce = nn.CrossEntropyLoss(reduction="none")(hard_logits, target)

    assert (easy_focal / easy_ce).item() < 1e-4
    assert (hard_focal / hard_ce).item() > 0.9


def test_focal_loss_fractional_gamma_extreme_logits_finite_grad():
    logits = torch.tensor([[50.0, -50.0, -50.0], [0.0, 1.0, -1.0]], requires_grad=True)
    target = torch.tensor([0, 1], dtype=torch.long)
    loss = FocalLoss(gamma=0.5)(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_focal_loss_reduction_none_shape_and_weight_buffer():
    criterion = FocalLoss(gamma=2.0, weight=[1.0, 3.0, 2.0], reduction="none")
    logits = torch.randn(3, 5, 3)
    target = torch.randint(0, 3, (3, 5))
    loss = criterion(logits, target)
    assert loss.shape == (3, 5)
    assert list(criterion.parameters()) == []
    assert "weight" in dict(criterion.named_buffers())
    assert "weight" in criterion.state_dict()


def test_sequence_cross_entropy_loss_matches_ce_and_supports_smoothing():
    torch.manual_seed(1)
    logits = torch.randn(4, 6, 3, requires_grad=True)
    target_seq = torch.randint(0, 3, (4, 6))
    weight = torch.tensor([0.5, 4.0, 1.5], dtype=torch.float32)

    criterion = SequenceCrossEntropyLoss(weight=weight)
    loss = criterion(logits, target_seq)
    manual = nn.CrossEntropyLoss(weight=weight)(logits.reshape(-1, 3), target_seq.reshape(-1))
    assert torch.allclose(loss, manual, atol=1e-6)
    assert "weight" in dict(criterion.named_buffers())
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    smooth_loss = SequenceCrossEntropyLoss(weight=weight, label_smoothing=0.1)(
        logits.detach(), target_seq
    )
    assert torch.isfinite(smooth_loss)
    assert not torch.allclose(loss.detach(), smooth_loss)


def test_class_weights_tensor_matches_get_class_weights():
    y = np.array([0, 0, 0, 0, 1, 2, 2], dtype=np.int64)
    cw = get_class_weights(y)
    t = class_weights_tensor(y)
    assert t.dtype == torch.float32
    expected = np.array([cw[0], cw[1], cw[2]], dtype=np.float32)
    assert np.allclose(t.numpy(), expected)

    t_sqrt = class_weights_tensor(y, power=0.5)
    assert np.allclose(t_sqrt.numpy(), np.sqrt(expected))

    t_flat = class_weights_tensor(y, power=0.0)
    assert np.allclose(t_flat.numpy(), np.ones(3, dtype=np.float32))

    with pytest.raises(ValueError, match="power must be >= 0"):
        class_weights_tensor(y, power=-0.5)


def test_build_sequence_loss_variants_and_errors():
    y = np.array([0, 0, 0, 0, 1, 2, 2], dtype=np.int64)
    cw = class_weights_tensor(y, power=0.5)

    ce_loss = build_sequence_loss("ce", y, weight_power=0.5, label_smoothing=0.05)
    assert isinstance(ce_loss, SequenceCrossEntropyLoss)
    assert ce_loss.label_smoothing == pytest.approx(0.05)
    assert torch.allclose(ce_loss.weight, cw)

    focal_loss = build_sequence_loss("focal", y, weight_power=0.5, focal_gamma=1.5)
    assert isinstance(focal_loss, FocalLoss)
    assert focal_loss.gamma == pytest.approx(1.5)
    assert torch.allclose(focal_loss.weight, cw)

    unweighted = build_sequence_loss("ce", y, weight_power=0.0)
    assert unweighted.weight is None

    with pytest.raises(ValueError, match="label_smoothing"):
        build_sequence_loss("focal", y, label_smoothing=0.1)

    with pytest.raises(ValueError, match="Unknown loss_name"):
        build_sequence_loss("invalid", y)

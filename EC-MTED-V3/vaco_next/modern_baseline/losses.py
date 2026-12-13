"""Independent FP32 Dice-plus-cross-entropy loss for the modern baseline."""

from typing import Sequence

import torch
from torch.nn import functional as F


def _labels(target: torch.Tensor, num_classes: int, logits_ndim: int) -> torch.Tensor:
    if target.ndim < 3:
        raise ValueError("target must include batch and spatial dimensions")
    if target.ndim == logits_ndim and target.shape[1] == 1:
        target = target[:, 0]
    labels = target.long()
    if labels.numel() and (int(labels.min()) < 0 or int(labels.max()) >= num_classes):
        raise ValueError("target labels must be in 0..%d" % (num_classes - 1))
    return labels


def soft_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    include_background: bool = False,
    smooth: float = 1e-5,
) -> torch.Tensor:
    """Return legacy-compatible negative soft Dice, averaged per sample/class."""
    logits_fp32 = logits.float()
    labels = _labels(target, logits.shape[1], logits.ndim)
    if tuple(labels.shape) != (logits.shape[0], *logits.shape[2:]):
        raise ValueError("target spatial shape does not match logits")
    probabilities = torch.softmax(logits_fp32, dim=1)
    one_hot = F.one_hot(labels, num_classes=logits.shape[1]).movedim(-1, 1).float()
    spatial_axes = tuple(range(2, logits.ndim))
    true_positive = (probabilities * one_hot).sum(dim=spatial_axes)
    false_positive = (probabilities * (1.0 - one_hot)).sum(dim=spatial_axes)
    false_negative = ((1.0 - probabilities) * one_hot).sum(dim=spatial_axes)
    dice = (2.0 * true_positive + smooth) / (
        2.0 * true_positive + false_positive + false_negative + smooth + 1e-8
    )
    if not include_background:
        dice = dice[:, 1:]
    return -dice.mean()


def dice_ce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    labels = _labels(target, logits.shape[1], logits.ndim)
    if tuple(labels.shape) != (logits.shape[0], *logits.shape[2:]):
        raise ValueError("target spatial shape does not match logits")
    return soft_dice_loss(logits, labels) + F.cross_entropy(logits.float(), labels)


def deep_supervision_weights(output_count: int = 5) -> torch.Tensor:
    if output_count < 2:
        raise ValueError("deep supervision requires at least two outputs")
    weights = torch.tensor([1.0 / (2**index) for index in range(output_count)])
    weights[-1] = 0.0
    return weights / weights.sum()


def deep_supervision_loss(
    outputs: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
) -> torch.Tensor:
    if len(outputs) != 5 or len(targets) != 5:
        raise ValueError("the frozen MedNeXt-S protocol requires exactly five outputs and targets")
    weights = deep_supervision_weights(len(outputs))
    total = None
    for output, target, weight in zip(outputs, targets, weights):
        if float(weight) == 0.0:
            continue
        term = dice_ce_loss(output, target) * weight.to(device=output.device)
        total = term if total is None else total + term
    if total is None:
        raise ValueError("at least one deep-supervision weight must be non-zero")
    return total

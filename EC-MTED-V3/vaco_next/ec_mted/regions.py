"""Canonical five-class and derived-region semantics for EC-MTED."""

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .types import Tensor

CLASS_NAMES: Tuple[str, ...] = ("BG", "NETC", "SNFH", "ET", "RC")
MODALITY_NAMES: Tuple[str, ...] = ("FLAIR", "T1", "T1ce", "T2")
REGION_LABELS: Dict[str, Tuple[int, ...]] = {
    "AF": (1, 2, 3, 4),
    "WT": (1, 2, 3),
    "RC": (4,),
    "TC": (1, 3),
}
RARE_CLASS_LABELS: Tuple[int, int, int] = (1, 3, 4)


def _labels_without_channel(labels: Tensor) -> Tensor:
    if labels.ndim == 5:
        if labels.shape[1] != 1:
            raise ValueError("five-dimensional labels must have a singleton channel")
        labels = labels[:, 0]
    if labels.ndim != 4:
        raise ValueError("labels must have shape [B,D,H,W] or [B,1,D,H,W]")
    return labels.long()


def _validated_region(region: str) -> Tuple[int, ...]:
    try:
        return REGION_LABELS[region]
    except KeyError as error:
        raise KeyError("unknown region: {0}".format(region)) from error


def one_hot_labels(labels: Tensor, num_classes: int = 5) -> Tensor:
    labels = _labels_without_channel(labels)
    if labels.numel() and (int(labels.min()) < 0 or int(labels.max()) >= num_classes):
        raise ValueError("labels contain values outside [0, {0}]".format(num_classes - 1))
    encoded = F.one_hot(labels, num_classes=num_classes)
    return encoded.permute(0, 4, 1, 2, 3).contiguous().float()


def region_target(labels: Tensor, region: str) -> Tensor:
    labels = _labels_without_channel(labels)
    selected = _validated_region(region)
    result = torch.zeros_like(labels, dtype=torch.bool)
    for class_index in selected:
        result |= labels == class_index
    return result.float()


def region_probability(probabilities: Tensor, region: str) -> Tensor:
    if probabilities.ndim != 5 or probabilities.shape[1] != len(CLASS_NAMES):
        raise ValueError("probabilities must have shape [B,5,D,H,W]")
    selected = _validated_region(region)
    return probabilities[:, selected].sum(dim=1)


def rare_presence_and_fraction(labels: Tensor) -> Tuple[Tensor, Tensor]:
    labels = _labels_without_channel(labels)
    fractions = []
    for class_index in RARE_CLASS_LABELS:
        fractions.append((labels == class_index).float().mean(dim=(1, 2, 3)))
    fraction = torch.stack(fractions, dim=1)
    presence = (fraction > 0).to(dtype=torch.float32)
    return presence, fraction

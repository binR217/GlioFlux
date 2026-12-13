"""Approved EC-MTED final, hierarchy, evidence, and local-budget losses."""

from dataclasses import dataclass
from typing import Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .config import LossConfig
from .regions import one_hot_labels, rare_presence_and_fraction, region_probability, region_target
from .types import ECMTEDOutput, Tensor


def compute_class_weights(train_class_counts: Sequence[int]) -> Tensor:
    if len(train_class_counts) != 5:
        raise ValueError("five training class counts are required")
    counts = torch.as_tensor(train_class_counts, dtype=torch.float64)
    if bool((counts <= 0).any()):
        raise ValueError("training class counts must be positive")
    weights = counts.rsqrt()
    weights = weights / weights.mean()
    return weights.clamp(0.5, 2.0).float()


def _labels_at_size(labels: Tensor, spatial_size: Tuple[int, int, int]) -> Tensor:
    if labels.ndim == 5:
        labels = labels[:, 0]
    resized = F.interpolate(
        labels[:, None].float(), size=spatial_size, mode="nearest"
    )
    return resized[:, 0].long()


def weighted_ce_from_probabilities(
    probabilities: Tensor,
    labels: Tensor,
    class_weights: Tensor,
) -> Tensor:
    labels = _labels_at_size(labels, tuple(probabilities.shape[-3:]))
    log_probabilities = probabilities.float().clamp_min(1e-6).log()
    return F.nll_loss(
        log_probabilities,
        labels,
        weight=class_weights.to(device=probabilities.device, dtype=torch.float32),
    )


def present_aware_dice_loss(probabilities: Tensor, labels: Tensor) -> Tensor:
    probabilities = probabilities.float()
    labels = _labels_at_size(labels, tuple(probabilities.shape[-3:]))
    target = one_hot_labels(labels).to(probabilities.device)
    losses = []
    for class_index in range(1, 5):
        active = target[:, class_index].flatten(1).sum(dim=1) > 0
        if bool(active.any()):
            predicted = probabilities[active, class_index].flatten(1)
            expected = target[active, class_index].flatten(1)
            intersection = (predicted * expected).sum(dim=1)
            denominator = predicted.sum(dim=1) + expected.sum(dim=1)
            losses.append(1.0 - ((2.0 * intersection + 1e-5) / (denominator + 1e-5)).mean())
    if not losses:
        return probabilities.sum() * 0.0
    return torch.stack(losses).mean()


def _binary_dice_loss(probability: Tensor, target: Tensor) -> Tensor:
    probability = probability.float().flatten(1)
    target = target.float().flatten(1)
    intersection = (probability * target).sum(dim=1)
    denominator = probability.sum(dim=1) + target.sum(dim=1)
    return (1.0 - (2.0 * intersection + 1e-5) / (denominator + 1e-5)).mean()


def binary_region_dice_loss(probabilities: Tensor, labels: Tensor) -> Tensor:
    labels = _labels_at_size(labels, tuple(probabilities.shape[-3:]))
    losses = []
    for region in ("AF", "WT", "RC", "TC"):
        losses.append(
            _binary_dice_loss(
                region_probability(probabilities, region),
                region_target(labels, region).to(probabilities.device),
            )
        )
    return torch.stack(losses).mean()


def _one_voxel_internal_interface(left: Tensor, right: Tensor) -> Tensor:
    left = left.float()
    right = right.float()
    left_dilated = F.max_pool3d(left[:, None], kernel_size=3, stride=1, padding=1)[:, 0]
    right_dilated = F.max_pool3d(right[:, None], kernel_size=3, stride=1, padding=1)[:, 0]
    return (left_dilated * right_dilated).clamp(0.0, 1.0)


def _soft_internal_interface(left: Tensor, right: Tensor) -> Tensor:
    left = left.float().clamp(0.0, 1.0)
    right = right.float().clamp(0.0, 1.0)
    return (4.0 * left * right / (left + right).clamp_min(1e-6)).clamp(0.0, 1.0)


def _active_interface_loss(
    predicted_interface: Tensor,
    target_interface: Tensor,
    active: Tensor,
) -> Tensor:
    if not bool(active.any()):
        return predicted_interface.sum() * 0.0
    return F.smooth_l1_loss(
        predicted_interface[active], target_interface[active]
    )


def internal_interface_loss(probabilities: Tensor, labels: Tensor) -> Tensor:
    probabilities = probabilities.float()
    labels = _labels_at_size(labels, tuple(probabilities.shape[-3:]))
    target = one_hot_labels(labels).to(probabilities.device)

    netc_et_active = (
        target[:, (1, 3)].flatten(2).sum(dim=(1, 2)) > 0
    )
    netc_et = _active_interface_loss(
        _soft_internal_interface(probabilities[:, 1], probabilities[:, 3]),
        _one_voxel_internal_interface(target[:, 1], target[:, 3]),
        netc_et_active,
    )

    wt_target = target[:, 1:4].sum(dim=1)
    wt_probability = probabilities[:, 1:4].sum(dim=1)
    wt_rc_active = (
        (wt_target.flatten(1).sum(dim=1) + target[:, 4].flatten(1).sum(dim=1)) > 0
    )
    wt_rc = _active_interface_loss(
        _soft_internal_interface(wt_probability, probabilities[:, 4]),
        _one_voxel_internal_interface(wt_target, target[:, 4]),
        wt_rc_active,
    )
    return 0.5 * (netc_et + wt_rc)


def _state_loss(
    probabilities: Tensor,
    labels: Tensor,
    class_weights: Tensor,
) -> Tensor:
    return 0.5 * weighted_ce_from_probabilities(
        probabilities, labels, class_weights
    ) + 0.5 * present_aware_dice_loss(probabilities, labels)


def _binary_evidence_loss(logits: Tensor, target: Tensor) -> Tensor:
    target = target.float().to(logits.device)
    probability = torch.sigmoid(logits.float())
    return 0.5 * F.binary_cross_entropy_with_logits(logits.float(), target) + 0.5 * _binary_dice_loss(
        probability, target
    )


def evidence_supervision_loss(
    output: ECMTEDOutput,
    labels: Tensor,
    class_weights: Tensor,
    config: LossConfig,
) -> Tensor:
    state_indices = (2, 4, 5)
    state_weights = torch.tensor(
        config.state_scale_weights,
        dtype=torch.float32,
        device=output.probabilities.device,
    )
    state_weights = state_weights / state_weights.sum()
    state_losses = torch.stack(
        [
            _state_loss(output.states[index], labels, class_weights)
            for index in state_indices
        ]
    )
    nonterminal_state_loss = (state_losses * state_weights).sum()

    evidence_weights = torch.tensor(
        config.evidence_scale_weights,
        dtype=torch.float32,
        device=output.probabilities.device,
    )
    evidence_weights = evidence_weights / evidence_weights.sum()
    names = ("AF", "RC", "WT", "SNFH", "TC", "NETC", "ET")
    scale_losses = []
    for evidence in output.evidence:
        scaled_labels = _labels_at_size(labels, tuple(evidence.fused_logits.shape[-3:]))
        binary_losses = []
        for name in names:
            if name in ("AF", "RC", "WT", "TC"):
                target = region_target(scaled_labels, name)
            else:
                class_index = {"NETC": 1, "SNFH": 2, "ET": 3}[name]
                target = (scaled_labels == class_index).float()
            binary_losses.append(_binary_evidence_loss(evidence.hierarchy_logits[name], target))
        scale_losses.append(torch.stack(binary_losses).mean())
    evidence_map_loss = (torch.stack(scale_losses) * evidence_weights).sum()
    return 0.5 * (nonterminal_state_loss + evidence_map_loss)


def local_budget_loss(
    presence_logits: Tensor,
    predicted_fraction: Tensor,
    target_presence: Tensor,
    target_fraction: Tensor,
) -> Tuple[Tensor, Tensor]:
    target_presence = target_presence.float().to(presence_logits.device)
    target_fraction = target_fraction.float().to(predicted_fraction.device)
    presence_loss = F.binary_cross_entropy_with_logits(
        presence_logits.float(), target_presence
    )
    active = target_presence > 0.5
    if bool(active.any()):
        fraction_loss = F.smooth_l1_loss(
            torch.log1p(predicted_fraction.float()[active]),
            torch.log1p(target_fraction[active]),
        )
    else:
        fraction_loss = predicted_fraction.sum() * 0.0
    return presence_loss, fraction_loss


@dataclass
class ECMTEDLossOutput:
    total: Tensor
    final: Tensor
    hierarchy: Tensor
    evidence: Tensor
    budget: Tensor
    final_ce: Tensor
    final_dice: Tensor


class ECMTEDLoss(nn.Module):
    def __init__(self, class_weights: Tensor, config: LossConfig) -> None:
        super().__init__()
        if tuple(class_weights.shape) != (5,):
            raise ValueError("class_weights must have shape [5]")
        self.register_buffer("class_weights", class_weights.float())
        self.config = config

    def forward(self, output: ECMTEDOutput, labels: Tensor) -> ECMTEDLossOutput:
        probabilities = output.probabilities.float()
        final_ce = weighted_ce_from_probabilities(
            probabilities, labels, self.class_weights
        )
        final_dice = present_aware_dice_loss(probabilities, labels)
        final = self.config.final_ce_fraction * final_ce + self.config.final_dice_fraction * final_dice

        region_loss = binary_region_dice_loss(probabilities, labels)
        interface_loss = internal_interface_loss(probabilities, labels)
        hierarchy = 0.8 * region_loss + 0.2 * interface_loss
        evidence = evidence_supervision_loss(
            output, labels, self.class_weights, self.config
        )

        target_presence, target_fraction = rare_presence_and_fraction(labels)
        budget_terms = []
        for scale_evidence in output.evidence:
            presence_term, fraction_term = local_budget_loss(
                scale_evidence.rare_presence_logits,
                scale_evidence.rare_fraction,
                target_presence,
                target_fraction,
            )
            budget_terms.append(0.5 * (presence_term + fraction_term))
        budget = torch.stack(budget_terms).mean()
        total = (
            self.config.final_weight * final
            + self.config.hierarchy_weight * hierarchy
            + self.config.evidence_weight * evidence
            + self.config.budget_weight * budget
        )
        return ECMTEDLossOutput(
            total=total,
            final=final,
            hierarchy=hierarchy,
            evidence=evidence,
            budget=budget,
            final_ce=final_ce,
            final_dice=final_dice,
        )

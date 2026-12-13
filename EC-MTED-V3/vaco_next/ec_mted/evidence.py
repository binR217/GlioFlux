"""Modality-resolved evidence, reliability, hierarchy, and local tissue budgets."""

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .types import ScaleEvidence, Tensor


def _stable_logit(probability: Tensor) -> Tensor:
    probability = probability.clamp(1e-5, 1.0 - 1e-5)
    return torch.log(probability) - torch.log1p(-probability)


def hierarchy_from_tissue_logits(fused_logits: Tensor) -> Dict[str, Tensor]:
    if fused_logits.ndim != 5 or fused_logits.shape[1] != 5:
        raise ValueError("fused tissue logits must have shape [B,5,D,H,W]")
    probabilities = torch.softmax(fused_logits.float(), dim=1)
    hierarchy_probabilities = {
        "AF": probabilities[:, 1:5].sum(dim=1),
        "WT": probabilities[:, 1:4].sum(dim=1),
        "RC": probabilities[:, 4],
        "TC": probabilities[:, (1, 3)].sum(dim=1),
        "SNFH": probabilities[:, 2],
        "NETC": probabilities[:, 1],
        "ET": probabilities[:, 3],
    }
    return {name: _stable_logit(value) for name, value in hierarchy_probabilities.items()}


class LocalEvidenceBudget(nn.Module):
    """Calibrates patch-local NETC/ET/RC support directly from their evidence maps."""

    def __init__(self) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(3))
        self.log_presence_scale = nn.Parameter(torch.zeros(3))
        self.presence_bias = nn.Parameter(torch.zeros(3))
        self.log_fraction_scale = nn.Parameter(torch.zeros(3))
        self.fraction_bias = nn.Parameter(torch.zeros(3))

    def forward(self, fused_logits: Tensor) -> Tuple[Tensor, Tensor]:
        if fused_logits.ndim != 5 or fused_logits.shape[1] != 5:
            raise ValueError("fused tissue logits must have shape [B,5,D,H,W]")
        rare_logits = fused_logits[:, (1, 3, 4)].float()
        flat = rare_logits.flatten(2)
        temperature = F.softplus(self.log_temperature).add(0.1).view(1, 3, 1)
        normalized_lse = torch.logsumexp(flat / temperature, dim=2) * temperature.squeeze(2)
        normalized_lse = normalized_lse - math.log(float(flat.shape[2])) * temperature.squeeze(2)
        presence_scale = self.log_presence_scale.exp().view(1, 3)
        presence_logits = normalized_lse * presence_scale + self.presence_bias.view(1, 3)

        raw_fraction = torch.sigmoid(rare_logits).mean(dim=(2, 3, 4))
        calibrated = _stable_logit(raw_fraction)
        fraction_scale = self.log_fraction_scale.exp().view(1, 3)
        fraction = torch.sigmoid(calibrated * fraction_scale + self.fraction_bias.view(1, 3))
        return presence_logits, fraction


class EvidenceHead(nn.Module):
    """Produces tissue evidence for each modality and reliability-weighted fusion."""

    def __init__(self, feature_channels: int, hidden_channels: int = 24) -> None:
        super().__init__()
        self.feature_projection = nn.Sequential(
            nn.Conv3d(feature_channels, hidden_channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, hidden_channels),
            nn.GELU(),
        )
        self.modality_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(hidden_channels + 1, hidden_channels, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv3d(hidden_channels, 10, kernel_size=1),
                )
                for _ in range(4)
            ]
        )
        self.budget = LocalEvidenceBudget()

    def forward(self, feature: Tensor, images: Tensor) -> ScaleEvidence:
        if feature.ndim != 5:
            raise ValueError("feature must have shape [B,C,D,H,W]")
        if images.ndim != 5 or images.shape[1] != 4 or images.shape[0] != feature.shape[0]:
            raise ValueError("images must have shape [B,4,D,H,W]")
        projected = self.feature_projection(feature)
        outputs = []
        for modality, head in enumerate(self.modality_heads):
            resized_image = F.interpolate(
                images[:, modality : modality + 1].float(),
                size=feature.shape[-3:],
                mode="trilinear",
                align_corners=False,
            )
            outputs.append(head(torch.cat((projected, resized_image), dim=1)))
        stacked = torch.stack(outputs, dim=1)
        modality_logits = stacked[:, :, :5]
        reliability = torch.softmax(stacked[:, :, 5:], dim=1)
        fused_logits = (modality_logits * reliability).sum(dim=1)
        presence_logits, rare_fraction = self.budget(fused_logits)
        return ScaleEvidence(
            feature=feature,
            modality_logits=modality_logits,
            reliability=reliability,
            fused_logits=fused_logits,
            hierarchy_logits=hierarchy_from_tissue_logits(fused_logits),
            rare_presence_logits=presence_logits,
            rare_fraction=rare_fraction,
        )

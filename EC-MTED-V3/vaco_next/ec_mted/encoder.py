"""Encoder-only MedNeXt feature extractor with independent MRI modality stems."""

from typing import List

import torch
from torch import nn

from vaco_next.modern_baseline.model import ModernMedNeXtBlock, ModernMedNeXtDownBlock

from .config import ModelConfig
from .types import EncoderPyramid, Tensor


def _stage(channels: int, blocks: int) -> nn.Sequential:
    return nn.Sequential(
        *[
            ModernMedNeXtBlock(
                channels,
                channels,
                expansion_ratio=2,
                kernel_size=3,
                do_res=True,
            )
            for _ in range(blocks)
        ]
    )


class ModalityStem(nn.Module):
    def __init__(self, width: int = 8) -> None:
        super().__init__()
        groups = 4 if width % 4 == 0 else 1
        self.layers = nn.Sequential(
            nn.Conv3d(1, width, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, width),
            nn.GELU(),
        )

    def forward(self, image: Tensor) -> Tensor:
        if image.ndim != 5 or image.shape[1] != 1:
            raise ValueError("each modality stem expects [B,1,D,H,W]")
        return self.layers(image)


class ECMTEDEncoder(nn.Module):
    """Returns a feature pyramid and never produces segmentation logits."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.in_channels != config.modality_count:
            raise ValueError("one independent stem is required for every input modality")
        self.config = config
        self.modality_stems = nn.ModuleList(
            [ModalityStem(config.modality_stem_width) for _ in range(config.modality_count)]
        )
        stem_channels = config.modality_stem_width * config.modality_count
        channels = config.encoder_channels
        blocks = config.encoder_blocks
        self.fusion = nn.Conv3d(stem_channels, channels[0], kernel_size=1)
        self.full_stage = _stage(channels[0], blocks[0])
        self.down_full = ModernMedNeXtDownBlock(
            channels[0], channels[1], expansion_ratio=2, kernel_size=3, do_res=True
        )
        self.half_stage = _stage(channels[1], blocks[1])
        self.down_half = ModernMedNeXtDownBlock(
            channels[1], channels[2], expansion_ratio=2, kernel_size=3, do_res=True
        )
        self.quarter_stage = _stage(channels[2], blocks[2])
        self.down_quarter = ModernMedNeXtDownBlock(
            channels[2], channels[3], expansion_ratio=2, kernel_size=3, do_res=True
        )
        self.eighth_stage = _stage(channels[3], blocks[3])
        self.down_eighth = ModernMedNeXtDownBlock(
            channels[3], channels[4], expansion_ratio=2, kernel_size=3, do_res=True
        )
        self.bottleneck_stage = _stage(channels[4], blocks[4])

    def forward(self, images: Tensor) -> EncoderPyramid:
        if images.ndim != 5 or images.shape[1] != self.config.modality_count:
            raise ValueError("images must have shape [B,4,D,H,W]")
        stems: List[Tensor] = [
            stem(images[:, index : index + 1])
            for index, stem in enumerate(self.modality_stems)
        ]
        full = self.full_stage(self.fusion(torch.cat(stems, dim=1)))
        half = self.half_stage(self.down_full(full))
        quarter = self.quarter_stage(self.down_half(half))
        eighth = self.eighth_stage(self.down_quarter(quarter))
        bottleneck = self.bottleneck_stage(self.down_eighth(eighth))
        return EncoderPyramid(
            full=full,
            half=half,
            quarter=quarter,
            eighth=eighth,
            bottleneck=bottleneck,
        )

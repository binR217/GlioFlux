"""Mathematically equivalent PyTorch implementation of MedNeXt-v1 Small."""

from typing import Sequence, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class ModernMedNeXtBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expansion_ratio: int = 4,
        kernel_size: int = 7,
        do_res: bool = True,
    ) -> None:
        super().__init__()
        self.do_res = do_res
        self.conv1 = nn.Conv3d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=in_channels,
        )
        self.norm = nn.GroupNorm(num_groups=in_channels, num_channels=in_channels)
        self.conv2 = nn.Conv3d(in_channels, expansion_ratio * in_channels, kernel_size=1)
        self.act = nn.GELU()
        self.conv3 = nn.Conv3d(expansion_ratio * in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.act(self.conv2(self.norm(x)))
        x = self.conv3(x)
        return residual + x if self.do_res else x


class ModernMedNeXtDownBlock(ModernMedNeXtBlock):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expansion_ratio: int = 4,
        kernel_size: int = 7,
        do_res: bool = False,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            expansion_ratio=expansion_ratio,
            kernel_size=kernel_size,
            do_res=False,
        )
        self.resample_do_res = do_res
        if do_res:
            self.res_conv = nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=2)
        self.conv1 = nn.Conv3d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=2,
            padding=kernel_size // 2,
            groups=in_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = super().forward(x)
        if self.resample_do_res:
            result = result + self.res_conv(x)
        return result


class ModernMedNeXtUpBlock(ModernMedNeXtBlock):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expansion_ratio: int = 4,
        kernel_size: int = 7,
        do_res: bool = False,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            expansion_ratio=expansion_ratio,
            kernel_size=kernel_size,
            do_res=False,
        )
        self.resample_do_res = do_res
        if do_res:
            self.res_conv = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=1, stride=2)
        self.conv1 = nn.ConvTranspose3d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=2,
            padding=kernel_size // 2,
            groups=in_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = F.pad(super().forward(x), (1, 0, 1, 0, 1, 0))
        if self.resample_do_res:
            result = result + F.pad(self.res_conv(x), (1, 0, 1, 0, 1, 0))
        return result


class ModernOutBlock(nn.Module):
    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.conv_out = nn.ConvTranspose3d(in_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_out(x)


class ModernMedNeXt(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 32,
        num_classes: int = 4,
        expansion_ratio: Union[int, Sequence[int]] = 2,
        kernel_size: int = 3,
        deep_supervision: bool = True,
        block_counts: Sequence[int] = (2, 2, 2, 2, 2, 2, 2, 2, 2),
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if len(block_counts) != 9:
            raise ValueError("block_counts must contain nine stage depths")
        ratios = ([expansion_ratio] * 9 if isinstance(expansion_ratio, int) else list(expansion_ratio))
        if len(ratios) != 9:
            raise ValueError("expansion_ratio must be an int or contain nine values")

        self.do_ds = deep_supervision
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.stem = nn.Conv3d(in_channels, base_channels, kernel_size=1)

        def stage(channels: int, index: int) -> nn.Sequential:
            return nn.Sequential(
                *[
                    ModernMedNeXtBlock(
                        channels,
                        channels,
                        expansion_ratio=ratios[index],
                        kernel_size=kernel_size,
                        do_res=True,
                    )
                    for _ in range(block_counts[index])
                ]
            )

        self.enc_block_0 = stage(base_channels, 0)
        self.down_0 = ModernMedNeXtDownBlock(base_channels, base_channels * 2, ratios[1], kernel_size, True)
        self.enc_block_1 = stage(base_channels * 2, 1)
        self.down_1 = ModernMedNeXtDownBlock(base_channels * 2, base_channels * 4, ratios[2], kernel_size, True)
        self.enc_block_2 = stage(base_channels * 4, 2)
        self.down_2 = ModernMedNeXtDownBlock(base_channels * 4, base_channels * 8, ratios[3], kernel_size, True)
        self.enc_block_3 = stage(base_channels * 8, 3)
        self.down_3 = ModernMedNeXtDownBlock(base_channels * 8, base_channels * 16, ratios[4], kernel_size, True)
        self.bottleneck = stage(base_channels * 16, 4)
        self.up_3 = ModernMedNeXtUpBlock(base_channels * 16, base_channels * 8, ratios[5], kernel_size, True)
        self.dec_block_3 = stage(base_channels * 8, 5)
        self.up_2 = ModernMedNeXtUpBlock(base_channels * 8, base_channels * 4, ratios[6], kernel_size, True)
        self.dec_block_2 = stage(base_channels * 4, 6)
        self.up_1 = ModernMedNeXtUpBlock(base_channels * 4, base_channels * 2, ratios[7], kernel_size, True)
        self.dec_block_1 = stage(base_channels * 2, 7)
        self.up_0 = ModernMedNeXtUpBlock(base_channels * 2, base_channels, ratios[8], kernel_size, True)
        self.dec_block_0 = stage(base_channels, 8)
        self.out_0 = ModernOutBlock(base_channels, num_classes)

        # Preserves the official state schema and parameter count. It is deliberately
        # excluded from forward because modern training does not use legacy checkpoint wrappers.
        self.dummy_tensor = nn.Parameter(torch.ones(1))
        if deep_supervision:
            self.out_1 = ModernOutBlock(base_channels * 2, num_classes)
            self.out_2 = ModernOutBlock(base_channels * 4, num_classes)
            self.out_3 = ModernOutBlock(base_channels * 8, num_classes)
            self.out_4 = ModernOutBlock(base_channels * 16, num_classes)

    def _run(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(module, x, use_reentrant=False, preserve_rng_state=True)
        return module(x)

    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        x = self.stem(x)
        skip_0 = self._run(self.enc_block_0, x)
        x = self._run(self.down_0, skip_0)
        skip_1 = self._run(self.enc_block_1, x)
        x = self._run(self.down_1, skip_1)
        skip_2 = self._run(self.enc_block_2, x)
        x = self._run(self.down_2, skip_2)
        skip_3 = self._run(self.enc_block_3, x)
        x = self._run(self.down_3, skip_3)

        x = self._run(self.bottleneck, x)
        if self.do_ds:
            output_4 = self.out_4(x)
        x = self._run(self.dec_block_3, skip_3 + self._run(self.up_3, x))
        if self.do_ds:
            output_3 = self.out_3(x)
        x = self._run(self.dec_block_2, skip_2 + self._run(self.up_2, x))
        if self.do_ds:
            output_2 = self.out_2(x)
        x = self._run(self.dec_block_1, skip_1 + self._run(self.up_1, x))
        if self.do_ds:
            output_1 = self.out_1(x)
        x = self._run(self.dec_block_0, skip_0 + self._run(self.up_0, x))
        output_0 = self.out_0(x)
        if self.do_ds:
            return output_0, output_1, output_2, output_3, output_4
        return output_0


def create_modern_mednext_s(
    in_channels: int = 4,
    num_classes: int = 4,
    deep_supervision: bool = True,
    gradient_checkpointing: bool = False,
) -> ModernMedNeXt:
    return ModernMedNeXt(
        in_channels=in_channels,
        base_channels=32,
        num_classes=num_classes,
        expansion_ratio=2,
        kernel_size=3,
        deep_supervision=deep_supervision,
        block_counts=(2, 2, 2, 2, 2, 2, 2, 2, 2),
        gradient_checkpointing=gradient_checkpointing,
    )

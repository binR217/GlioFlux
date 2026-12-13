"""PyTorch-native synchronized BraTS spatial and intensity augmentation."""

import math
from dataclasses import dataclass
from typing import Tuple

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class AugmentationConfig:
    rotation_degrees: float = 30.0
    rotation_probability: float = 0.2
    scale_range: Tuple[float, float] = (0.7, 1.4)
    scale_probability: float = 0.2
    mirror_probability: float = 0.5
    noise_probability: float = 0.1
    blur_probability: float = 0.2
    brightness_probability: float = 0.15
    contrast_probability: float = 0.15
    low_resolution_probability: float = 0.25
    inverted_gamma_probability: float = 0.1
    gamma_probability: float = 0.3
    gamma_range: Tuple[float, float] = (0.7, 1.5)


def _uniform(generator: torch.Generator, device: torch.device, low: float, high: float) -> float:
    value = torch.rand((), generator=generator, device=device).item()
    return low + (high - low) * value


def _chance(generator: torch.Generator, device: torch.device, probability: float) -> bool:
    return bool(torch.rand((), generator=generator, device=device).item() < probability)


def _rotation_matrix(rx: float, ry: float, rz: float, scale: float, device: torch.device) -> torch.Tensor:
    sx, cx = math.sin(rx), math.cos(rx)
    sy, cy = math.sin(ry), math.cos(ry)
    sz, cz = math.sin(rz), math.cos(rz)
    rotation_x = torch.tensor(((1, 0, 0), (0, cx, -sx), (0, sx, cx)), device=device)
    rotation_y = torch.tensor(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)), device=device)
    rotation_z = torch.tensor(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)), device=device)
    return (rotation_z @ rotation_y @ rotation_x) / scale


def _gamma(channel: torch.Tensor, exponent: float) -> torch.Tensor:
    original_mean = channel.mean()
    original_std = channel.std(unbiased=False)
    minimum, maximum = channel.min(), channel.max()
    normalized = (channel - minimum) / (maximum - minimum).clamp_min(1e-7)
    transformed = normalized.pow(exponent) * (maximum - minimum) + minimum
    transformed_mean = transformed.mean()
    transformed_std = transformed.std(unbiased=False).clamp_min(1e-7)
    return (transformed - transformed_mean) * (original_std / transformed_std) + original_mean


class BaselineAugmenter:
    def __init__(self, config: AugmentationConfig = AugmentationConfig()) -> None:
        self.config = config

    def __call__(
        self,
        image: torch.Tensor,
        target: torch.Tensor,
        seed: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if image.ndim != 5 or target.ndim != 5 or target.shape[1] != 1:
            raise ValueError("expected image [B,C,D,H,W] and target [B,1,D,H,W]")
        if image.shape[0] != target.shape[0] or image.shape[2:] != target.shape[2:]:
            raise ValueError("image and target batch/spatial shapes must match")
        device = image.device
        generator = torch.Generator(device=device).manual_seed(int(seed))
        image = image.float().clone()
        target = target.long().clone()

        theta = []
        spatial_changed = False
        radians = math.radians(self.config.rotation_degrees)
        for _ in range(image.shape[0]):
            rotate = _chance(generator, device, self.config.rotation_probability)
            rescale = _chance(generator, device, self.config.scale_probability)
            angles = [
                _uniform(generator, device, -radians, radians) if rotate else 0.0
                for _ in range(3)
            ]
            scale = _uniform(generator, device, *self.config.scale_range) if rescale else 1.0
            matrix = _rotation_matrix(*angles, scale, device)
            theta.append(F.pad(matrix, (0, 1)))
            spatial_changed = spatial_changed or rotate or rescale
        if spatial_changed:
            theta_tensor = torch.stack(theta).to(dtype=image.dtype)
            grid = F.affine_grid(theta_tensor, image.shape, align_corners=False)
            image = F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            target = F.grid_sample(
                target.float(), grid, mode="nearest", padding_mode="zeros", align_corners=False
            ).long()

        for sample in range(image.shape[0]):
            for axis in (2, 3, 4):
                if _chance(generator, device, self.config.mirror_probability):
                    image[sample] = torch.flip(image[sample], (axis - 1,))
                    target[sample] = torch.flip(target[sample], (axis - 1,))

            if _chance(generator, device, self.config.noise_probability):
                std = _uniform(generator, device, 0.0, 0.1)
                image[sample] = image[sample] + torch.randn(
                    image[sample].shape,
                    generator=generator,
                    device=device,
                    dtype=image.dtype,
                ) * std

            if _chance(generator, device, self.config.blur_probability):
                for channel in range(image.shape[1]):
                    if _chance(generator, device, 0.5):
                        value = image[sample : sample + 1, channel : channel + 1]
                        image[sample, channel] = F.avg_pool3d(value, kernel_size=3, stride=1, padding=1)[0, 0]

            if _chance(generator, device, self.config.brightness_probability):
                image[sample] *= _uniform(generator, device, 0.75, 1.25)

            if _chance(generator, device, self.config.contrast_probability):
                factor = _uniform(generator, device, 0.75, 1.25)
                for channel in range(image.shape[1]):
                    value = image[sample, channel]
                    minimum, maximum, mean = value.min(), value.max(), value.mean()
                    image[sample, channel] = ((value - mean) * factor + mean).clamp(minimum, maximum)

            if _chance(generator, device, self.config.low_resolution_probability):
                for channel in range(image.shape[1]):
                    if _chance(generator, device, 0.5):
                        zoom = _uniform(generator, device, 0.5, 1.0)
                        original_size = image.shape[2:]
                        reduced_size = tuple(max(1, round(size * zoom)) for size in original_size)
                        value = image[sample : sample + 1, channel : channel + 1]
                        value = F.interpolate(value, size=reduced_size, mode="nearest")
                        value = F.interpolate(value, size=original_size, mode="trilinear", align_corners=False)
                        image[sample, channel] = value[0, 0]

            if _chance(generator, device, self.config.inverted_gamma_probability):
                for channel in range(image.shape[1]):
                    exponent = _uniform(generator, device, *self.config.gamma_range)
                    image[sample, channel] = -_gamma(-image[sample, channel], exponent)
            if _chance(generator, device, self.config.gamma_probability):
                for channel in range(image.shape[1]):
                    exponent = _uniform(generator, device, *self.config.gamma_range)
                    image[sample, channel] = _gamma(image[sample, channel], exponent)

        return image, target

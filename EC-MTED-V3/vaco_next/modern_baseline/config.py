"""Frozen configuration for modern MedNeXt baseline execution."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    device: str = "cuda"
    amp: bool = True
    channels_last_3d: bool = False
    deterministic: bool = False
    cudnn_benchmark: bool = True
    allow_tf32: bool = True
    learning_rate: float = 1e-3
    weight_decay: float = 3e-5
    adam_epsilon: float = 1e-4
    gradient_clip_norm: float = 12.0

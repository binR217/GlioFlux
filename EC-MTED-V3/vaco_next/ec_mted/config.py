"""Immutable EC-MTED architecture and protocol configuration."""

from dataclasses import dataclass, field
from typing import Tuple

import torch

from vaco_next.modern_baseline.transforms import AugmentationConfig


def autocast_dtype(device_type: str, configured_dtype: str) -> torch.dtype:
    """Resolve the protocol AMP dtype without silently falling back to FP16."""
    if device_type != "cuda":
        return torch.bfloat16
    if configured_dtype == "bfloat16":
        return torch.bfloat16
    if configured_dtype == "float16":
        return torch.float16
    raise ValueError("unsupported AMP dtype: {0}".format(configured_dtype))


@dataclass(frozen=True)
class ModelConfig:
    in_channels: int = 4
    num_classes: int = 5
    modality_count: int = 4
    modality_stem_width: int = 8
    encoder_channels: Tuple[int, int, int, int, int] = (32, 64, 128, 192, 256)
    encoder_blocks: Tuple[int, int, int, int, int] = (1, 1, 1, 1, 2)
    feature_lift_blocks: int = 1
    evidence_hidden_channels: int = 24


@dataclass(frozen=True)
class EvolutionConfig:
    steps_by_scale: Tuple[int, int, int, int] = (2, 2, 1, 1)
    simplex_epsilon: float = 1e-6
    transition_eta: float = 0.95
    equilibrium_energy_bound: float = 4.0
    ramp_epochs: int = 50
    max_displacement_voxels: float = 1.5
    max_diffusion_strength: float = 0.25
    diffusion_similarity_scale: float = 4.0
    diffusion_boundary_scale: float = 2.0
    diffusion_residual_bound: float = 0.5
    semantic_gate_floor: float = 0.10
    global_rule_context_channels: int = 3392


@dataclass(frozen=True)
class LossConfig:
    final_weight: float = 1.0
    hierarchy_weight: float = 0.20
    evidence_weight: float = 0.10
    budget_weight: float = 0.05
    final_ce_fraction: float = 0.5
    final_dice_fraction: float = 0.5
    state_scale_weights: Tuple[int, int, int] = (1, 2, 4)
    evidence_scale_weights: Tuple[int, int, int, int] = (1, 2, 4, 8)


@dataclass(frozen=True)
class TrainingConfig:
    patch_size: Tuple[int, int, int] = (128, 128, 128)
    batch_size: int = 2
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 2
    channels_last_3d: bool = True
    cudnn_benchmark: bool = True
    allow_tf32: bool = True
    use_gradient_checkpointing: bool = False
    amp_dtype: str = "bfloat16"
    max_update_seconds: float = 1.40
    steps_per_epoch: int = 250
    max_epochs: int = 1000
    learning_rate: float = 1e-3
    weight_decay: float = 3e-5
    adam_epsilon: float = 1e-4
    poly_power: float = 0.9
    planned_updates: int = 250_000
    gradient_clip_norm: float = 12.0
    initial_amp_scale: float = 1024.0
    amp_growth_interval: int = 10_000
    full_validation_epochs: Tuple[int, ...] = (100, 200, 400, 600, 800, 1000)
    source_batch_order: Tuple[str, str] = ("PDGM", "ALPTDG")
    crop_mode_probabilities: Tuple[float, float, float] = (0.35, 0.35, 0.30)
    nonfinite_patience: int = 2
    amp_overflow_patience: int = 4


@dataclass(frozen=True)
class EvaluationConfig:
    sliding_window_overlap: float = 0.5
    tta_views: int = 8
    primary_acceptance: float = 0.8363
    primary_target: float = 0.8400
    netc_acceptance: float = 0.8302
    et_acceptance: float = 0.8022
    rc_acceptance: float = 0.8253
    easy_tissue_max_regression: float = 0.005
    epoch_200_reference: float = 0.7973825
    epoch_200_min_gain: float = 0.005
    approved_baseline_validation_sha256: str = (
        "da2e4eb41fb6e277c19f8313b59f371a34784b0606f03c309a2940afad100485"
    )


@dataclass(frozen=True)
class ECMTEDConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    protocol_version: str = "ec-mted-v3"

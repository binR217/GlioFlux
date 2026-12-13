"""Typed tensors exchanged by EC-MTED components."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

Tensor = torch.Tensor


@dataclass
class EncoderPyramid:
    full: Tensor
    half: Tensor
    quarter: Tensor
    eighth: Tensor
    bottleneck: Tensor


@dataclass
class ScaleEvidence:
    feature: Tensor
    modality_logits: Tensor
    reliability: Tensor
    fused_logits: Tensor
    hierarchy_logits: Dict[str, Tensor]
    rare_presence_logits: Tensor
    rare_fraction: Tensor


@dataclass
class EvolutionTrace:
    before: Optional[Tensor]
    assimilated: Optional[Tensor]
    transported: Optional[Tensor]
    diffused: Optional[Tensor]
    terminal: Tensor
    velocity: Optional[Tensor]
    diffusion_weights: Optional[Tensor]
    budget_penalty: Optional[Tensor]
    conductance: Optional[Tensor]
    transition: Optional[Tensor]
    net_exchange: Optional[Tensor]
    simplex_max_error: Tensor
    mean_displacement: Tensor
    mean_diffusion_strength: Tensor
    mean_exchange: Tensor
    mean_conductance: Tensor


@dataclass
class ECMTEDOutput:
    probabilities: Tensor
    log_probabilities: Tensor
    states: Tuple[Tensor, ...]
    evidence: Tuple[ScaleEvidence, ...]
    traces: Tuple[EvolutionTrace, ...]

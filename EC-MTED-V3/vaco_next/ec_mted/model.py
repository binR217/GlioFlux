"""End-to-end EC-MTED model with evolution as the only decoder."""

from typing import List

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .config import ECMTEDConfig
from .encoder import ECMTEDEncoder
from .evidence import EvidenceHead
from .evolution import FeatureLiftStage, MarkovEvolutionCell
from .operators import simplex_floor
from .types import ECMTEDOutput, EvolutionTrace, ScaleEvidence, Tensor


class ECMTED(nn.Module):
    def __init__(self, config: ECMTEDConfig = ECMTEDConfig()) -> None:
        super().__init__()
        self.config = config
        channels = config.model.encoder_channels
        self.encoder = ECMTEDEncoder(config.model)
        self.feature_lifts = nn.ModuleList(
            [
                FeatureLiftStage(channels[4], channels[3], channels[3]),
                FeatureLiftStage(channels[3], channels[2], channels[2]),
                FeatureLiftStage(channels[2], channels[1], channels[1]),
                FeatureLiftStage(
                    channels[1], channels[0], channels[0], refine_in_fp32=True
                ),
            ]
        )
        self.evidence_heads = nn.ModuleList(
            [
                EvidenceHead(channels[3], config.model.evidence_hidden_channels),
                EvidenceHead(channels[2], config.model.evidence_hidden_channels),
                EvidenceHead(channels[1], config.model.evidence_hidden_channels),
                EvidenceHead(channels[0], config.model.evidence_hidden_channels),
            ]
        )
        cell_channels = (channels[3], channels[3], channels[2], channels[2], channels[1], channels[0])
        self.evolution_cells = nn.ModuleList(
            [
                MarkovEvolutionCell(
                    value,
                    config.evolution,
                    rule_path_in_fp32=index == len(cell_channels) - 1,
                )
                for index, value in enumerate(cell_channels)
            ]
        )

    @staticmethod
    def _light_trace(
        terminal: Tensor,
        simplex_max_error: Tensor,
        mean_displacement: Tensor,
        mean_diffusion_strength: Tensor,
        mean_exchange: Tensor,
        mean_conductance: Tensor,
    ) -> EvolutionTrace:
        return EvolutionTrace(
            before=None,
            assimilated=None,
            transported=None,
            diffused=None,
            terminal=terminal,
            velocity=None,
            diffusion_weights=None,
            budget_penalty=None,
            conductance=None,
            transition=None,
            net_exchange=None,
            simplex_max_error=simplex_max_error,
            mean_displacement=mean_displacement,
            mean_diffusion_strength=mean_diffusion_strength,
            mean_exchange=mean_exchange,
            mean_conductance=mean_conductance,
        )

    @staticmethod
    def _checkpoint_evidence(
        head: EvidenceHead,
        feature: Tensor,
        images: Tensor,
    ) -> ScaleEvidence:
        hierarchy_names = ("AF", "WT", "RC", "TC", "SNFH", "NETC", "ET")

        def evaluate(active_feature: Tensor, active_images: Tensor):
            evidence = head(active_feature, active_images)
            return (
                evidence.modality_logits,
                evidence.reliability,
                evidence.fused_logits,
                evidence.rare_presence_logits,
                evidence.rare_fraction,
            ) + tuple(evidence.hierarchy_logits[name] for name in hierarchy_names)

        values = checkpoint(evaluate, feature, images, use_reentrant=False)
        return ScaleEvidence(
            feature=feature,
            modality_logits=values[0],
            reliability=values[1],
            fused_logits=values[2],
            rare_presence_logits=values[3],
            rare_fraction=values[4],
            hierarchy_logits={
                name: values[index + 5] for index, name in enumerate(hierarchy_names)
            },
        )

    def forward(
        self,
        images: Tensor,
        epoch: int = 1000,
        return_diagnostics: bool = False,
    ) -> ECMTEDOutput:
        if images.ndim != 5 or images.shape[1] != self.config.model.in_channels:
            raise ValueError("images must have shape [B,4,D,H,W]")
        lightweight_training = (
            self.training and torch.is_grad_enabled() and not return_diagnostics
        )
        pyramid = self.encoder(images)
        skip_features = (pyramid.eighth, pyramid.quarter, pyramid.half, pyramid.full)
        scale_features: List[Tensor] = []
        lower = pyramid.bottleneck
        for scale_index, (lift, skip) in enumerate(zip(self.feature_lifts, skip_features)):
            if (
                lightweight_training
                and self.config.training.use_gradient_checkpointing
                and scale_index >= 2
            ):
                lower = checkpoint(lift, lower, skip, use_reentrant=False)
            else:
                lower = lift(lower, skip)
            scale_features.append(lower)
        scale_evidence: List[ScaleEvidence] = []
        for scale_index, (head, feature) in enumerate(zip(self.evidence_heads, scale_features)):
            if (
                lightweight_training
                and self.config.training.use_gradient_checkpointing
                and scale_index >= 2
            ):
                scale_evidence.append(
                    self._checkpoint_evidence(head, feature, images)
                )
            else:
                scale_evidence.append(head(feature, images))

        state = simplex_floor(
            torch.softmax(scale_evidence[0].fused_logits.float(), dim=1),
            self.config.evolution.simplex_epsilon,
        )
        states: List[Tensor] = [state]
        traces: List[EvolutionTrace] = []
        strength = min(1.0, max(0.0, float(epoch) / float(self.config.evolution.ramp_epochs)))
        cell_index = 0
        for scale_index, step_count in enumerate(self.config.evolution.steps_by_scale):
            evidence = scale_evidence[scale_index]
            for _ in range(step_count):
                cell = self.evolution_cells[cell_index]
                if lightweight_training and scale_index >= 2:
                    def evolve(
                        active_state: Tensor,
                        active_cell=cell,
                        active_evidence=evidence,
                        active_strength=strength,
                    ):
                        active_trace = active_cell(
                            active_state,
                            active_evidence,
                            active_strength,
                            return_diagnostics=False,
                        )
                        return (
                            active_trace.terminal,
                            active_trace.simplex_max_error,
                            active_trace.mean_displacement,
                            active_trace.mean_diffusion_strength,
                            active_trace.mean_exchange,
                            active_trace.mean_conductance,
                        )

                    if self.config.training.use_gradient_checkpointing:
                        evolved = checkpoint(evolve, state, use_reentrant=False)
                    else:
                        evolved = evolve(state)
                    state = evolved[0]
                    trace = self._light_trace(*evolved)
                else:
                    trace = cell(
                        state,
                        evidence,
                        strength,
                        return_diagnostics=return_diagnostics,
                    )
                    state = trace.terminal
                traces.append(trace)
                states.append(state)
                cell_index += 1
        probabilities = states[-1]
        return ECMTEDOutput(
            probabilities=probabilities,
            log_probabilities=probabilities.clamp_min(
                self.config.evolution.simplex_epsilon
            ).log(),
            states=tuple(states),
            evidence=tuple(scale_evidence),
            traces=tuple(traces),
        )

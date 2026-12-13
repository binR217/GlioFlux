"""Multi-scale feature lift and explicit EC-MTED evolution cells."""

import math
from typing import Tuple

import torch
import torch.nn.functional as F
from torch import nn

from vaco_next.modern_baseline.model import ModernMedNeXtBlock

from .config import EvolutionConfig
from .operators import (
    anisotropic_diffusion,
    evidence_diffusion_prior,
    evidence_assimilation,
    reversible_markov_exchange,
    semi_lagrangian_transport,
    simplex_floor,
)
from .types import EvolutionTrace, ScaleEvidence, Tensor


def bounded_assimilation_strength(logit: Tensor, strength: float) -> Tensor:
    """Return a learnable evidence gain bounded by the active ramp strength."""
    if not 0.0 <= float(strength) <= 1.0:
        raise ValueError("evolution strength must be in [0,1]")
    return torch.sigmoid(logit.float()) * float(strength)


def _interface_gate(left: Tensor, right: Tensor, floor: float) -> Tensor:
    if not 0.0 < float(floor) < 1.0:
        raise ValueError("semantic gate floor must be in (0,1)")
    support = left + right
    interface = (4.0 * left * right / support.clamp_min(1e-6)).clamp(0.0, 1.0)
    return float(floor) + (1.0 - float(floor)) * interface


def hierarchy_conductance_gates(
    hierarchy_logits,
    floor: float,
) -> Tensor:
    """Map the four approved hierarchy relations onto the ten class pairs."""
    required = ("AF", "WT", "RC", "TC", "SNFH", "NETC", "ET")
    missing = [name for name in required if name not in hierarchy_logits]
    if missing:
        raise KeyError("missing hierarchy gates: {0}".format(", ".join(missing)))
    probability = {name: torch.sigmoid(hierarchy_logits[name].float()) for name in required}
    af_bg = _interface_gate(1.0 - probability["AF"], probability["AF"], floor)
    rc_wt = _interface_gate(probability["RC"], probability["WT"], floor)
    snfh_tc = _interface_gate(probability["SNFH"], probability["TC"], floor)
    netc_et = _interface_gate(probability["NETC"], probability["ET"], floor)
    # CLASS_PAIRS order: 01,02,03,04,12,13,14,23,24,34.
    return torch.stack(
        (
            af_bg,
            af_bg,
            af_bg,
            af_bg,
            snfh_tc,
            netc_et,
            rc_wt,
            snfh_tc,
            rc_wt,
            rc_wt,
        ),
        dim=1,
    )


class FeatureLiftStage(nn.Module):
    """Lifts features for evidence/rule prediction, not for direct segmentation."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        refine_in_fp32: bool = False,
    ) -> None:
        super().__init__()
        self.refine_in_fp32 = bool(refine_in_fp32)
        self.up_projection = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        if skip_channels != out_channels:
            raise ValueError("additive feature lift requires skip_channels == out_channels")
        expansion_ratio = 1 if out_channels <= 32 else 4
        self.refine = ModernMedNeXtBlock(
            out_channels,
            out_channels,
            expansion_ratio=expansion_ratio,
            kernel_size=3,
            do_res=True,
        )

    def forward(self, lower: Tensor, skip: Tensor) -> Tensor:
        lifted = self.up_projection(lower)
        lifted = F.interpolate(lifted, size=skip.shape[-3:], mode="trilinear", align_corners=False)
        fused = lifted + skip
        if self.refine_in_fp32:
            with torch.autocast(device_type=fused.device.type, enabled=False):
                return self.refine(fused.float())
        return self.refine(fused)


class GlobalRuleContext(nn.Module):
    """Patch context that modulates rules without predicting tissue masks."""

    def __init__(self, channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.layers = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, channels),
            nn.Tanh(),
        )

    def forward(self, feature: Tensor) -> Tensor:
        modulation = self.layers(self.pool(feature)).view(feature.shape[0], feature.shape[1], 1, 1, 1)
        return feature * (1.0 + 0.1 * modulation)


class MarkovEvolutionCell(nn.Module):
    def __init__(
        self,
        feature_channels: int,
        config: EvolutionConfig,
        rule_path_in_fp32: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.rule_path_in_fp32 = bool(rule_path_in_fp32)
        expansion_ratio = 1 if feature_channels <= 32 else 4
        self.context_block = ModernMedNeXtBlock(
            feature_channels,
            feature_channels,
            expansion_ratio=expansion_ratio,
            kernel_size=3,
            do_res=True,
        )
        self.global_context = GlobalRuleContext(
            feature_channels, config.global_rule_context_channels
        )
        rule_channels = 24 if feature_channels <= 32 else 64
        self.rule_projection = nn.Sequential(
            nn.Conv3d(feature_channels + 10, rule_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, rule_channels),
            nn.GELU(),
            nn.Conv3d(
                rule_channels,
                rule_channels,
                kernel_size=3,
                padding=1,
                groups=rule_channels,
                bias=False,
            ),
            nn.GroupNorm(8, rule_channels),
            nn.GELU(),
        )
        self.velocity_head = nn.Conv3d(rule_channels, 3, kernel_size=1)
        self.diffusion_head = nn.Conv3d(rule_channels, 7, kernel_size=1)
        self.conductance_head = nn.Conv3d(rule_channels, 10, kernel_size=1)
        self.assimilation_log_strength = nn.Parameter(torch.tensor(-0.5))
        self.budget_log_strength = nn.Parameter(torch.zeros(3))

    def _budget_penalty(
        self,
        state: Tensor,
        evidence: ScaleEvidence,
        strength: float,
    ) -> Tensor:
        rare_state = state[:, (1, 3, 4)]
        current_fraction = rare_state.mean(dim=(2, 3, 4))
        supported_fraction = evidence.rare_fraction.float()
        unsupported = torch.relu(current_fraction - supported_fraction)
        absence = torch.sigmoid(-evidence.rare_presence_logits.float())
        penalty = F.softplus(self.budget_log_strength).view(1, 3)
        penalty = penalty * (unsupported + absence * current_fraction) * float(strength)
        spatial_shape = state.shape[-3:]
        expanded = [
            state.new_zeros((state.shape[0], 1) + spatial_shape),
            penalty[:, 0:1, None, None, None].expand(-1, -1, *spatial_shape),
            state.new_zeros((state.shape[0], 1) + spatial_shape),
            penalty[:, 1:2, None, None, None].expand(-1, -1, *spatial_shape),
            penalty[:, 2:3, None, None, None].expand(-1, -1, *spatial_shape),
        ]
        return torch.cat(expanded, dim=1)

    def forward(
        self,
        state: Tensor,
        evidence: ScaleEvidence,
        strength: float,
        return_diagnostics: bool = False,
    ) -> EvolutionTrace:
        if not 0.0 <= strength <= 1.0:
            raise ValueError("evolution strength must be in [0,1]")
        state = F.interpolate(
            state.float(), size=evidence.feature.shape[-3:], mode="trilinear", align_corners=False
        )
        before = simplex_floor(state, self.config.simplex_epsilon)

        def generate_rules(active_feature: Tensor):
            feature = self.global_context(self.context_block(active_feature))
            rule_input = torch.cat(
                (feature, evidence.fused_logits.float(), before), dim=1
            )
            rules = self.rule_projection(rule_input)
            return (
                self.velocity_head(rules),
                self.diffusion_head(rules),
                self.conductance_head(rules),
            )

        if self.rule_path_in_fp32:
            with torch.autocast(device_type=evidence.feature.device.type, enabled=False):
                raw_velocity, diffusion_rules, conductance_logits = generate_rules(
                    evidence.feature.float()
                )
        else:
            raw_velocity, diffusion_rules, conductance_logits = generate_rules(
                evidence.feature
            )

        alpha = bounded_assimilation_strength(
            self.assimilation_log_strength, strength
        )
        assimilated = evidence_assimilation(
            before,
            evidence.fused_logits,
            alpha,
            self.config.simplex_epsilon,
        )
        transported = semi_lagrangian_transport(
            assimilated,
            raw_velocity * float(strength),
            self.config.max_displacement_voxels,
            self.config.simplex_epsilon,
        )
        velocity = (
            torch.tanh(raw_velocity.float() * float(strength))
            * self.config.max_displacement_voxels
        )

        tissue_probabilities = torch.softmax(evidence.fused_logits.float(), dim=1)
        hierarchy_probabilities = torch.stack(
            tuple(
                torch.sigmoid(evidence.hierarchy_logits[name].float())
                for name in ("AF", "WT", "RC", "TC", "SNFH", "NETC", "ET")
            ),
            dim=1,
        )
        diffusion_prior, boundary_barrier = evidence_diffusion_prior(
            tissue_probabilities,
            hierarchy_probabilities,
            self.config.diffusion_similarity_scale,
            self.config.diffusion_boundary_scale,
        )
        direction_logits = diffusion_prior + self.config.diffusion_residual_bound * torch.tanh(
            diffusion_rules[:, :6].float()
        )
        beta = (
            torch.sigmoid(diffusion_rules[:, 6:7].float())
            * self.config.max_diffusion_strength
            * float(strength)
            * boundary_barrier
        )
        diffused, diffusion_weights = anisotropic_diffusion(
            transported,
            direction_logits,
            beta,
            self.config.simplex_epsilon,
        )
        budget_penalty = self._budget_penalty(diffused, evidence, strength)
        if strength < 1.0:
            conductance_logits = conductance_logits + math.log(max(float(strength), 1e-6))
        terminal, transition, conductance, net_exchange = reversible_markov_exchange(
            diffused,
            evidence.fused_logits,
            conductance_logits,
            budget_penalty,
            self.config.transition_eta,
            self.config.simplex_epsilon,
            return_dense_trace=return_diagnostics,
            equilibrium_energy_bound=self.config.equilibrium_energy_bound,
            conductance_gate=hierarchy_conductance_gates(
                evidence.hierarchy_logits,
                self.config.semantic_gate_floor,
            ),
        )
        simplex_max_error = (terminal.sum(dim=1) - 1.0).abs().max().detach()
        mean_displacement = velocity.square().sum(dim=1).sqrt().mean().detach()
        mean_diffusion_strength = beta.mean().detach()
        mean_exchange = (
            0.5 * (terminal - diffused).abs().sum(dim=1).mean()
        ).detach()
        mean_conductance = conductance.mean().detach()
        return EvolutionTrace(
            before=before,
            assimilated=assimilated,
            transported=transported,
            diffused=diffused,
            terminal=terminal,
            velocity=velocity,
            diffusion_weights=diffusion_weights,
            budget_penalty=budget_penalty,
            conductance=conductance,
            transition=transition,
            net_exchange=net_exchange,
            simplex_max_error=simplex_max_error,
            mean_displacement=mean_displacement,
            mean_diffusion_strength=mean_diffusion_strength,
            mean_exchange=mean_exchange,
            mean_conductance=mean_conductance,
        )

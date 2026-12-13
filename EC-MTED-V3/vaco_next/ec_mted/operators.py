"""FP32, simplex-preserving operators used by the EC-MTED decoder."""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .types import Tensor

CLASS_PAIRS = (
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (1, 2),
    (1, 3),
    (1, 4),
    (2, 3),
    (2, 4),
    (3, 4),
)


def _pair_incidence(reference: Tensor) -> Tuple[Tensor, Tensor]:
    left = reference.new_zeros((len(CLASS_PAIRS), 5))
    right = reference.new_zeros((len(CLASS_PAIRS), 5))
    for pair_index, (left_class, right_class) in enumerate(CLASS_PAIRS):
        left[pair_index, left_class] = 1.0
        right[pair_index, right_class] = 1.0
    return left, right


def _require_finite(name: str, tensor: Tensor) -> None:
    if not bool(torch.isfinite(tensor).all()):
        raise FloatingPointError("{0} received non-finite values".format(name))


def simplex_floor(probabilities: Tensor, epsilon: float = 1e-6) -> Tensor:
    """Project a nonnegative tensor onto a probability simplex with a strict floor."""
    _require_finite("simplex_floor", probabilities)
    p = probabilities.float().clamp_min(0.0)
    classes = p.shape[1]
    if classes * epsilon >= 1.0:
        raise ValueError("epsilon is too large for the number of classes")
    total = p.sum(dim=1, keepdim=True)
    uniform = torch.full_like(p, 1.0 / float(classes))
    normalized = torch.where(total > epsilon, p / total.clamp_min(epsilon), uniform)
    requested_floor = p.new_tensor(float(epsilon))
    floor_value = torch.nextafter(requested_floor, p.new_tensor(float("inf")))
    return normalized * (1.0 - classes * floor_value) + floor_value


def evidence_assimilation(
    state: Tensor,
    evidence: Tensor,
    alpha: Tensor,
    epsilon: float,
) -> Tensor:
    _require_finite("evidence_assimilation.state", state)
    _require_finite("evidence_assimilation.evidence", evidence)
    _require_finite("evidence_assimilation.alpha", alpha)
    prior = simplex_floor(state, epsilon)
    logits = prior.clamp_min(epsilon).log() + alpha.float() * evidence.float()
    return simplex_floor(torch.softmax(logits, dim=1), epsilon)


def _identity_grid(state: Tensor) -> Tensor:
    depth, height, width = state.shape[-3:]
    z = torch.linspace(-1.0, 1.0, depth, dtype=state.dtype, device=state.device)
    y = torch.linspace(-1.0, 1.0, height, dtype=state.dtype, device=state.device)
    x = torch.linspace(-1.0, 1.0, width, dtype=state.dtype, device=state.device)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    grid = torch.stack((xx, yy, zz), dim=-1)
    return grid.unsqueeze(0).expand(state.shape[0], -1, -1, -1, -1)


def semi_lagrangian_transport(
    state: Tensor,
    velocity: Tensor,
    max_displacement: float,
    epsilon: float,
) -> Tensor:
    _require_finite("semi_lagrangian_transport.state", state)
    _require_finite("semi_lagrangian_transport.velocity", velocity)
    state32 = simplex_floor(state, epsilon)
    velocity32 = velocity.float()
    if velocity32.ndim != 5 or velocity32.shape[1] != 3:
        raise ValueError("velocity must have shape [B,3,D,H,W]")
    if tuple(velocity32.shape[0:1] + velocity32.shape[2:]) != tuple(
        state32.shape[0:1] + state32.shape[2:]
    ):
        raise ValueError("velocity and state spatial shapes must match")
    depth, height, width = state32.shape[-3:]
    displacement = torch.tanh(velocity32) * float(max_displacement)
    scales = displacement.new_tensor(
        (
            2.0 / max(width - 1, 1),
            2.0 / max(height - 1, 1),
            2.0 / max(depth - 1, 1),
        )
    ).view(1, 3, 1, 1, 1)
    normalized = (displacement * scales).permute(0, 2, 3, 4, 1)
    sampling_grid = _identity_grid(state32) - normalized
    transported = F.grid_sample(
        state32,
        sampling_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return simplex_floor(transported, epsilon)


def _six_neighbours(state: Tensor) -> Tensor:
    depth, height, width = state.shape[-3:]
    padded = F.pad(state, (1, 1, 1, 1, 1, 1), mode="replicate")
    neighbours = (
        padded[:, :, 0:depth, 1 : height + 1, 1 : width + 1],
        padded[:, :, 2 : depth + 2, 1 : height + 1, 1 : width + 1],
        padded[:, :, 1 : depth + 1, 0:height, 1 : width + 1],
        padded[:, :, 1 : depth + 1, 2 : height + 2, 1 : width + 1],
        padded[:, :, 1 : depth + 1, 1 : height + 1, 0:width],
        padded[:, :, 1 : depth + 1, 1 : height + 1, 2 : width + 2],
    )
    return torch.stack(neighbours, dim=2)


def evidence_diffusion_prior(
    tissue_probabilities: Tensor,
    hierarchy_probabilities: Tensor,
    similarity_scale: float,
    boundary_scale: float,
) -> Tuple[Tensor, Tensor]:
    """Build six-direction diffusion evidence and a local boundary barrier.

    The directional term is high only when the neighbouring MRI-derived tissue
    evidence is similar.  The barrier suppresses the total diffusion strength
    whenever any hierarchy relation has a strong local discontinuity.
    """
    _require_finite("evidence_diffusion_prior.tissue", tissue_probabilities)
    _require_finite("evidence_diffusion_prior.hierarchy", hierarchy_probabilities)
    tissue = tissue_probabilities.float()
    hierarchy = hierarchy_probabilities.float()
    if tissue.ndim != 5 or hierarchy.ndim != 5:
        raise ValueError("evidence diffusion inputs must have shape [B,C,D,H,W]")
    if tissue.shape[0] != hierarchy.shape[0] or tissue.shape[-3:] != hierarchy.shape[-3:]:
        raise ValueError("tissue and hierarchy evidence must share batch/spatial shapes")
    if similarity_scale < 0.0 or boundary_scale < 0.0:
        raise ValueError("diffusion evidence scales must be nonnegative")

    tissue_delta = (
        _six_neighbours(tissue) - tissue.unsqueeze(2)
    ).abs().mean(dim=1)
    hierarchy_delta = (
        _six_neighbours(hierarchy) - hierarchy.unsqueeze(2)
    ).abs().mean(dim=1)
    direction_logits = (
        -float(similarity_scale) * tissue_delta
        - float(boundary_scale) * hierarchy_delta
    )
    strongest_boundary = hierarchy_delta.max(dim=1, keepdim=True).values
    boundary_barrier = torch.exp(-float(boundary_scale) * strongest_boundary).clamp(0.0, 1.0)
    return direction_logits, boundary_barrier


def anisotropic_diffusion(
    state: Tensor,
    neighbour_logits: Tensor,
    beta: Tensor,
    epsilon: float,
) -> Tuple[Tensor, Tensor]:
    _require_finite("anisotropic_diffusion.state", state)
    _require_finite("anisotropic_diffusion.neighbour_logits", neighbour_logits)
    _require_finite("anisotropic_diffusion.beta", beta)
    state32 = simplex_floor(state, epsilon)
    logits32 = neighbour_logits.float()
    if logits32.shape != (state32.shape[0], 6) + tuple(state32.shape[-3:]):
        raise ValueError("neighbour_logits must have shape [B,6,D,H,W]")
    weights = torch.softmax(logits32, dim=1)
    neighbour_average = (_six_neighbours(state32) * weights.unsqueeze(1)).sum(dim=2)
    beta32 = beta.float().clamp(0.0, 1.0)
    diffused = (1.0 - beta32) * state32 + beta32 * neighbour_average
    return simplex_floor(diffused, epsilon), weights


def reversible_markov_exchange(
    state: Tensor,
    equilibrium_logits: Tensor,
    conductance_logits: Tensor,
    budget_penalty: Tensor,
    eta: float,
    epsilon: float,
    return_dense_trace: bool = True,
    equilibrium_energy_bound: float = 4.0,
    conductance_gate: Optional[Tensor] = None,
) -> Tuple[Tensor, Optional[Tensor], Tensor, Optional[Tensor]]:
    _require_finite("reversible_markov_exchange.state", state)
    _require_finite("reversible_markov_exchange.equilibrium_logits", equilibrium_logits)
    _require_finite("reversible_markov_exchange.conductance_logits", conductance_logits)
    _require_finite("reversible_markov_exchange.budget_penalty", budget_penalty)
    if not 0.0 < eta < 1.0:
        raise ValueError("eta must be between zero and one")
    if not equilibrium_energy_bound > 0.0:
        raise ValueError("equilibrium_energy_bound must be positive")

    state32 = simplex_floor(state, epsilon)
    equilibrium32 = equilibrium_logits.float()
    penalty32 = budget_penalty.float()
    if equilibrium32.shape != state32.shape or penalty32.shape != state32.shape:
        raise ValueError("state, equilibrium logits, and budget penalty must match")
    expected_conductance = (state32.shape[0], len(CLASS_PAIRS)) + tuple(state32.shape[-3:])
    if conductance_logits.shape != expected_conductance:
        raise ValueError("conductance_logits must have shape [B,10,D,H,W]")
    if conductance_gate is not None:
        _require_finite("reversible_markov_exchange.conductance_gate", conductance_gate)
        if conductance_gate.shape != expected_conductance:
            raise ValueError("conductance_gate must have shape [B,10,D,H,W]")
        if bool((conductance_gate < 0.0).any()) or bool((conductance_gate > 1.0).any()):
            raise ValueError("conductance_gate must be bounded in [0,1]")

    raw_energy = equilibrium32 - penalty32
    bounded_energy = float(equilibrium_energy_bound) * torch.tanh(
        raw_energy / float(equilibrium_energy_bound)
    )
    log_pi = torch.log_softmax(bounded_energy, dim=1)
    pi_cf = log_pi.exp()
    conductance = F.softplus(conductance_logits.float()).clamp_max(8.0)
    if conductance_gate is not None:
        conductance = conductance * conductance_gate.float()
    left_selector, right_selector = _pair_incidence(state32)
    log_pi_left = torch.einsum("pc,bcdhw->bpdhw", left_selector, log_pi)
    log_pi_right = torch.einsum("pc,bcdhw->bpdhw", right_selector, log_pi)
    half_log_ratio = 0.5 * (log_pi_right - log_pi_left)
    left_to_right = conductance * torch.exp(half_log_ratio)
    right_to_left = conductance * torch.exp(-half_log_ratio)
    outgoing_rate = torch.einsum(
        "pc,bpdhw->bcdhw", left_selector, left_to_right
    ) + torch.einsum("pc,bpdhw->bcdhw", right_selector, right_to_left)
    max_rate = outgoing_rate.max(dim=1, keepdim=True).values
    tau = float(eta) / (max_rate + epsilon)

    state_left = torch.einsum("pc,bcdhw->bpdhw", left_selector, state32)
    state_right = torch.einsum("pc,bcdhw->bpdhw", right_selector, state32)
    pair_net_to_right = tau * (
        state_left * left_to_right - state_right * right_to_left
    )
    signed_incidence = right_selector - left_selector
    delta = torch.einsum(
        "pc,bpdhw->bcdhw", signed_incidence, pair_net_to_right
    )
    next_state = simplex_floor(state32 + delta, epsilon)

    transition = None
    net_exchange = None
    if return_dense_trace:
        spatial_shape = (state32.shape[0],) + tuple(state32.shape[-3:])
        transition = state32.new_zeros(spatial_shape + (5, 5))
        tau_spatial = tau[:, 0]
        for pair_index, (left, right) in enumerate(CLASS_PAIRS):
            transition[..., left, right] = (
                tau_spatial * left_to_right[:, pair_index]
            )
            transition[..., right, left] = (
                tau_spatial * right_to_left[:, pair_index]
            )
        diagonal = (1.0 - tau * outgoing_rate).permute(0, 2, 3, 4, 1)
        diagonal_index = torch.arange(5, device=state32.device)
        transition[..., diagonal_index, diagonal_index] = diagonal
        transition = transition.clamp_min(0.0)
        transition = transition / transition.sum(dim=-1, keepdim=True).clamp_min(epsilon)
        state_last = state32.permute(0, 2, 3, 4, 1)
        directed_flow = state_last.unsqueeze(-1) * transition
        net_exchange = directed_flow - directed_flow.transpose(-1, -2)
    _require_finite("reversible_markov_exchange.output", next_state)
    return next_state, transition, conductance, net_exchange

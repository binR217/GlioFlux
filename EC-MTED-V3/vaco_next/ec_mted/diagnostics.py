"""Mechanistic EC-MTED summaries and privacy-safe diagnostic exports."""

import hashlib
import json
import os
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from .types import ECMTEDOutput, Tensor

INTERPRETATION_WARNING = (
    "These fields describe computational evidence evolution, not biological time, "
    "tumour growth, treatment response, or a causal clinical trajectory."
)


def _transition_masks(before: Tensor, after: Tensor):
    before_class = before.argmax(dim=1)
    after_class = after.argmax(dim=1)
    added = (before_class == 0) & (after_class != 0)
    removed = (before_class != 0) & (after_class == 0)
    reclassified = (before_class != 0) & (after_class != 0) & (before_class != after_class)
    return added, removed, reclassified


def summarize_evolution(output: ECMTEDOutput) -> Dict[str, object]:
    steps = []
    for index, trace in enumerate(output.traces):
        if trace.net_exchange is None:
            raise ValueError("diagnostic output requires return_diagnostics=True")
        added, removed, reclassified = _transition_masks(trace.before, trace.terminal)
        displacement = torch.linalg.vector_norm(trace.velocity.float(), dim=1)
        exchange = trace.net_exchange.float().abs()
        diagonal = torch.eye(5, dtype=torch.bool, device=exchange.device)
        off_diagonal = exchange[..., ~diagonal]
        steps.append(
            {
                "step": index,
                "spatial_shape": tuple(int(value) for value in trace.terminal.shape[-3:]),
                "added_voxels": int(added.sum().detach().cpu()),
                "removed_voxels": int(removed.sum().detach().cpu()),
                "reclassified_voxels": int(reclassified.sum().detach().cpu()),
                "mean_displacement": float(displacement.mean().detach().cpu()),
                "mean_diffusion_entropy": float(
                    (
                        -trace.diffusion_weights.float().clamp_min(1e-8)
                        * trace.diffusion_weights.float().clamp_min(1e-8).log()
                    ).sum(dim=1).mean().detach().cpu()
                ),
                "mean_off_diagonal_exchange": float(off_diagonal.mean().detach().cpu()),
                "mean_budget_penalty": float(trace.budget_penalty.mean().detach().cpu()),
            }
        )
    return {
        "num_states": len(output.states),
        "num_steps": len(output.traces),
        "num_scales": len(output.evidence),
        "steps": steps,
        "interpretation_warning": INTERPRETATION_WARNING,
    }


def _target_size(spatial_shape, dense: bool):
    if dense or max(spatial_shape) <= 32:
        return tuple(int(value) for value in spatial_shape)
    scale = 32.0 / float(max(spatial_shape))
    return tuple(max(1, int(round(value * scale))) for value in spatial_shape)


def _channel_first_numpy(tensor: Tensor, dense: bool) -> np.ndarray:
    value = tensor.detach().float().cpu()
    if value.ndim >= 5:
        value = value[0]
    spatial = value.shape[-3:]
    target = _target_size(spatial, dense)
    leading = value.shape[:-3]
    flat = value.reshape(-1, *spatial).unsqueeze(0)
    if tuple(spatial) != target:
        flat = F.interpolate(flat, size=target, mode="trilinear", align_corners=False)
    return flat[0].reshape(*leading, *target).numpy().astype(np.float32, copy=False)


def _matrix_field_numpy(tensor: Tensor, dense: bool) -> np.ndarray:
    value = tensor.detach().float().cpu()[0]
    spatial = value.shape[:3]
    matrix_shape = value.shape[3:]
    channel_first = value.permute(3, 4, 0, 1, 2).reshape(-1, *spatial).unsqueeze(0)
    target = _target_size(spatial, dense)
    if tuple(spatial) != target:
        channel_first = F.interpolate(
            channel_first, size=target, mode="trilinear", align_corners=False
        )
    restored = channel_first[0].reshape(*matrix_shape, *target).permute(2, 3, 4, 0, 1)
    return restored.numpy().astype(np.float32, copy=False)


def _binary_numpy(tensor: Tensor, dense: bool) -> np.ndarray:
    value = tensor.detach().float().cpu()[0].unsqueeze(0).unsqueeze(0)
    target = _target_size(value.shape[-3:], dense)
    if tuple(value.shape[-3:]) != target:
        value = F.interpolate(value, size=target, mode="nearest")
    return value[0, 0].numpy().astype(np.uint8, copy=False)


def export_case_diagnostics(
    output: ECMTEDOutput,
    case_id: str,
    destination: Path,
    affine: np.ndarray,
    save_dense_fields: bool = False,
) -> Path:
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    case_hash = hashlib.sha256(str(case_id).encode("utf-8")).hexdigest()[:16]
    output_path = destination / ("ec_mted_diagnostics_" + case_hash + ".npz")
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    arrays = {
        "affine": np.asarray(affine, dtype=np.float64),
    }
    for index, state in enumerate(output.states):
        arrays["state_{0}".format(index)] = _channel_first_numpy(
            state, save_dense_fields
        )
    for index, evidence in enumerate(output.evidence):
        arrays["scale_{0}_modality_evidence".format(index)] = _channel_first_numpy(
            evidence.modality_logits, save_dense_fields
        )
        arrays["scale_{0}_reliability".format(index)] = _channel_first_numpy(
            evidence.reliability, save_dense_fields
        )
        arrays["scale_{0}_fused_evidence".format(index)] = _channel_first_numpy(
            evidence.fused_logits, save_dense_fields
        )
        for hierarchy_name, hierarchy_logits in evidence.hierarchy_logits.items():
            arrays[
                "scale_{0}_hierarchy_{1}".format(index, hierarchy_name)
            ] = _channel_first_numpy(hierarchy_logits[:, None], save_dense_fields)
        arrays["scale_{0}_rare_presence_logits".format(index)] = (
            evidence.rare_presence_logits.detach().float().cpu().numpy()
        )
        arrays["scale_{0}_rare_fraction".format(index)] = (
            evidence.rare_fraction.detach().float().cpu().numpy()
        )
    for index, trace in enumerate(output.traces):
        if trace.transition is None or trace.net_exchange is None:
            raise ValueError("diagnostic export requires return_diagnostics=True")
        prefix = "step_{0}_".format(index)
        arrays[prefix + "velocity"] = _channel_first_numpy(
            trace.velocity, save_dense_fields
        )
        arrays[prefix + "diffusion_weights"] = _channel_first_numpy(
            trace.diffusion_weights, save_dense_fields
        )
        arrays[prefix + "conductance"] = _channel_first_numpy(
            trace.conductance, save_dense_fields
        )
        arrays[prefix + "budget_penalty"] = _channel_first_numpy(
            trace.budget_penalty, save_dense_fields
        )
        arrays[prefix + "transition"] = _matrix_field_numpy(
            trace.transition, save_dense_fields
        )
        arrays[prefix + "net_exchange"] = _matrix_field_numpy(
            trace.net_exchange, save_dense_fields
        )
        added, removed, reclassified = _transition_masks(trace.before, trace.terminal)
        arrays[prefix + "added"] = _binary_numpy(added, save_dense_fields)
        arrays[prefix + "removed"] = _binary_numpy(removed, save_dense_fields)
        arrays[prefix + "reclassified"] = _binary_numpy(
            reclassified, save_dense_fields
        )
    metadata = summarize_evolution(output)
    metadata.update(
        {
            "schema_version": 1,
            "case_hash": case_hash,
            "dense_fields": bool(save_dense_fields),
        }
    )
    arrays["metadata"] = np.asarray(json.dumps(metadata, sort_keys=True))
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(output_path))
    finally:
        if temporary.exists():
            temporary.unlink()
    return output_path

"""Single short engineering gate run before EC-MTED full training."""

import json
import os
import statistics
import time
from pathlib import Path
from typing import Dict, Mapping, Tuple

import numpy as np
import torch
from vaco_next.modern_baseline.transforms import BaselineAugmenter

from .config import ECMTEDConfig
from .data import build_training_loader
from .losses import ECMTEDLoss, compute_class_weights
from .model import ECMTED
from .operators import reversible_markov_exchange, simplex_floor
from .trainer import (
    DEFAULT_SEED,
    build_optimizer,
    build_protocol_metadata,
    configure_training_runtime,
    load_training_checkpoint,
    save_training_checkpoint,
    seed_everything,
    train_step,
)


def engineering_gate_decision(metrics: Mapping[str, object]) -> Tuple[bool, Tuple[str, ...]]:
    reasons = []
    for name in (
        "simplex_ok",
        "forward_simplex_ok",
        "detailed_balance_ok",
        "finite_gradients",
        "mechanism_gradients_active",
        "all_updates_finite",
        "all_stages_active",
        "restart_exact",
    ):
        if not bool(metrics.get(name, False)):
            reasons.append(name)
    parameters = int(metrics.get("parameters", 0))
    if not 8_000_000 <= parameters <= 15_000_000:
        reasons.append("parameters")
    if float(metrics.get("peak_allocated_mib", float("inf"))) > 22.0 * 1024.0:
        reasons.append("peak_allocated_mib")
    if float(metrics.get("median_step_seconds", float("inf"))) > ECMTEDConfig().training.max_update_seconds:
        reasons.append("median_step_seconds")
    return not reasons, tuple(reasons)


def _mathematical_checks() -> Tuple[bool, bool]:
    torch.manual_seed(101)
    equilibrium_bound = ECMTEDConfig().evolution.equilibrium_energy_bound
    state = simplex_floor(torch.rand(1, 5, 2, 2, 2), 1e-6)
    simplex_ok = bool(
        torch.isfinite(state).all()
        and torch.allclose(state.sum(dim=1), torch.ones_like(state[:, 0]), atol=2e-6)
    )
    equilibrium = torch.randn_like(state)
    next_state, transition, _conductance, _net = reversible_markov_exchange(
        state,
        equilibrium,
        torch.randn(1, 10, 2, 2, 2),
        torch.zeros_like(state),
        eta=0.95,
        epsilon=1e-6,
        equilibrium_energy_bound=equilibrium_bound,
    )
    bounded_energy = equilibrium_bound * torch.tanh(
        equilibrium / equilibrium_bound
    )
    pi = torch.softmax(bounded_energy, dim=1).permute(0, 2, 3, 4, 1)
    detailed_balance_ok = bool(
        torch.allclose(
            pi.unsqueeze(-1) * transition,
            pi.unsqueeze(-2) * transition.transpose(-1, -2),
            atol=2e-5,
            rtol=2e-5,
        )
        and torch.isfinite(next_state).all()
    )
    return simplex_ok, detailed_balance_ok


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, indent=2, sort_keys=True, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def run_engineering_gate(
    cache_index: str,
    output_dir: str,
    workers: int = 0,
    warmup_steps: int = 5,
    measure_steps: int = 20,
) -> Dict[str, object]:
    if not torch.cuda.is_available():
        raise RuntimeError("the real-batch EC-MTED engineering gate requires CUDA")
    seed_everything()
    config = ECMTEDConfig()
    configure_training_runtime(config.training)
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    dataset, loader = build_training_loader(
        cache_index,
        config.training.patch_size,
        warmup_steps + measure_steps,
        workers,
    )
    counts = np.sum(
        np.asarray([summary.class_counts for summary in dataset.summaries.values()], dtype=np.int64),
        axis=0,
    )
    class_weights = compute_class_weights(counts.tolist())
    device = torch.device("cuda")
    model = ECMTED(config).to(device)
    if config.training.channels_last_3d:
        model = model.to(memory_format=torch.channels_last_3d)
    criterion = ECMTEDLoss(class_weights.to(device), config.loss)
    optimizer = build_optimizer(model, config.training)
    scaler = torch.cuda.amp.GradScaler(
        enabled=True,
        init_scale=config.training.initial_amp_scale,
        growth_interval=config.training.amp_growth_interval,
    )
    augmenter = BaselineAugmenter(config.augmentation)
    metadata = build_protocol_metadata(
        Path(cache_index).resolve(),
        dataset,
        config,
        class_weights,
        runtime_schedule={
            "mode": "engineering_gate",
            "warmup_steps": int(warmup_steps),
            "measure_steps": int(measure_steps),
            "workers": int(workers),
        },
    )
    simplex_ok, detailed_balance_ok = _mathematical_checks()
    torch.cuda.reset_peak_memory_stats(device)
    measured = []
    step_results = []
    last_batch = None
    last_result = None
    model.train()
    for index, batch in enumerate(loader):
        last_batch = batch
        torch.cuda.synchronize(device)
        step_started = time.perf_counter()
        result = train_step(
            model,
            criterion,
            batch,
            optimizer,
            scaler,
            epoch=1,
            config=config,
            augmenter=augmenter,
            augmentation_seed=DEFAULT_SEED + index,
        )
        torch.cuda.synchronize(device)
        measured_seconds = time.perf_counter() - step_started
        result = dict(result)
        result["step_seconds"] = measured_seconds
        last_result = result
        step_results.append(result)
        if index >= warmup_steps:
            measured.append(measured_seconds)
        if len(measured) >= measure_steps:
            break
    if last_batch is None or last_result is None:
        raise RuntimeError("engineering gate did not receive a cached training batch")
    finite_gradients = bool(last_result["finite"]) and all(
        cell.conductance_head.weight.grad is not None
        and bool(torch.isfinite(cell.conductance_head.weight.grad).all())
        for cell in model.evolution_cells
    )
    required_parameters = [
        ("encoder_stem", model.encoder.modality_stems[0].layers[0].weight),
        ("evidence_head", model.evidence_heads[0].modality_heads[0][-1].weight),
    ]
    family_parameters = {"assimilation": [], "velocity": [], "diffusion": []}
    for index, cell in enumerate(model.evolution_cells):
        required_parameters.append(
            ("cell_{0}_conductance".format(index), cell.conductance_head.weight)
        )
        family_parameters["assimilation"].append(cell.assimilation_log_strength)
        family_parameters["velocity"].append(cell.velocity_head.weight)
        family_parameters["diffusion"].append(cell.diffusion_head.weight)

    def active_gradient(parameter):
        return (
            parameter.grad is not None
            and bool(torch.isfinite(parameter.grad).all())
            and float(parameter.grad.abs().sum().detach().cpu()) > 0.0
        )

    inactive_mechanism_gradients = tuple(
        name
        for name, parameter in required_parameters
        if not active_gradient(parameter)
    ) + tuple(
        "family_{0}".format(name)
        for name, parameters in family_parameters.items()
        if not any(active_gradient(parameter) for parameter in parameters)
    )
    mechanism_gradients_active = not inactive_mechanism_gradients
    all_updates_finite = len(step_results) == warmup_steps + measure_steps and all(
        bool(result.get("finite")) and bool(result.get("update_succeeded"))
        for result in step_results
    )
    model.eval()
    with torch.no_grad():
        sample_images = last_batch["images"].to(device)
        if config.training.channels_last_3d:
            sample_images = sample_images.contiguous(
                memory_format=torch.channels_last_3d
            )
        before_reload = model(sample_images, epoch=1)
    all_stages_active = all(
        float((trace.terminal - trace.before).abs().sum().detach().cpu()) > 0.0
        for trace in before_reload.traces
    )
    forward_simplex_ok = all(
        float(trace.simplex_max_error.detach().cpu()) <= 3e-5
        and bool(torch.isfinite(trace.terminal).all())
        for trace in before_reload.traces
    )
    checkpoint_path = destination / "checkpoint_engineering_gate.pt"
    save_training_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        scaler,
        state={"epoch": 0, "global_update": warmup_steps + measure_steps, "best_score": None},
        protocol_metadata=metadata,
    )
    restored_model = ECMTED(config).to(device)
    if config.training.channels_last_3d:
        restored_model = restored_model.to(memory_format=torch.channels_last_3d)
    restored_optimizer = build_optimizer(restored_model, config.training)
    restored_scaler = torch.cuda.amp.GradScaler(
        enabled=True,
        init_scale=config.training.initial_amp_scale,
        growth_interval=config.training.amp_growth_interval,
    )
    load_training_checkpoint(
        checkpoint_path,
        restored_model,
        restored_optimizer,
        restored_scaler,
        metadata,
    )
    restored_model.eval()
    with torch.no_grad():
        after_reload = restored_model(sample_images, epoch=1)
    restart_exact = bool(
        torch.equal(before_reload.probabilities, after_reload.probabilities)
    )
    metrics: Dict[str, object] = {
        "simplex_ok": simplex_ok,
        "forward_simplex_ok": forward_simplex_ok,
        "detailed_balance_ok": detailed_balance_ok,
        "finite_gradients": finite_gradients,
        "mechanism_gradients_active": mechanism_gradients_active,
        "inactive_mechanism_gradients": inactive_mechanism_gradients,
        "all_updates_finite": all_updates_finite,
        "all_stages_active": all_stages_active,
        "restart_exact": restart_exact,
        "parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "peak_allocated_mib": float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)),
        "median_step_seconds": float(statistics.median(measured)),
        "warmup_steps": int(warmup_steps),
        "measure_steps": int(measure_steps),
        "protocol_metadata": metadata,
    }
    passed, reasons = engineering_gate_decision(metrics)
    metrics["passed"] = passed
    metrics["failure_reasons"] = reasons
    _write_json_atomic(destination / "engineering_gate.json", metrics)
    if not passed:
        raise RuntimeError(
            "EC-MTED engineering gate failed: {0}".format(", ".join(reasons))
        )
    return metrics

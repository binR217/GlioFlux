"""Stable EC-MTED optimization, protocol selection, and strict restart handling."""

import hashlib
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import nn

from vaco_next.modern_baseline.checkpoint import save_checkpoint_atomic
from vaco_next.modern_baseline.config import TrainConfig as BaselineTrainConfig
from vaco_next.modern_baseline.engine import configure_backend
from vaco_next.modern_baseline.transforms import BaselineAugmenter

from .config import ECMTEDConfig, TrainingConfig, autocast_dtype
from .data import build_training_loader
from .losses import ECMTEDLoss, compute_class_weights
from .model import ECMTED
from .regions import CLASS_NAMES

PRIMARY_TERMS = (
    "pdgm/NETC",
    "pdgm/SNFH",
    "pdgm/ET",
    "pdgm/TC",
    "pdgm/WT",
    "alptdg/NETC",
    "alptdg/SNFH",
    "alptdg/ET",
    "alptdg/RC",
    "alptdg/TC",
    "alptdg/WT",
)

DEFAULT_SEED = 20261020
PROTOCOL_CODE_FILES = (
    "config.py",
    "types.py",
    "regions.py",
    "operators.py",
    "encoder.py",
    "evidence.py",
    "evolution.py",
    "model.py",
    "losses.py",
    "data.py",
    "trainer.py",
    "evaluate.py",
    "diagnostics.py",
    "engineering.py",
    "__main__.py",
)
PROTOCOL_DEPENDENCY_FILES = (
    "modern_baseline/model.py",
    "modern_baseline/transforms.py",
    "modern_baseline/checkpoint.py",
    "modern_baseline/engine.py",
    "modern_baseline/evaluate.py",
    "pdgm_alptdg_training/dataset.py",
    "prepost_training/sampler.py",
)


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def build_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        eps=config.adam_epsilon,
    )


def configure_training_runtime(config: TrainingConfig) -> None:
    configure_backend(
        BaselineTrainConfig(
            channels_last_3d=config.channels_last_3d,
            cudnn_benchmark=config.cudnn_benchmark,
            deterministic=False,
            allow_tf32=config.allow_tf32,
        )
    )


def microbatch_ranges(
    batch_size: int,
    micro_batch_size: int,
    accumulation_steps: int,
) -> Tuple[Tuple[int, int], ...]:
    if min(batch_size, micro_batch_size, accumulation_steps) <= 0:
        raise ValueError("batch and micro-batch sizes must be positive")
    if micro_batch_size * accumulation_steps != batch_size:
        raise ValueError(
            "micro-batch size times gradient accumulation steps must equal batch size"
        )
    return tuple(
        (start, start + micro_batch_size)
        for start in range(0, batch_size, micro_batch_size)
    )


def polynomial_lr(global_update: int, config: TrainingConfig) -> float:
    progress = min(max(float(global_update) / float(config.planned_updates), 0.0), 1.0)
    return float(config.learning_rate) * (1.0 - progress) ** float(config.poly_power)


def should_run_full_validation(epoch: int, config: TrainingConfig) -> bool:
    return int(epoch) in config.full_validation_epochs


def validation_primary(metrics: Mapping[str, float]) -> float:
    missing = [name for name in PRIMARY_TERMS if name not in metrics]
    if missing:
        raise KeyError("missing validation terms: {0}".format(", ".join(missing)))
    return float(sum(float(metrics[name]) for name in PRIMARY_TERMS) / len(PRIMARY_TERMS))


def update_best_score(
    current_best: Optional[float],
    candidate: float,
    full_validation: bool,
) -> Tuple[Optional[float], bool]:
    if not full_validation:
        return current_best, False
    if current_best is None or float(candidate) > float(current_best):
        return float(candidate), True
    return current_best, False


def epoch_200_decision(history: Mapping[int, Mapping[str, float]]) -> str:
    if 100 not in history or 200 not in history:
        raise ValueError("epoch-100 and epoch-200 full-validation metrics are required")
    earlier = history[100]
    current = history[200]
    for key in ("primary", "NETC", "ET", "RC"):
        if key not in earlier or key not in current:
            raise KeyError("missing epoch-200 decision term: {0}".format(key))
    score_below_reference = float(current["primary"]) < 0.7973825
    primary_gain = float(current["primary"]) - float(earlier["primary"])
    improved_hard_tissues = sum(
        float(current[name]) > float(earlier[name]) for name in ("NETC", "ET", "RC")
    )
    insufficient_progress = primary_gain < 0.005 or improved_hard_tissues < 2
    return "stop" if score_below_reference and insufficient_progress else "continue"


@dataclass
class NumericalHealthTracker:
    patience: int
    consecutive_failures: int = 0

    def observe(self, finite: bool) -> bool:
        if finite:
            self.consecutive_failures = 0
            return False
        self.consecutive_failures += 1
        return self.consecutive_failures >= int(self.patience)


def speed_event(
    step_seconds: float,
    target_seconds: Optional[float] = None,
) -> Dict[str, object]:
    if target_seconds is None:
        target_seconds = ECMTEDConfig().training.max_update_seconds
    warning = float(step_seconds) > float(target_seconds)
    return {
        "step_seconds": float(step_seconds),
        "target_seconds": float(target_seconds),
        "status": "warning" if warning else "ok",
        "abort": False,
    }


def advance_successful_update(completed: int, result: Mapping[str, object]) -> int:
    return int(completed) + int(bool(result.get("update_succeeded", False)))


def validation_checkpoint_targets(updated: bool) -> Tuple[str, ...]:
    # Best is committed first.  Until latest is committed, its pending-validation
    # marker makes a resumed run safely repeat validation rather than lose a best.
    return (
        ("checkpoint_best.pt", "checkpoint_latest.pt")
        if bool(updated)
        else ("checkpoint_latest.pt",)
    )


def _capture_rng_state() -> Dict[str, object]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: Mapping[str, object]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_training_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: object,
    state: Mapping[str, object],
    protocol_metadata: Mapping[str, object],
) -> None:
    payload = dict(state)
    payload.update(
        {
            "schema_version": 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "rng": _capture_rng_state(),
            "protocol_metadata": dict(protocol_metadata),
        }
    )
    save_checkpoint_atomic(Path(path), payload)
    checkpoint_hash = _file_sha256(Path(path))
    sidecar = Path(str(path) + ".sha256")
    temporary = Path(str(sidecar) + ".tmp")
    try:
        with temporary.open("w", encoding="ascii") as handle:
            handle.write(checkpoint_hash + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(sidecar))
    finally:
        if temporary.exists():
            temporary.unlink()


def _protocol_mismatches(
    stored: Mapping[str, object], expected: Mapping[str, object]
) -> Tuple[str, ...]:
    keys = sorted(set(stored) | set(expected))
    return tuple(key for key in keys if stored.get(key) != expected.get(key))


def load_training_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scaler: Optional[object],
    expected_protocol_metadata: Mapping[str, object],
) -> Dict[str, object]:
    sidecar = Path(str(path) + ".sha256")
    if not sidecar.is_file():
        raise ValueError("checkpoint SHA256 sidecar is missing")
    expected_hash = sidecar.read_text(encoding="ascii").strip()
    actual_hash = _file_sha256(Path(path))
    if len(expected_hash) != 64 or actual_hash != expected_hash:
        raise ValueError("checkpoint SHA256 mismatch")
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(str(path), map_location="cpu")
    if int(payload.get("schema_version", -1)) != 1:
        raise ValueError("unsupported EC-MTED checkpoint schema")
    stored_metadata = payload.get("protocol_metadata", {})
    mismatches = _protocol_mismatches(stored_metadata, expected_protocol_metadata)
    if mismatches:
        raise ValueError("checkpoint protocol mismatch: {0}".format(", ".join(mismatches)))
    model.load_state_dict(payload["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    if "rng" not in payload:
        raise ValueError("checkpoint is missing RNG state")
    _restore_rng_state(payload["rng"])
    excluded = {"model", "optimizer", "scaler", "rng", "protocol_metadata", "schema_version"}
    return {key: value for key, value in payload.items() if key not in excluded}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def protocol_code_hashes() -> Dict[str, str]:
    package_root = Path(__file__).resolve().parent
    vaco_root = package_root.parent
    result = {
        name: _file_sha256(package_root / name) for name in PROTOCOL_CODE_FILES
    }
    result.update(
        {
            name: _file_sha256(vaco_root / name)
            for name in PROTOCOL_DEPENDENCY_FILES
        }
    )
    return result


def build_protocol_metadata(
    cache_index: Path,
    dataset,
    config: ECMTEDConfig,
    class_weights: torch.Tensor,
    runtime_schedule: Mapping[str, object],
) -> Dict[str, object]:
    split_ids = sorted(case.scan_id for case in dataset.cases)
    split_hash = hashlib.sha256("\n".join(split_ids).encode("utf-8")).hexdigest()
    code_hashes = protocol_code_hashes()
    metadata = {
        "cache_hash": _file_sha256(cache_index),
        "split_hash": split_hash,
        "class_order": CLASS_NAMES,
        "region_order": ("AF", "WT", "RC", "TC"),
        "protocol": config.protocol_version,
        "config": asdict(config),
        "class_weights": tuple(float(value) for value in class_weights.cpu()),
        "runtime_schedule": dict(runtime_schedule),
        "code_hashes": code_hashes,
    }
    canonical = json.dumps(metadata, sort_keys=True, separators=(",", ":"), default=str)
    metadata["protocol_fingerprint"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return metadata


def validate_formal_schedule(max_epochs: int, train_steps: int) -> None:
    config = ECMTEDConfig().training
    if int(max_epochs) != config.max_epochs or int(train_steps) != config.steps_per_epoch:
        raise ValueError(
            "formal EC-MTED schedule is fixed at {0} epochs and {1} steps".format(
                config.max_epochs, config.steps_per_epoch
            )
        )


def resume_training_position(state: Mapping[str, object]) -> Tuple[int, Optional[int]]:
    completed_epoch = int(state["epoch"])
    pending = state.get("pending_validation_epoch")
    return completed_epoch + 1, (None if pending is None else int(pending))


def apply_training_augmentation(
    images: torch.Tensor,
    labels: torch.Tensor,
    augmenter: Callable,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if images.ndim != 5 or labels.ndim != 4:
        raise ValueError("augmentation expects images [B,4,D,H,W] and labels [B,D,H,W]")
    augmented_images, augmented_target = augmenter(
        images.float(), labels[:, None].long(), seed=int(seed)
    )
    augmented_labels = augmented_target[:, 0].long()
    if not bool(torch.isfinite(augmented_images).all()):
        raise FloatingPointError("training augmentation produced non-finite MRI values")
    if augmented_labels.numel() and (
        int(augmented_labels.min()) < 0 or int(augmented_labels.max()) > 4
    ):
        raise ValueError("training augmentation produced labels outside [0,4]")
    return augmented_images, augmented_labels


def train_step(
    model: ECMTED,
    criterion: ECMTEDLoss,
    batch: Mapping[str, object],
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    epoch: int,
    config: ECMTEDConfig,
    augmenter: Optional[Callable] = None,
    augmentation_seed: int = 0,
) -> Dict[str, object]:
    device = next(model.parameters()).device
    started = time.perf_counter()
    images = batch["images"].to(device=device, non_blocking=True)
    labels = batch["labels"].to(device=device, non_blocking=True)
    if augmenter is not None:
        images, labels = apply_training_augmentation(
            images, labels, augmenter, augmentation_seed
        )
    ranges = microbatch_ranges(
        int(images.shape[0]),
        config.training.micro_batch_size,
        config.training.gradient_accumulation_steps,
    )
    optimizer.zero_grad(set_to_none=True)
    autocast_enabled = device.type == "cuda"
    component_names = (
        "total",
        "final",
        "hierarchy",
        "evidence",
        "budget",
        "final_ce",
        "final_dice",
    )
    components = {name: 0.0 for name in component_names}
    class_proportions = torch.zeros(len(CLASS_NAMES), dtype=torch.float64)
    final_budget = torch.zeros(3, dtype=torch.float64)
    mechanism_sums = {
        "mean_displacement": 0.0,
        "mean_diffusion_strength": 0.0,
        "mean_exchange": 0.0,
        "mean_conductance": 0.0,
    }
    simplex_max_error = 0.0
    for start, end in ranges:
        weight = float(end - start) / float(images.shape[0])
        micro_images = images[start:end]
        if config.training.channels_last_3d and device.type == "cuda":
            micro_images = micro_images.contiguous(
                memory_format=torch.channels_last_3d
            )
        micro_labels = labels[start:end]
        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype(device.type, config.training.amp_dtype),
            enabled=autocast_enabled,
        ):
            output = model(micro_images, epoch=epoch)
        with torch.autocast(device_type=device.type, enabled=False):
            loss_output = criterion(output, micro_labels)
        micro_components = {
            name: float(getattr(loss_output, name).detach().cpu())
            for name in component_names
        }
        if not np.isfinite(micro_components["total"]):
            optimizer.zero_grad(set_to_none=True)
            return {
                "finite": False,
                "update_succeeded": False,
                "failure_kind": "loss_nonfinite",
                "loss": float("nan"),
                "nonfinite_components": tuple(
                    name for name, value in micro_components.items()
                    if not np.isfinite(value)
                ),
                "loss_components": micro_components,
                "step_seconds": time.perf_counter() - started,
            }
        scaler.scale(loss_output.total * weight).backward()
        for name, value in micro_components.items():
            components[name] += weight * value
        class_proportions += weight * output.probabilities.float().mean(
            dim=(0, 2, 3, 4)
        ).detach().cpu().double()
        final_budget += weight * output.evidence[-1].rare_fraction.float().mean(
            dim=0
        ).detach().cpu().double()
        traces = output.traces
        simplex_max_error = max(
            simplex_max_error,
            max(float(trace.simplex_max_error.cpu()) for trace in traces),
        )
        for name in mechanism_sums:
            value = torch.stack(
                tuple(getattr(trace, name).cpu() for trace in traces)
            ).mean()
            mechanism_sums[name] += weight * float(value)
    scale_before = float(scaler.get_scale())
    scaler.unscale_(optimizer)
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), config.training.gradient_clip_norm
    )
    gradients_finite = bool(torch.isfinite(gradient_norm))
    nonfinite_gradients = ()
    if not gradients_finite:
        nonfinite_gradients = tuple(
            name
            for name, parameter in model.named_parameters()
            if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
        )
    scaler.step(optimizer)
    scaler.update()
    scale_after = float(scaler.get_scale())
    update_succeeded = gradients_finite and scale_after >= scale_before
    mechanism = {
        "simplex_max_error": simplex_max_error,
        **mechanism_sums,
    }
    return {
        "finite": gradients_finite,
        "update_succeeded": update_succeeded,
        "loss": components["total"],
        "final": components["final"],
        "hierarchy": components["hierarchy"],
        "evidence": components["evidence"],
        "budget": components["budget"],
        "gradient_norm": float(gradient_norm.detach().cpu()),
        "amp_scale": scale_after,
        "amp_overflow": bool(scale_after < scale_before),
        "failure_kind": (
            "amp_overflow"
            if scale_after < scale_before
            else ("gradient_nonfinite" if not gradients_finite else None)
        ),
        "nonfinite_gradients": nonfinite_gradients,
        "class_proportions": {
            name: float(class_proportions[index]) for index, name in enumerate(CLASS_NAMES)
        },
        "rare_budget": {
            name: float(final_budget[index]) for index, name in enumerate(("NETC", "ET", "RC"))
        },
        "mechanism": mechanism,
        "peak_allocated_mib": (
            float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
            if device.type == "cuda"
            else 0.0
        ),
        "step_seconds": time.perf_counter() - started,
    }


def _json_event(payload: Mapping[str, object]) -> None:
    print(json.dumps(dict(payload), sort_keys=True, default=str), flush=True)


def run_training(
    cache_index: str,
    output_dir: str,
    workers: int,
    resume: Optional[str] = None,
    confirm_full_training: bool = False,
    max_epochs: Optional[int] = None,
    train_steps: Optional[int] = None,
) -> Dict[str, object]:
    if not confirm_full_training:
        raise ValueError("full training requires --confirm-full-training")
    if not torch.cuda.is_available():
        raise RuntimeError("EC-MTED full training requires CUDA")
    seed_everything()
    config = ECMTEDConfig()
    if config.training.amp_dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("EC-MTED bfloat16 AMP requires native CUDA BF16 support")
    configure_training_runtime(config.training)
    epochs = int(max_epochs or config.training.max_epochs)
    steps = int(train_steps or config.training.steps_per_epoch)
    validate_formal_schedule(epochs, steps)
    cache_path = Path(cache_index).resolve()
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    dataset, loader = build_training_loader(
        str(cache_path), config.training.patch_size, steps, workers
    )
    total_counts = np.sum(
        np.asarray([summary.class_counts for summary in dataset.summaries.values()], dtype=np.int64),
        axis=0,
    )
    class_weights = compute_class_weights(total_counts.tolist())
    device = torch.device("cuda")
    model = ECMTED(config).to(device)
    if config.training.channels_last_3d:
        model = model.to(memory_format=torch.channels_last_3d)
    criterion = ECMTEDLoss(class_weights.to(device), config.loss)
    augmenter = BaselineAugmenter(config.augmentation)
    optimizer = build_optimizer(model, config.training)
    scaler = torch.cuda.amp.GradScaler(
        enabled=True,
        init_scale=config.training.initial_amp_scale,
        growth_interval=config.training.amp_growth_interval,
    )
    metadata = build_protocol_metadata(
        cache_path,
        dataset,
        config,
        class_weights,
        runtime_schedule={"max_epochs": epochs, "train_steps": steps, "workers": int(workers)},
    )
    epoch_start = 1
    global_update = 0
    best_score: Optional[float] = None
    validation_history: Dict[int, Dict[str, float]] = {}
    pending_validation_epoch: Optional[int] = None
    if resume is not None:
        state = load_training_checkpoint(
            Path(resume), model, optimizer, scaler, metadata
        )
        epoch_start, pending_validation_epoch = resume_training_position(state)
        global_update = int(state["global_update"])
        best_score = state.get("best_score")
        validation_history = dict(state.get("validation_history", {}))

    health = NumericalHealthTracker(config.training.nonfinite_patience)
    overflow_health = NumericalHealthTracker(config.training.amp_overflow_patience)
    stop_reason = "max_epochs"
    last_epoch = epoch_start - 1

    def complete_scheduled_validation(
        validation_epoch: int,
        checkpoint_state: Dict[str, object],
    ) -> bool:
        nonlocal best_score, validation_history
        from .evaluate import evaluate_validation_checkpoint

        _json_event(
            {"event": "full_validation_start", "epoch": int(validation_epoch), "tta": "none"}
        )
        report = evaluate_validation_checkpoint(
            model=model,
            cache_index=str(cache_path),
            config=config,
            workers=workers,
            tta=False,
        )
        metrics = report["selection_metrics"]
        primary = validation_primary(metrics)
        hard = {
            name: float(report["combined_present_dice"][name])
            for name in ("NETC", "ET", "RC")
        }
        validation_history[int(validation_epoch)] = {"primary": primary, **hard}
        best_score, updated = update_best_score(best_score, primary, True)
        checkpoint_state.update(
            {
                "epoch": int(validation_epoch),
                "best_score": best_score,
                "validation_history": validation_history,
                "validation_report": report,
                "pending_validation_epoch": None,
            }
        )
        for checkpoint_name in validation_checkpoint_targets(updated):
            save_training_checkpoint(
                destination / checkpoint_name,
                model,
                optimizer,
                scaler,
                checkpoint_state,
                metadata,
            )
        decision = "continue"
        if int(validation_epoch) == 200:
            decision = epoch_200_decision(validation_history)
            _json_event(
                {
                    "event": "epoch_200_decision",
                    "epoch_100": validation_history[100],
                    "epoch_200": validation_history[200],
                    "decision": decision,
                }
            )
        _json_event(
            {
                "event": "full_validation_end",
                "epoch": int(validation_epoch),
                "primary": primary,
                "best_updated": updated,
                "best_score": best_score,
            }
        )
        return decision == "stop"

    if pending_validation_epoch is not None:
        resumed_state = dict(state)
        if complete_scheduled_validation(pending_validation_epoch, resumed_state):
            return {
                "output_dir": str(destination),
                "last_epoch": int(pending_validation_epoch),
                "global_update": global_update,
                "best_score": best_score,
                "stop_reason": "epoch_200_rule",
                "protocol_metadata": metadata,
            }

    for epoch in range(epoch_start, epochs + 1):
        last_epoch = epoch
        model.train()
        dataset.set_epoch(epoch)
        if hasattr(loader.batch_sampler, "set_epoch"):
            loader.batch_sampler.set_epoch(epoch)
        epoch_losses = []
        completed_steps = 0
        batch_iterator = iter(loader)
        batch = None
        while completed_steps < steps:
            if batch is None:
                batch = next(batch_iterator)
            planned_step = completed_steps + 1
            lr = polynomial_lr(global_update, config.training)
            for group in optimizer.param_groups:
                group["lr"] = lr
            result = train_step(
                model,
                criterion,
                batch,
                optimizer,
                scaler,
                epoch,
                config,
                augmenter=augmenter,
                augmentation_seed=DEFAULT_SEED + global_update,
            )
            pure_overflow = result.get("failure_kind") == "amp_overflow"
            abort = (
                overflow_health.observe(not pure_overflow)
                or health.observe(bool(result["finite"]) or pure_overflow)
            )
            if abort:
                diagnostic = destination / "diagnostic_nonfinite.pt"
                save_training_checkpoint(
                    diagnostic,
                    model,
                    optimizer,
                    scaler,
                    {
                        "epoch": epoch,
                        "global_update": global_update,
                        "best_score": best_score,
                        "case_ids": tuple(batch["case_id"]),
                        "last_result": result,
                    },
                    metadata,
                )
                raise FloatingPointError(
                    "persistent {0} EC-MTED update; diagnostic saved to {1}".format(
                        result.get("failure_kind", "non-finite"),
                        diagnostic
                    )
                )
            previous_steps = completed_steps
            completed_steps = advance_successful_update(completed_steps, result)
            if completed_steps == previous_steps:
                _json_event(
                    {
                        "event": "train_retry",
                        "epoch": epoch,
                        "planned_train_step": planned_step,
                        **result,
                    }
                )
                continue
            global_update += 1
            epoch_losses.append(float(result["loss"]))
            batch = None
            if completed_steps % 25 == 0:
                _json_event(
                    {
                        "event": "train_progress",
                        "epoch": epoch,
                        "train_step": completed_steps,
                        "train_steps": steps,
                        **result,
                        "speed": speed_event(float(result["step_seconds"])),
                    }
                )

        checkpoint_state = {
            "epoch": epoch,
            "global_update": global_update,
            "best_score": best_score,
            "validation_history": validation_history,
            "pending_validation_epoch": (
                epoch if should_run_full_validation(epoch, config.training) else None
            ),
        }
        save_training_checkpoint(
            destination / "checkpoint_latest.pt",
            model,
            optimizer,
            scaler,
            checkpoint_state,
            metadata,
        )
        _json_event(
            {
                "event": "epoch_end",
                "epoch": epoch,
                "mean_loss": float(np.mean(epoch_losses)),
                "full_validation_scheduled": should_run_full_validation(epoch, config.training),
            }
        )
        if should_run_full_validation(epoch, config.training):
            if complete_scheduled_validation(epoch, checkpoint_state):
                stop_reason = "epoch_200_rule"
                break
    return {
        "output_dir": str(destination),
        "last_epoch": last_epoch,
        "global_update": global_update,
        "best_score": best_score,
        "stop_reason": stop_reason,
        "protocol_metadata": metadata,
    }

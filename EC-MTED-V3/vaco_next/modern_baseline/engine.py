"""Small modern AMP training engine with synchronized phase timings."""

import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .config import TrainConfig
from .losses import deep_supervision_loss


@dataclass(frozen=True)
class StepMetrics:
    data_wait_seconds: float
    h2d_seconds: float
    forward_seconds: float
    loss_seconds: float
    backward_seconds: float
    optimizer_seconds: float
    total_seconds: float
    loss: float
    loss_finite: bool
    gradients_finite: bool
    allocated_mib: float
    reserved_mib: float


def configure_backend(config: TrainConfig) -> None:
    torch.backends.cudnn.benchmark = config.cudnn_benchmark
    torch.backends.cudnn.deterministic = config.deterministic
    torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
    torch.backends.cudnn.allow_tf32 = config.allow_tf32
    torch.use_deterministic_algorithms(config.deterministic)


def build_optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        eps=config.adam_epsilon,
    )


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _elapsed(device: torch.device, started: float) -> float:
    _sync(device)
    return time.perf_counter() - started


def _gradients_finite(model: nn.Module) -> bool:
    return all(
        parameter.grad is None or bool(torch.isfinite(parameter.grad).all().item())
        for parameter in model.parameters()
    )


def train_step(
    model: nn.Module,
    batch: Dict[str, object],
    optimizer: torch.optim.Optimizer,
    scaler: Optional[object],
    config: TrainConfig,
    augmenter: Optional[Callable[[torch.Tensor, torch.Tensor, int], Tuple[torch.Tensor, torch.Tensor]]] = None,
    augmentation_seed: int = 0,
) -> StepMetrics:
    device = torch.device(config.device)
    total_started = time.perf_counter()
    data_wait = float(batch.get("_data_wait_seconds", 0.0))

    phase = time.perf_counter()
    image = batch["image"].to(device=device, dtype=torch.float32, non_blocking=True)
    target_full = None
    targets = None
    if "target" in batch:
        target_full = batch["target"].to(device=device, non_blocking=True)
    else:
        targets = tuple(target.to(device=device, non_blocking=True) for target in batch["targets"])
    if config.channels_last_3d:
        image = image.contiguous(memory_format=torch.channels_last_3d)
    if augmenter is not None:
        if target_full is None:
            raise ValueError("augmentation requires a full-resolution target")
        image, target_full = augmenter(image, target_full, seed=augmentation_seed)
    h2d = _elapsed(device, phase)

    optimizer.zero_grad(set_to_none=True)
    phase = time.perf_counter()
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=config.amp):
        outputs = model(image)
    forward = _elapsed(device, phase)

    phase = time.perf_counter()
    if target_full is not None:
        targets = tuple(
            target_full
            if tuple(target_full.shape[2:]) == tuple(output.shape[2:])
            else F.interpolate(target_full.float(), size=output.shape[2:], mode="nearest").long()
            for output in outputs
        )
    loss = deep_supervision_loss(outputs, targets)
    loss_seconds = _elapsed(device, phase)
    loss_finite = bool(torch.isfinite(loss).item())
    if not loss_finite:
        raise FloatingPointError("non-finite training loss")

    phase = time.perf_counter()
    if scaler is not None and config.amp:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    else:
        loss.backward()
    backward = _elapsed(device, phase)
    gradients_finite = _gradients_finite(model)
    if gradients_finite:
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
        if scaler is not None and config.amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
    elif scaler is not None and config.amp:
        # AMP FP16 梯度偶发溢出：跳过本次权重更新并 halve scale 因子，权重保持
        # 上一次更新后的状态。连续跳过计数由训练循环负责，达到阈值才中止。
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    else:
        # 非 AMP（纯 FP32）下非有限梯度意味着真实发散，保持 fail-fast。
        raise FloatingPointError("non-finite gradients")
    optimizer_seconds = _elapsed(device, phase)

    if device.type == "cuda":
        allocated = torch.cuda.max_memory_allocated(device) / (1024**2)
        reserved = torch.cuda.max_memory_reserved(device) / (1024**2)
    else:
        allocated = reserved = 0.0
    total = time.perf_counter() - total_started + data_wait
    return StepMetrics(
        data_wait_seconds=data_wait,
        h2d_seconds=h2d,
        forward_seconds=forward,
        loss_seconds=loss_seconds,
        backward_seconds=backward,
        optimizer_seconds=optimizer_seconds,
        total_seconds=total,
        loss=float(loss.detach().cpu()),
        loss_finite=loss_finite and math.isfinite(float(loss.detach().cpu())),
        gradients_finite=gradients_finite,
        allocated_mib=allocated,
        reserved_mib=reserved,
    )

"""Atomic checkpoints with protocol validation and complete RNG restoration."""

import hashlib
import json
import os
import random
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch import nn


def protocol_fingerprint(config: object) -> str:
    payload = asdict(config) if is_dataclass(config) else config
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def capture_rng_state() -> Dict[str, object]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: Dict[str, object]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint_atomic(path: Path, state: Dict[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scaler: Optional[object],
    expected_fingerprint: str,
    weights_only: bool = False,
) -> Dict[str, Any]:
    state = torch.load(str(path), map_location="cpu", weights_only=False)
    actual_fingerprint = state.get("protocol_fingerprint")
    if not weights_only and actual_fingerprint != expected_fingerprint:
        raise ValueError(
            "checkpoint protocol fingerprint mismatch: expected %s, got %s"
            % (expected_fingerprint, actual_fingerprint)
        )
    model.load_state_dict(state["model"], strict=True)
    if weights_only:
        return state
    if optimizer is not None:
        if "optimizer" not in state:
            raise ValueError("checkpoint is missing optimizer state")
        optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    if "rng" not in state:
        raise ValueError("checkpoint is missing RNG state")
    _restore_rng_state(state["rng"])
    return state

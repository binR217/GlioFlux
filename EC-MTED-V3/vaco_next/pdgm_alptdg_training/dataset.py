"""Index-backed Dataset for the PDGM–ALPTDG baseline."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from vaco_next.modern_baseline.dataset import sample_patch


@dataclass(frozen=True)
class IndexedCase:
    scan_id: str
    patient_id: str
    patient_group_id: str
    source: str
    treatment_state: str
    timepoint: str
    split: str
    cache_path: Path


def load_index_cases(index_path: Path, split: Optional[str] = None) -> Tuple[IndexedCase, ...]:
    index_path = Path(index_path).resolve()
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    if int(payload.get("schema_version", -1)) != 2:
        raise ValueError("cache index schema_version must be 2")
    cases = []
    for scan_id, entry in payload.get("cases", {}).items():
        if split is not None and entry.get("split") != split:
            continue
        source = entry.get("source")
        if source not in ("pdgm", "alptdg"):
            raise ValueError("unsupported source in cache index: %s" % source)
        cache_path = Path(entry.get("cache_path", "")).resolve()
        if not cache_path.is_file():
            raise FileNotFoundError(str(cache_path))
        cases.append(
            IndexedCase(
                scan_id=scan_id,
                patient_id=entry["patient_id"],
                patient_group_id=entry["patient_group_id"],
                source=source,
                treatment_state=entry["treatment_state"],
                timepoint=entry["timepoint"],
                split=entry["split"],
                cache_path=cache_path,
            )
        )
    scan_ids = [case.scan_id for case in cases]
    if len(scan_ids) != len(set(scan_ids)):
        raise ValueError("duplicate scan IDs in cache index")
    return tuple(sorted(cases, key=lambda case: case.scan_id))


def _center_patch(array: np.ndarray, patch_size: Sequence[int]) -> np.ndarray:
    starts = tuple(
        max(0, (int(size) - int(patch)) // 2)
        for size, patch in zip(array.shape[1:], patch_size)
    )
    slices = tuple(
        slice(start, min(start + int(patch), int(size)))
        for start, patch, size in zip(starts, patch_size, array.shape[1:])
    )
    cropped = np.asarray(array[(slice(None),) + slices])
    padding = [(0, 0)] + [
        (0, int(patch) - int(current))
        for current, patch in zip(cropped.shape[1:], patch_size)
    ]
    if any(after for _, after in padding):
        cropped = np.pad(cropped, padding, mode="constant", constant_values=0)
    return np.array(cropped, copy=True)


class UnifiedCacheDataset(Dataset):
    def __init__(
        self,
        cases: Sequence[IndexedCase],
        patch_size: Sequence[int] = (128, 128, 128),
        training: bool = True,
        oversample_probability: float = 0.33,
        seed: int = 20260910,
    ) -> None:
        self.cases = tuple(cases)
        self.patch_size = tuple(int(value) for value in patch_size)
        if len(self.patch_size) != 3 or any(value <= 0 for value in self.patch_size):
            raise ValueError("patch_size must contain three positive values")
        self.training = bool(training)
        self.oversample_probability = float(oversample_probability)
        if not 0.0 <= self.oversample_probability <= 1.0:
            raise ValueError("oversample_probability must be in 0..1")
        self.seed = int(seed)
        self.epoch = 0
        missing = [case.scan_id for case in self.cases if not case.cache_path.is_file()]
        if missing:
            raise FileNotFoundError("missing cached arrays: %s" % ", ".join(missing))

    @property
    def balance_sources(self) -> Tuple[str, ...]:
        return tuple("pre" if case.source == "pdgm" else "ucsf" for case in self.cases)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int):
        case = self.cases[index]
        with np.load(str(case.cache_path)) as archive:
            if "data" not in archive:
                raise ValueError("cached archive is missing data key: %s" % case.cache_path)
            source = archive["data"]
        if source.dtype != np.float32 or source.ndim != 4 or source.shape[0] != 5:
            raise ValueError("cached array must be five-channel float32: %s" % case.cache_path)
        rng = np.random.RandomState(self.seed + self.epoch * max(1, len(self)) + index)
        if self.training:
            oversample = rng.random_sample() < self.oversample_probability
            patch = sample_patch(source, self.patch_size, oversample, rng)
        else:
            patch = _center_patch(source, self.patch_size)
        if not np.isfinite(patch[:4]).all():
            raise ValueError("non-finite image values: %s" % case.scan_id)
        labels = patch[4]
        if not np.array_equal(labels, np.rint(labels)):
            raise ValueError("non-integer target: %s" % case.scan_id)
        target = np.asarray(labels, dtype=np.int64)
        allowed = {0, 1, 2, 3} if case.source == "pdgm" else {0, 1, 2, 3, 4}
        illegal = sorted(set(np.unique(target).tolist()) - allowed)
        if illegal:
            raise ValueError("illegal target labels for %s: %s" % (case.scan_id, illegal))
        return {
            "image": torch.from_numpy(np.asarray(patch[:4], dtype=np.float32)),
            "target": torch.from_numpy(np.array(target[None], copy=True)),
            "scan_id": case.scan_id,
            "source": case.source,
        }

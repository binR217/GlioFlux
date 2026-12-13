"""Source-balanced, tissue-aware patch sampling for EC-MTED."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from vaco_next.pdgm_alptdg_training.dataset import IndexedCase, load_index_cases
from vaco_next.prepost_training.sampler import BalancedSourceBatchSampler

APPROVED_SPLIT_SOURCE_COUNTS = {
    "train": {"pdgm": 375, "alptdg": 404},
    "val": {"pdgm": 65, "alptdg": 72},
    "paired_test": {"pdgm": 60, "alptdg": 120},
}


@dataclass(frozen=True)
class CaseLabelSummary:
    case_id: str
    source: str
    present_classes: Tuple[int, ...]
    class_counts: Tuple[int, int, int, int, int]


def _load_cached_array(case: IndexedCase) -> np.ndarray:
    with np.load(str(case.cache_path)) as archive:
        if "data" not in archive:
            raise ValueError("cached archive is missing data: {0}".format(case.cache_path))
        array = np.asarray(archive["data"])
    if array.dtype != np.float32 or array.ndim != 4 or array.shape[0] != 5:
        raise ValueError("cached array must have shape [5,D,H,W] and dtype float32")
    if not np.isfinite(array[:4]).all():
        raise ValueError("cached MRI contains non-finite values: {0}".format(case.scan_id))
    return array


def validate_approved_cache_index(cache_index: Path) -> Dict[str, object]:
    split_cases = {
        split: load_index_cases(Path(cache_index), split=split)
        for split in APPROVED_SPLIT_SOURCE_COUNTS
    }
    observed = {}
    group_sets = {}
    for split, expected_sources in APPROVED_SPLIT_SOURCE_COUNTS.items():
        cases = split_cases[split]
        counts = {
            source: sum(case.source == source for case in cases)
            for source in ("pdgm", "alptdg")
        }
        if counts != expected_sources:
            raise ValueError(
                "approved {0} source counts are {1}, got {2}".format(
                    split, expected_sources, counts
                )
            )
        observed[split] = counts
        group_sets[split] = {case.patient_group_id for case in cases}
    for left, right in (("train", "val"), ("train", "paired_test"), ("val", "paired_test")):
        overlap = group_sets[left] & group_sets[right]
        if overlap:
            raise ValueError(
                "patient-group leakage between {0} and {1}: {2}".format(
                    left, right, len(overlap)
                )
            )
    if len(group_sets["paired_test"]) != 59:
        raise ValueError("paired_test must contain exactly 59 patient groups")
    return {
        "counts": observed,
        "patient_groups": {name: len(values) for name, values in group_sets.items()},
    }


def build_case_label_summaries(
    cases: Sequence[IndexedCase],
) -> Dict[str, CaseLabelSummary]:
    summaries: Dict[str, CaseLabelSummary] = {}
    for case in cases:
        if case.split != "train":
            raise ValueError("label summaries may be built only from the training split")
        labels = _load_cached_array(case)[4]
        if not np.array_equal(labels, np.rint(labels)):
            raise ValueError("non-integer labels in {0}".format(case.scan_id))
        integer_labels = labels.astype(np.int64, copy=False)
        if integer_labels.min() < 0 or integer_labels.max() > 4:
            raise ValueError("labels outside the EC-MTED five-class range")
        counts = tuple(int((integer_labels == value).sum()) for value in range(5))
        present = tuple(index for index, count in enumerate(counts) if count > 0)
        summaries[case.scan_id] = CaseLabelSummary(
            case_id=case.scan_id,
            source=case.source,
            present_classes=present,
            class_counts=counts,
        )
    return summaries


def build_case_label_summaries_from_qc(
    cases: Sequence[IndexedCase],
    qc_path: Path,
) -> Dict[str, CaseLabelSummary]:
    payload = json.loads(Path(qc_path).read_text(encoding="utf-8"))
    scans = {entry["scan_id"]: entry for entry in payload.get("scans", [])}
    missing = sorted(case.scan_id for case in cases if case.scan_id not in scans)
    if missing:
        raise ValueError("QC report is missing {0} training scans".format(len(missing)))
    summaries: Dict[str, CaseLabelSummary] = {}
    for case in cases:
        if case.split != "train":
            raise ValueError("QC summaries may be built only from the training split")
        entry = scans[case.scan_id]
        foreground = (
            int(entry["netc_voxels"]),
            int(entry["snfh_voxels"]),
            int(entry["et_voxels"]),
            int(entry["rc_voxels"]),
        )
        total = int(np.prod(np.asarray(entry["shape"], dtype=np.int64)))
        background = total - sum(foreground)
        if background < 0:
            raise ValueError("negative QC background count for {0}".format(case.scan_id))
        counts = (background,) + foreground
        summaries[case.scan_id] = CaseLabelSummary(
            case_id=case.scan_id,
            source=case.source,
            present_classes=tuple(index for index, count in enumerate(counts) if count > 0),
            class_counts=counts,
        )
    return summaries


def _patch_start(
    spatial_shape: Sequence[int],
    patch_size: Sequence[int],
    center: Optional[Sequence[int]],
    rng: np.random.RandomState,
) -> Tuple[int, int, int]:
    starts = []
    for size, patch, coordinate in zip(
        spatial_shape,
        patch_size,
        center if center is not None else (None, None, None),
    ):
        maximum = max(0, int(size) - int(patch))
        if coordinate is None:
            start = int(rng.randint(0, maximum + 1)) if maximum else 0
        else:
            start = min(max(0, int(coordinate) - int(patch) // 2), maximum)
        starts.append(start)
    return tuple(starts)


def _extract_patch(
    array: np.ndarray,
    patch_size: Sequence[int],
    center: Optional[Sequence[int]],
    rng: np.random.RandomState,
) -> np.ndarray:
    starts = _patch_start(array.shape[1:], patch_size, center, rng)
    slices = tuple(
        slice(start, min(start + int(patch), int(size)))
        for start, patch, size in zip(starts, patch_size, array.shape[1:])
    )
    patch = np.asarray(array[(slice(None),) + slices])
    padding = [(0, 0)] + [
        (0, int(requested) - int(actual))
        for requested, actual in zip(patch_size, patch.shape[1:])
    ]
    if any(after > 0 for _before, after in padding):
        patch = np.pad(patch, padding, mode="constant", constant_values=0)
    return np.array(patch, copy=True)


def _random_coordinate(mask: np.ndarray, rng: np.random.RandomState) -> Optional[np.ndarray]:
    coordinates = np.argwhere(mask)
    if coordinates.size == 0:
        return None
    return coordinates[int(rng.randint(0, len(coordinates)))]


class ECMTEDPatchDataset(Dataset):
    def __init__(
        self,
        cases: Sequence[IndexedCase],
        summaries: Dict[str, CaseLabelSummary],
        patch_size: Sequence[int] = (128, 128, 128),
        seed: int = 20261020,
    ) -> None:
        self.cases = tuple(cases)
        self.summaries = dict(summaries)
        self.patch_size = tuple(int(value) for value in patch_size)
        if len(self.patch_size) != 3 or any(value <= 0 for value in self.patch_size):
            raise ValueError("patch_size must contain three positive values")
        if any(case.scan_id not in self.summaries for case in self.cases):
            raise ValueError("every training case requires a label summary")
        self.seed = int(seed)
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    @property
    def balance_sources(self) -> Tuple[str, ...]:
        return tuple("pre" if case.source == "pdgm" else "ucsf" for case in self.cases)

    @property
    def epoch(self) -> int:
        return int(self._shared_epoch.item())

    def set_epoch(self, epoch: int) -> None:
        self._shared_epoch.fill_(int(epoch))

    def __len__(self) -> int:
        return len(self.cases)

    def _mode_and_target(
        self,
        summary: CaseLabelSummary,
        rng: np.random.RandomState,
    ) -> Tuple[str, int]:
        draw = float(rng.random_sample())
        present_rare = [value for value in (1, 3, 4) if value in summary.present_classes]
        absent_hard = [value for value in (4, 3) if value not in summary.present_classes]
        if draw < 0.35:
            return "regular", -1
        if draw < 0.70:
            if present_rare:
                return "difficult_positive", int(present_rare[int(rng.randint(len(present_rare)))])
            return "regular", -1
        if absent_hard:
            selected = absent_hard[(self.epoch + len(summary.case_id)) % len(absent_hard)]
            return "hard_negative", int(selected)
        if present_rare:
            return "difficult_positive", int(present_rare[int(rng.randint(len(present_rare)))])
        return "regular", -1

    def __getitem__(self, index: int):
        case = self.cases[int(index)]
        summary = self.summaries[case.scan_id]
        array = _load_cached_array(case)
        raw_labels = array[4]
        if not np.array_equal(raw_labels, np.rint(raw_labels)):
            raise ValueError("non-integer labels in {0}".format(case.scan_id))
        labels = raw_labels.astype(np.int64, copy=False)
        rng = np.random.RandomState(
            self.seed + self.epoch * max(1, len(self.cases)) + int(index)
        )
        crop_mode, target_class = self._mode_and_target(summary, rng)
        center = None
        if crop_mode == "difficult_positive":
            center = _random_coordinate(labels == target_class, rng)
            if center is None:
                crop_mode, target_class = "regular", -1
        elif crop_mode == "hard_negative":
            center = _random_coordinate(labels > 0, rng)
            if center is None:
                crop_mode, target_class = "regular", -1
        elif bool((labels > 0).any()) and float(rng.random_sample()) < 0.5:
            center = _random_coordinate(labels > 0, rng)
        patch = _extract_patch(array, self.patch_size, center, rng)
        patch_labels = np.asarray(patch[4], dtype=np.int64)
        allowed = {0, 1, 2, 3} if case.source == "pdgm" else {0, 1, 2, 3, 4}
        illegal = set(np.unique(patch_labels).tolist()) - allowed
        if illegal:
            raise ValueError("illegal labels for {0}: {1}".format(case.scan_id, sorted(illegal)))
        return {
            "images": torch.from_numpy(np.asarray(patch[:4], dtype=np.float32)),
            "labels": torch.from_numpy(np.array(patch_labels, copy=True)),
            "case_id": case.scan_id,
            "source": case.source,
            "crop_mode": crop_mode,
            "target_class": int(target_class),
        }


def create_source_balanced_sampler(
    dataset: ECMTEDPatchDataset,
    num_batches: int,
    seed: int,
) -> BalancedSourceBatchSampler:
    return BalancedSourceBatchSampler(
        dataset.balance_sources,
        batch_size=2,
        num_batches=int(num_batches),
        seed=int(seed),
    )


def build_training_loader(
    cache_index: str,
    patch_size: Sequence[int],
    steps_per_epoch: int,
    workers: int,
    seed: int = 20261020,
) -> Tuple[ECMTEDPatchDataset, DataLoader]:
    validate_approved_cache_index(Path(cache_index))
    cases = load_index_cases(Path(cache_index), split="train")
    index_path = Path(cache_index).resolve()
    qc_path = index_path.parents[1] / "split_v2" / "qc_report.json"
    summaries = (
        build_case_label_summaries_from_qc(cases, qc_path)
        if qc_path.is_file()
        else build_case_label_summaries(cases)
    )
    dataset = ECMTEDPatchDataset(cases, summaries, patch_size=patch_size, seed=seed)
    sampler = create_source_balanced_sampler(dataset, steps_per_epoch, seed + 1)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=int(workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(workers > 0),
    )
    return dataset, loader

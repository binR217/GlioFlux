"""Direct, read-only access to nnU-Net-v1-style preprocessed BraTS arrays."""

import pickle
import re
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


def load_fold(
    task_dir: Path,
    fold: int,
    exclude: Sequence[str] = (),
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    split_file = Path(task_dir) / "splits_final.pkl"
    if not split_file.is_file():
        raise FileNotFoundError(str(split_file))
    with split_file.open("rb") as handle:
        splits = pickle.load(handle)
    if fold < 0 or fold >= len(splits):
        raise ValueError("fold %d is unavailable" % fold)
    train = tuple(str(key) for key in splits[fold]["train"])
    val = tuple(str(key) for key in splits[fold]["val"])
    excluded = set(str(key) for key in exclude)
    train = tuple(key for key in train if key not in excluded)
    val = tuple(key for key in val if key not in excluded)
    overlap = sorted(set(train) & set(val))
    if overlap:
        raise ValueError("train/validation overlap: " + ", ".join(overlap))
    return train, val


def load_test_case_ids(task_dir: Path) -> Tuple[str, ...]:
    """Read the held-out test case IDs from the raw ``imagesTs`` directory.

    The nnU-Net-style task layout keeps the raw ``imagesTr``/``imagesTs`` folders
    in the parent of the preprocessed task directory. The 24 ``imagesTs`` cases
    overlap with ``imagesTr``, so they must be excluded from training to obtain a
    clean held-out evaluation (VaCo-NeXt Phase 0, plan B).
    """
    images_ts = Path(task_dir).parent / "imagesTs"
    if not images_ts.is_dir():
        return ()
    identifiers = []
    for path in images_ts.glob("BRATS_*.nii.gz"):
        match = re.search(r"BRATS_(\d+)", path.name)
        if match:
            identifiers.append("BRATS_%03d" % int(match.group(1)))
    return tuple(sorted(identifiers))


def _crop_start(
    spatial_shape: Sequence[int],
    patch_size: Sequence[int],
    rng: np.random.RandomState,
    foreground: np.ndarray,
) -> Tuple[int, int, int]:
    starts = []
    for axis, (size, patch) in enumerate(zip(spatial_shape, patch_size)):
        maximum = max(0, int(size) - int(patch))
        if foreground.size:
            coordinate = int(foreground[axis])
            lower = max(0, coordinate - int(patch) + 1)
            upper = min(coordinate, maximum)
            starts.append(lower if upper <= lower else int(rng.randint(lower, upper + 1)))
        else:
            starts.append(0 if maximum == 0 else int(rng.randint(0, maximum + 1)))
    return tuple(starts)


def sample_patch(
    array: np.ndarray,
    patch_size: Sequence[int],
    oversample_foreground: bool,
    rng: np.random.RandomState,
) -> np.ndarray:
    if array.ndim != 4 or array.shape[0] < 2:
        raise ValueError("expected channel-first image plus segmentation array")
    patch_size = tuple(int(value) for value in patch_size)
    if len(patch_size) != 3:
        raise ValueError("patch_size must have three values")
    foreground = np.empty((0,), dtype=np.int64)
    if oversample_foreground:
        locations = np.argwhere(np.asarray(array[-1]) > 0)
        if len(locations):
            foreground = locations[int(rng.randint(0, len(locations)))]
    starts = _crop_start(array.shape[1:], patch_size, rng, foreground)
    slices = tuple(slice(start, min(start + patch, size)) for start, patch, size in zip(starts, patch_size, array.shape[1:]))
    cropped = np.asarray(array[(slice(None), *slices)])
    padding = [(0, 0)] + [(0, patch - current) for current, patch in zip(cropped.shape[1:], patch_size)]
    if any(after for _, after in padding):
        cropped = np.pad(cropped, padding, mode="constant", constant_values=0)
    return np.array(cropped, copy=True)


class BraTSStageDataset(Dataset):
    def __init__(
        self,
        stage_dir: Path,
        case_ids: Sequence[str],
        patch_size: Sequence[int] = (128, 128, 128),
        training: bool = True,
        oversample_probability: float = 0.33,
        seed: int = 12345,
    ) -> None:
        self.stage_dir = Path(stage_dir)
        self.case_ids = tuple(str(case_id) for case_id in case_ids)
        self.patch_size = tuple(int(value) for value in patch_size)
        self.training = bool(training)
        self.oversample_probability = float(oversample_probability)
        self.seed = int(seed)
        self.epoch = 0
        missing = [case_id for case_id in self.case_ids if not self._case_path(case_id).is_file()]
        if missing:
            raise FileNotFoundError("missing cases: " + ", ".join(missing))

    def _case_path(self, case_id: str) -> Path:
        npy = self.stage_dir / (case_id + ".npy")
        return npy if npy.is_file() else self.stage_dir / (case_id + ".npz")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.case_ids)

    def _load(self, path: Path) -> np.ndarray:
        if path.suffix == ".npy":
            return np.load(str(path), mmap_mode="r")
        with np.load(str(path)) as archive:
            key = "data" if "data" in archive else archive.files[0]
            return archive[key]

    def __getitem__(self, index: int) -> Dict[str, object]:
        case_id = self.case_ids[index]
        source = self._load(self._case_path(case_id))
        rng = np.random.RandomState(self.seed + self.epoch * max(1, len(self)) + index)
        oversample = self.training and rng.random_sample() < self.oversample_probability
        if self.training:
            patch = sample_patch(source, self.patch_size, oversample, rng)
        else:
            starts = tuple(max(0, (size - patch) // 2) for size, patch in zip(source.shape[1:], self.patch_size))
            slices = tuple(slice(start, min(start + patch, size)) for start, patch, size in zip(starts, self.patch_size, source.shape[1:]))
            cropped = np.asarray(source[(slice(None), *slices)])
            padding = [(0, 0)] + [(0, patch - current) for current, patch in zip(cropped.shape[1:], self.patch_size)]
            patch = np.pad(cropped, padding, mode="constant", constant_values=0).copy()
        image = torch.from_numpy(patch[:-1].astype(np.float32, copy=False))
        target_array = patch[-1:].astype(np.int64, copy=False)
        target_array[target_array < 0] = 0
        target = torch.from_numpy(target_array)
        return {"image": image, "target": target, "case_id": case_id}


def make_deep_supervision_targets(
    target: object,
    output_shapes: Sequence[Sequence[int]],
) -> Tuple[torch.Tensor, ...]:
    tensor = torch.as_tensor(target).long()
    if tensor.ndim != 4 or tensor.shape[0] != 1:
        raise ValueError("target must have shape [1,D,H,W]")
    batched = tensor.unsqueeze(0).float()
    results = []
    for shape in output_shapes:
        spatial_shape = tuple(int(value) for value in shape[-3:])
        resized = F.interpolate(batched, size=spatial_shape, mode="nearest")
        results.append(resized[0].long())
    return tuple(results)

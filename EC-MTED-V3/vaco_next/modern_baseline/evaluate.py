"""Whole-volume sliding-window inference plus BraTS WT/TC/ET Dice and HD95.

Evaluates a trained modern MedNeXt-S checkpoint on the held-out ``imagesTs``
cases using the preprocessed stage arrays. The plans are 1 mm isotropic
(``original_spacing == current_spacing == [1, 1, 1]``), so prediction and the
stage label share the same cropped coordinate frame and no back-resampling is
required.

The raw ``imagesTs`` cases overlap with ``imagesTr`` (20 of the 24 sit in fold 0's
training split). A trustworthy result therefore requires a checkpoint trained with
``--holdout-test``; evaluating a checkpoint trained on the full 484-case fold 0
reports optimistically leaked numbers for 20 of the 24 cases.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from .checkpoint import load_checkpoint
from .dataset import load_test_case_ids
from .model import create_modern_mednext_s

BRATS_REGIONS = {"WT": (1, 2, 3), "TC": (2, 3), "ET": (3,)}
PATCH_SIZE = (128, 128, 128)
STEP_SIZE = (64, 64, 64)
NUM_CLASSES = 4


def compute_gaussian(patch_size: Sequence[int], sigma_scale: float = 0.125) -> np.ndarray:
    """Return an unnormalised Gaussian window over a patch (mirrors nnU-Net)."""
    patch_size = tuple(int(value) for value in patch_size)
    sigmas = [value * sigma_scale for value in patch_size]
    centers = [(value - 1) / 2 for value in patch_size]
    axes = [np.arange(value, dtype=np.float64) for value in patch_size]
    grid = np.meshgrid(*axes, indexing="ij")
    window = np.ones(patch_size, dtype=np.float64)
    for axis in range(len(patch_size)):
        window *= np.exp(-0.5 * ((grid[axis] - centers[axis]) / sigmas[axis]) ** 2)
    return window.astype(np.float32)


def _patch_starts(size: int, patch: int, step: int) -> List[int]:
    if size <= patch:
        return [0]
    positions = list(range(0, size - patch, step))
    last = size - patch
    if not positions or positions[-1] != last:
        positions.append(last)
    return positions


@torch.no_grad()
def sliding_window_predict(
    model: torch.nn.Module,
    image: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Return the argmax label volume ``(D, H, W)`` for a channel-first image."""
    if image.ndim != 4 or image.shape[0] != 4:
        raise ValueError("image must have shape (4, D, H, W)")
    model.eval()
    d_size, h_size, w_size = image.shape[1:]
    window = torch.from_numpy(compute_gaussian(PATCH_SIZE)).to(device=device)
    prob_sum = torch.zeros((NUM_CLASSES, d_size, h_size, w_size), device=device, dtype=torch.float32)
    weight_sum = torch.zeros((d_size, h_size, w_size), device=device, dtype=torch.float32)
    image_t = torch.from_numpy(np.asarray(image, dtype=np.float32)).to(device=device)

    d_starts = _patch_starts(d_size, PATCH_SIZE[0], STEP_SIZE[0])
    h_starts = _patch_starts(h_size, PATCH_SIZE[1], STEP_SIZE[1])
    w_starts = _patch_starts(w_size, PATCH_SIZE[2], STEP_SIZE[2])

    for ds in d_starts:
        for hs in h_starts:
            for ws in w_starts:
                de = min(ds + PATCH_SIZE[0], d_size)
                he = min(hs + PATCH_SIZE[1], h_size)
                we = min(ws + PATCH_SIZE[2], w_size)
                patch = image_t[:, ds:de, hs:he, ws:we]
                pd, ph, pw = patch.shape[1:]
                pad_d = PATCH_SIZE[0] - pd
                pad_h = PATCH_SIZE[1] - ph
                pad_w = PATCH_SIZE[2] - pw
                if pad_d or pad_h or pad_w:
                    patch = F.pad(patch, (0, pad_w, 0, pad_h, 0, pad_d), mode="constant", value=0.0)
                batch = patch.unsqueeze(0)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    outputs = model(batch)
                prob = torch.softmax(outputs[0].float(), dim=1)[0]
                w_crop = window[:pd, :ph, :pw]
                prob_sum[:, ds:de, hs:he, ws:we] += prob[:, :pd, :ph, :pw] * w_crop[None]
                weight_sum[ds:de, hs:he, ws:we] += w_crop

    prediction = torch.argmax(prob_sum / weight_sum[None], dim=0)
    return prediction.cpu().numpy()


def dice_score(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)
    denominator = int(pred.sum()) + int(target.sum())
    if denominator == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, target).sum() / denominator)


def hd95_score(pred: np.ndarray, target: np.ndarray, spacing: Sequence[float]) -> float:
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)
    pred_nonempty = bool(pred.any())
    target_nonempty = bool(target.any())
    if not pred_nonempty and not target_nonempty:
        return 0.0
    if pred_nonempty != target_nonempty:
        extent = np.asarray(pred.shape, dtype=np.float64) * np.asarray(spacing, dtype=np.float64)
        return float(np.linalg.norm(extent))
    from medpy.metric.binary import hd95

    return float(hd95(pred, target, voxelspacing=spacing, connectivity=1))


def regions_from_labels(labels: np.ndarray) -> Dict[str, np.ndarray]:
    labels = np.asarray(labels)
    return {name: np.isin(labels, class_ids) for name, class_ids in BRATS_REGIONS.items()}


def evaluate_case(
    model: torch.nn.Module,
    array: np.ndarray,
    device: torch.device,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
) -> Dict[str, float]:
    image = np.asarray(array[:4], dtype=np.float32).copy()
    label = np.asarray(array[4], dtype=np.int64).copy()
    label[label < 0] = 0
    prediction = sliding_window_predict(model, image, device)
    pred_regions = regions_from_labels(prediction)
    gt_regions = regions_from_labels(label)
    row: Dict[str, float] = {}
    for name in BRATS_REGIONS:
        row["%s_dice" % name] = dice_score(pred_regions[name], gt_regions[name])
        row["%s_hd95" % name] = hd95_score(pred_regions[name], gt_regions[name], spacing)
    return row


def summarize(rows: List[Dict[str, float]]) -> Dict[str, object]:
    summary: Dict[str, object] = {"num_cases": len(rows), "regions": {}}
    for region in BRATS_REGIONS:
        dice_values = np.asarray([row["%s_dice" % region] for row in rows], dtype=np.float64)
        hd_values = np.asarray([row["%s_hd95" % region] for row in rows], dtype=np.float64)
        summary["regions"][region] = {
            "dice_mean": float(dice_values.mean()),
            "hd95_mean": float(hd_values.mean()),
        }
    summary["average"] = {
        "dice_mean": float(np.mean([summary["regions"][r]["dice_mean"] for r in BRATS_REGIONS])),
        "hd95_mean": float(np.mean([summary["regions"][r]["hd95_mean"] for r in BRATS_REGIONS])),
    }
    return summary


def _stage_path(task_dir: Path, case_id: str) -> Path:
    stage_dir = Path(task_dir) / "nnFormerData_plans_v2.1_stage0"
    npy = stage_dir / (case_id + ".npy")
    return npy if npy.is_file() else stage_dir / (case_id + ".npz")


def _load_case(task_dir: Path, case_id: str) -> np.ndarray:
    path = _stage_path(task_dir, case_id)
    if path.suffix == ".npy":
        return np.load(str(path), mmap_mode="r")
    with np.load(str(path)) as archive:
        key = "data" if "data" in archive else archive.files[0]
        return archive[key]


def run_evaluation(
    checkpoint: Path,
    task_dir: Path,
    case_ids: Sequence[str],
    device: torch.device,
) -> Dict[str, object]:
    model = create_modern_mednext_s(gradient_checkpointing=False).to(device)
    load_checkpoint(checkpoint, model, None, None, "", weights_only=True)

    rows: List[Dict[str, float]] = []
    per_case: Dict[str, Dict[str, float]] = {}
    started = time.perf_counter()
    for index, case_id in enumerate(case_ids, start=1):
        array = _load_case(task_dir, case_id)
        row = evaluate_case(model, array, device)
        rows.append(row)
        per_case[case_id] = row
        print(
            "[%d/%d] %s  WT dice %.4f  TC dice %.4f  ET dice %.4f"
            % (index, len(case_ids), case_id, row["WT_dice"], row["TC_dice"], row["ET_dice"]),
            flush=True,
        )
    elapsed = time.perf_counter() - started
    summary = summarize(rows)
    summary["elapsed_seconds"] = float(elapsed)
    summary["cases"] = per_case
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cases",
        nargs="*",
        help="case IDs to evaluate; defaults to the raw imagesTs cases",
    )
    parser.add_argument("--limit", type=int, help="evaluate only the first N cases")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = build_parser().parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("evaluation requires a CUDA device")
    device = torch.device("cuda")

    case_ids = arguments.cases if arguments.cases else list(load_test_case_ids(arguments.task_dir))
    if arguments.limit is not None:
        case_ids = case_ids[: arguments.limit]
    if not case_ids:
        raise RuntimeError("no case IDs to evaluate")

    summary = run_evaluation(arguments.checkpoint, arguments.task_dir, case_ids, device)
    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))
    print("summary written to", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

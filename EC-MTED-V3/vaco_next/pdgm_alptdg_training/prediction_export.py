"""Original-space prediction export and deterministic paired visualizations."""

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Set, Tuple

import nibabel as nib
import numpy as np

from .dataset import IndexedCase


LABELS = {0: "background", 1: "NETC", 2: "SNFH", 3: "ET", 4: "RC"}
VISUALIZATION_SEED = 20260921


@dataclass(frozen=True)
class SpatialMetadata:
    scan_id: str
    original_shape_xyz: Tuple[int, int, int]
    crop_bbox_zyx: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]
    source_label_path: Path
    affine: np.ndarray


def _read_json(path: Path) -> Dict[str, object]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _spatial_entry(cache_index_path: Path, case: IndexedCase) -> Mapping[str, object]:
    payload = _read_json(cache_index_path)
    entry = payload.get("cases", {}).get(case.scan_id)
    if not isinstance(entry, Mapping):
        raise ValueError("missing cache metadata for %s" % case.scan_id)
    preprocessing = entry.get("preprocessing", {})
    if entry.get("reused"):
        reused_id = preprocessing.get("reused_from_scan_id")
        old_path = payload.get("old_alptdg_cache_index")
        if not reused_id or not old_path:
            raise ValueError("missing reused metadata for %s" % case.scan_id)
        old_entry = _read_json(Path(old_path)).get("cases", {}).get(reused_id)
        if not isinstance(old_entry, Mapping):
            raise ValueError("missing original ALPTDG metadata for %s" % case.scan_id)
        return old_entry
    if not isinstance(preprocessing, Mapping):
        raise ValueError("missing preprocessing metadata for %s" % case.scan_id)
    return preprocessing


def resolve_spatial_metadata(cache_index_path: Path, case: IndexedCase) -> SpatialMetadata:
    entry = _spatial_entry(Path(cache_index_path), case)
    try:
        original_shape = tuple(int(value) for value in entry["original_shape_xyz"])
        crop_bbox = tuple(tuple(int(value) for value in pair) for pair in entry["crop_bbox_zyx"])
        label_path = Path(entry["source_paths"]["label"]).resolve()
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("invalid spatial metadata for %s" % case.scan_id) from error
    if len(original_shape) != 3 or len(crop_bbox) != 3 or any(len(pair) != 2 for pair in crop_bbox):
        raise ValueError("invalid spatial dimensions for %s" % case.scan_id)
    if not label_path.is_file():
        raise FileNotFoundError("source label for %s: %s" % (case.scan_id, label_path))
    source = nib.load(str(label_path))
    if tuple(source.shape) != original_shape:
        raise ValueError("source label shape mismatch for %s" % case.scan_id)
    affine = np.asarray(source.affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("invalid affine for %s" % case.scan_id)
    return SpatialMetadata(case.scan_id, original_shape, crop_bbox, label_path, affine)


def _validate_cropped_prediction(prediction_zyx: np.ndarray, metadata: SpatialMetadata) -> np.ndarray:
    prediction = np.asarray(prediction_zyx)
    if prediction.ndim != 3:
        raise ValueError("prediction must be 3-D for %s" % metadata.scan_id)
    if not np.issubdtype(prediction.dtype, np.integer):
        raise ValueError("prediction must contain integer labels for %s" % metadata.scan_id)
    unique = np.unique(prediction)
    if unique.size and (int(unique.min()) < 0 or int(unique.max()) > 4):
        raise ValueError("prediction labels outside 0..4 for %s" % metadata.scan_id)
    expected = tuple(stop - start for start, stop in metadata.crop_bbox_zyx)
    if tuple(prediction.shape) != expected:
        raise ValueError(
            "crop/prediction shape mismatch for %s: expected %s, found %s"
            % (metadata.scan_id, expected, tuple(prediction.shape))
        )
    return np.asarray(prediction, dtype=np.uint8)


def restore_prediction_xyz(prediction_zyx: np.ndarray, metadata: SpatialMetadata) -> np.ndarray:
    prediction = _validate_cropped_prediction(prediction_zyx, metadata)
    full_zyx = np.zeros(tuple(reversed(metadata.original_shape_xyz)), dtype=np.uint8)
    slices = tuple(slice(start, stop) for start, stop in metadata.crop_bbox_zyx)
    if full_zyx[slices].shape != prediction.shape:
        raise ValueError("crop bounds outside original volume for %s" % metadata.scan_id)
    full_zyx[slices] = prediction
    restored = np.transpose(full_zyx, (2, 1, 0))
    if tuple(restored.shape) != metadata.original_shape_xyz:
        raise ValueError("restored shape mismatch for %s" % metadata.scan_id)
    return restored


def _crop_original_prediction(prediction_xyz: np.ndarray, metadata: SpatialMetadata) -> np.ndarray:
    if tuple(prediction_xyz.shape) != metadata.original_shape_xyz:
        raise ValueError("stored prediction shape mismatch for %s" % metadata.scan_id)
    full_zyx = np.transpose(prediction_xyz, (2, 1, 0))
    slices = tuple(slice(start, stop) for start, stop in metadata.crop_bbox_zyx)
    return _validate_cropped_prediction(full_zyx[slices], metadata)


def load_valid_prediction(path: Path, metadata: SpatialMetadata) -> np.ndarray:
    image = nib.load(str(path))
    if image.get_data_dtype() != np.dtype(np.uint8):
        raise ValueError("stored prediction dtype mismatch for %s" % metadata.scan_id)
    if not np.allclose(image.affine, metadata.affine, rtol=0.0, atol=1e-6):
        raise ValueError("stored prediction affine mismatch for %s" % metadata.scan_id)
    data = np.asanyarray(image.dataobj)
    return _crop_original_prediction(data, metadata)


def save_prediction_atomic(path: Path, prediction_zyx: np.ndarray, metadata: SpatialMetadata) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    restored = restore_prediction_xyz(prediction_zyx, metadata)
    source = nib.load(str(metadata.source_label_path))
    header = source.header.copy()
    header.set_data_dtype(np.uint8)
    temporary = path.with_name(".%s.tmp.nii.gz" % path.name[:-7])
    try:
        nib.save(nib.Nifti1Image(restored, metadata.affine, header), str(temporary))
        load_valid_prediction(temporary, metadata)
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def manifest_provenance(checkpoint_sha256: str, cache_sha256: str, tta: str) -> Dict[str, object]:
    return {
        "schema_version": 1,
        "checkpoint_sha256": checkpoint_sha256,
        "cache_index_sha256": cache_sha256,
        "tta": tta,
        "labels": {str(key): value for key, value in LABELS.items()},
    }


def load_completed_manifest(path: Path, provenance: Mapping[str, object]) -> Set[str]:
    path = Path(path)
    if not path.is_file():
        return set()
    payload = _read_json(path)
    expected = dict(provenance)
    observed = {key: payload.get(key) for key in expected}
    if observed != expected:
        return set()
    completed = payload.get("completed_scan_ids", [])
    return {str(scan_id) for scan_id in completed}


def write_completed_manifest_atomic(
    path: Path, provenance: Mapping[str, object], completed_scan_ids: Iterable[str],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(provenance)
    payload["completed_scan_ids"] = sorted(set(completed_scan_ids))
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def select_visualization_pairs(
    cases: Sequence[IndexedCase], seed: int = VISUALIZATION_SEED,
) -> Tuple[Tuple[IndexedCase, IndexedCase], ...]:
    grouped = {}
    for case in cases:
        grouped.setdefault(case.patient_group_id, []).append(case)
    eligible = sorted(
        group for group, members in grouped.items()
        if any(item.source == "pdgm" for item in members)
        and any(item.source == "alptdg" for item in members)
    )
    if len(eligible) < 3:
        raise ValueError("at least three paired patient groups are required")
    selected = random.Random(int(seed)).sample(eligible, 3)
    pairs = []
    for group in selected:
        members = grouped[group]
        pre = [item for item in members if item.source == "pdgm" and item.treatment_state == "pre"]
        post = [item for item in members if item.source == "alptdg" and item.timepoint == "time1"]
        if len(pre) != 1 or len(post) != 1:
            raise ValueError("selected group %s does not have one pre and one post/time1 scan" % group)
        pairs.append((pre[0], post[0]))
    return tuple(pairs)


def select_gt_axial_slice(target: np.ndarray, prediction: Optional[np.ndarray] = None) -> int:
    del prediction
    target = np.asarray(target)
    if target.ndim != 3:
        raise ValueError("target must be 3-D")
    return int((target > 0).sum(axis=(1, 2)).argmax())


def _display_slice(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    finite = values[np.isfinite(values)]
    nonzero = finite[finite != 0]
    sample = nonzero if nonzero.size else finite
    if not sample.size:
        return np.zeros_like(values)
    low, high = np.percentile(sample, (1, 99))
    if high <= low:
        return np.zeros_like(values)
    return np.clip((values - low) / (high - low), 0, 1)


def _dice_caption(row: Mapping[str, object]) -> str:
    parts = []
    for region in ("NETC", "SNFH", "ET", "RC", "WT"):
        if not row.get(region + "_present", 0):
            parts.append(region + "=absent")
        else:
            parts.append("%s=%.3f" % (region, float(row[region + "_dice"])))
    return "  ".join(parts)


def render_selected_pairs(
    cases: Sequence[IndexedCase],
    rows_by_scan: Mapping[str, Mapping[str, object]],
    cache_index_path: Path,
    prediction_dir: Path,
    output_dir: Path,
    seed: int = VISUALIZATION_SEED,
) -> Tuple[Path, ...]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    label_cmap = ListedColormap(["black", "#ef476f", "#06d6a0", "#ffd166", "#118ab2"])
    error_cmap = ListedColormap(["black", "#ff00ff", "#00ffff", "#ff8c00"])
    written = []
    for pre, post in select_visualization_pairs(cases, seed=seed):
        figure, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
        for row_index, case in enumerate((pre, post)):
            with np.load(str(case.cache_path)) as archive:
                data = archive["data"]
            image, target = np.asarray(data[0]), np.asarray(data[4], dtype=np.uint8)
            metadata = resolve_spatial_metadata(cache_index_path, case)
            prediction = load_valid_prediction(Path(prediction_dir) / (case.scan_id + ".nii.gz"), metadata)
            slice_index = select_gt_axial_slice(target, prediction)
            base = _display_slice(image[slice_index])
            gt = target[slice_index]
            pred = prediction[slice_index]
            error = np.zeros_like(gt, dtype=np.uint8)
            error[(gt > 0) & (pred == 0)] = 1
            error[(gt == 0) & (pred > 0)] = 2
            error[(gt > 0) & (pred > 0) & (gt != pred)] = 3
            titles = ("FLAIR", "GT overlay", "Prediction overlay", "Errors")
            for column, title in enumerate(titles):
                axes[row_index, column].imshow(base, cmap="gray")
                axes[row_index, column].set_title(title)
                axes[row_index, column].axis("off")
            axes[row_index, 1].imshow(np.ma.masked_where(gt == 0, gt), cmap=label_cmap, vmin=0, vmax=4, alpha=0.62)
            axes[row_index, 2].imshow(np.ma.masked_where(pred == 0, pred), cmap=label_cmap, vmin=0, vmax=4, alpha=0.62)
            axes[row_index, 3].imshow(np.ma.masked_where(error == 0, error), cmap=error_cmap, vmin=0, vmax=3, alpha=0.75)
            stage = "pre" if case.treatment_state == "pre" else "post/time1"
            axes[row_index, 0].set_ylabel("%s\n%s\nz=%d" % (stage, case.scan_id, slice_index), fontsize=9)
            figure.text(0.5, 0.515 if row_index == 0 else 0.01, _dice_caption(rows_by_scan[case.scan_id]), ha="center", fontsize=8)
        handles = [Patch(color=label_cmap(index), label=LABELS[index]) for index in range(1, 5)]
        handles.extend((Patch(color="#ff00ff", label="false negative"), Patch(color="#00ffff", label="false positive"), Patch(color="#ff8c00", label="wrong class")))
        figure.legend(handles=handles, loc="upper center", ncol=7, fontsize=8)
        figure.suptitle("Baseline pre/post comparison: %s" % pre.patient_group_id, fontsize=13)
        final = output_dir / (pre.patient_group_id + ".png")
        temporary = output_dir / (".%s.tmp.png" % pre.patient_group_id)
        figure.savefig(str(temporary), dpi=180, bbox_inches="tight")
        plt.close(figure)
        os.replace(str(temporary), str(final))
        written.append(final)
    return tuple(written)

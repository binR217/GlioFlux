"""Whole-volume EC-MTED inference, strict split access, and clinical metrics."""

import hashlib
import json
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from vaco_next.modern_baseline.evaluate import compute_gaussian, hd95_score
from vaco_next.pdgm_alptdg_training.dataset import IndexedCase, load_index_cases

from .config import ECMTEDConfig, autocast_dtype
from .data import validate_approved_cache_index
from .model import ECMTED

REGIONS = {
    "NETC": (1,),
    "SNFH": (2,),
    "ET": (3,),
    "RC": (4,),
    "TC": (1, 3),
    "WT": (1, 2, 3),
}
FLIP_AXES = (
    (),
    (0,),
    (1,),
    (2,),
    (0, 1),
    (0, 2),
    (1, 2),
    (0, 1, 2),
)
SELECTION_TERMS = (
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


def _patch_starts(size: int, patch: int, overlap: float) -> List[int]:
    if size <= patch:
        return [0]
    step = max(1, int(round(patch * (1.0 - overlap))))
    starts = list(range(0, size - patch + 1, step))
    final = size - patch
    if starts[-1] != final:
        starts.append(final)
    return starts


@torch.no_grad()
def _predict_one_view(
    model: ECMTED,
    image: torch.Tensor,
    patch_size: Tuple[int, int, int],
    overlap: float,
) -> torch.Tensor:
    if image.ndim != 4 or image.shape[0] != 4:
        raise ValueError("image must have shape [4,D,H,W]")
    device = next(model.parameters()).device
    image = image.to(device=device, dtype=torch.float32)
    spatial = tuple(int(value) for value in image.shape[1:])
    gaussian = torch.from_numpy(compute_gaussian(patch_size)).to(device=device, dtype=torch.float32)
    probability_sum = torch.zeros((5,) + spatial, device=device, dtype=torch.float32)
    weight_sum = torch.zeros(spatial, device=device, dtype=torch.float32)
    starts = [
        _patch_starts(size, patch, overlap)
        for size, patch in zip(spatial, patch_size)
    ]
    for depth in starts[0]:
        for height in starts[1]:
            for width in starts[2]:
                origin = (depth, height, width)
                ends = tuple(
                    min(start + patch, size)
                    for start, patch, size in zip(origin, patch_size, spatial)
                )
                patch = image[:, depth : ends[0], height : ends[1], width : ends[2]]
                current = tuple(int(value) for value in patch.shape[1:])
                padding = tuple(requested - actual for requested, actual in zip(patch_size, current))
                if any(padding):
                    patch = F.pad(
                        patch,
                        (0, padding[2], 0, padding[1], 0, padding[0]),
                        mode="constant",
                        value=0.0,
                    )
                with torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype(
                        device.type, ECMTEDConfig().training.amp_dtype
                    ),
                    enabled=device.type == "cuda",
                ):
                    output = model(patch.unsqueeze(0), epoch=1000)
                probabilities = output.probabilities[0].float()
                local_weight = gaussian[: current[0], : current[1], : current[2]]
                probability_sum[:, depth : ends[0], height : ends[1], width : ends[2]] += (
                    probabilities[:, : current[0], : current[1], : current[2]]
                    * local_weight.unsqueeze(0)
                )
                weight_sum[depth : ends[0], height : ends[1], width : ends[2]] += local_weight
    return probability_sum / weight_sum.clamp_min(1e-8).unsqueeze(0)


@torch.no_grad()
def predict_sliding_window(
    model: ECMTED,
    image: torch.Tensor,
    patch_size: Tuple[int, int, int] = (128, 128, 128),
    overlap: float = 0.5,
    tta: bool = False,
) -> torch.Tensor:
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0,1)")
    was_training = model.training
    model.eval()
    try:
        if not tta:
            return _predict_one_view(model, image, patch_size, overlap).cpu()
        accumulator = None
        for axes in FLIP_AXES:
            image_dims = tuple(axis + 1 for axis in axes)
            transformed = torch.flip(image, dims=image_dims) if axes else image
            prediction = _predict_one_view(model, transformed, patch_size, overlap)
            probability_dims = tuple(axis + 1 for axis in axes)
            restored = torch.flip(prediction, dims=probability_dims) if axes else prediction
            accumulator = restored if accumulator is None else accumulator + restored
        return (accumulator / float(len(FLIP_AXES))).cpu()
    finally:
        model.train(was_training)


def _region_mask(labels: np.ndarray, values: Sequence[int]) -> np.ndarray:
    return np.isin(labels, tuple(values))


def _safe_dice(prediction: np.ndarray, target: np.ndarray) -> float:
    denominator = int(prediction.sum()) + int(target.sum())
    if denominator == 0:
        return 1.0
    return float(2.0 * np.logical_and(prediction, target).sum() / denominator)


def _precision_recall(prediction: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
    true_positive = int(np.logical_and(prediction, target).sum())
    predicted_positive = int(prediction.sum())
    target_positive = int(target.sum())
    precision = 1.0 if predicted_positive == 0 and target_positive == 0 else (
        float(true_positive / predicted_positive) if predicted_positive else 0.0
    )
    recall = 1.0 if target_positive == 0 else float(true_positive / target_positive)
    return precision, recall


def _largest_26_component_volume(mask: np.ndarray, voxel_volume: float) -> float:
    from scipy import ndimage

    labels, count = ndimage.label(mask.astype(np.uint8), structure=np.ones((3, 3, 3)))
    if count == 0:
        return 0.0
    sizes = np.bincount(labels.reshape(-1))[1:]
    return float(sizes.max() * voxel_volume)


def compute_case_metrics(
    prediction: torch.Tensor,
    labels: torch.Tensor,
    source: str,
    spacing: Tuple[float, float, float],
) -> Dict[str, float]:
    if prediction.ndim == 4 and prediction.shape[0] == 5:
        prediction = prediction.argmax(dim=0)
    predicted_labels = np.asarray(prediction.detach().cpu() if torch.is_tensor(prediction) else prediction)
    target_labels = np.asarray(labels.detach().cpu() if torch.is_tensor(labels) else labels)
    if predicted_labels.shape != target_labels.shape:
        raise ValueError("prediction and target shapes must match")
    if source not in ("pdgm", "alptdg"):
        raise ValueError("source must be pdgm or alptdg")
    voxel_volume = float(np.prod(np.asarray(spacing, dtype=np.float64)))
    metrics: Dict[str, float] = {}
    for name, values in REGIONS.items():
        if source == "pdgm" and name == "RC":
            continue
        predicted_region = _region_mask(predicted_labels, values)
        target_region = _region_mask(target_labels, values)
        precision, recall = _precision_recall(predicted_region, target_region)
        metrics[name + "_present"] = int(target_region.any())
        metrics[name + "_dice"] = _safe_dice(predicted_region, target_region)
        metrics[name + "_precision"] = precision
        metrics[name + "_recall"] = recall
        metrics[name + "_false_positive_volume"] = float(
            np.logical_and(predicted_region, ~target_region).sum() * voxel_volume
        )
        metrics[name + "_predicted_largest_26_component_volume"] = (
            _largest_26_component_volume(predicted_region, voxel_volume)
        )
        metrics[name + "_target_largest_26_component_volume"] = (
            _largest_26_component_volume(target_region, voxel_volume)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            metrics[name + "_hd95"] = float(
                hd95_score(predicted_region, target_region, spacing)
            )
    if source == "pdgm":
        false_rc = predicted_labels == 4
        metrics["rc_false_positive_case"] = int(false_rc.any())
        metrics["rc_false_positive_volume"] = float(false_rc.sum() * voxel_volume)
    if source == "alptdg" and not bool((target_labels == 3).any()):
        false_et = predicted_labels == 3
        metrics["absent_et_false_positive_case"] = int(false_et.any())
        metrics["absent_et_false_positive_volume"] = float(false_et.sum() * voxel_volume)
    return metrics


def _present_mean(rows: Sequence[Mapping[str, object]], region: str) -> float:
    selected = [
        float(row[region + "_dice"])
        for row in rows
        if bool(row.get(region + "_present", 0)) and region + "_dice" in row
    ]
    return float(np.mean(selected)) if selected else float("nan")


def aggregate_validation(rows: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    pdgm = [row for row in rows if row["source"] == "pdgm"]
    alptdg = [row for row in rows if row["source"] == "alptdg"]
    selection_metrics = {
        "pdgm/NETC": _present_mean(pdgm, "NETC"),
        "pdgm/SNFH": _present_mean(pdgm, "SNFH"),
        "pdgm/ET": _present_mean(pdgm, "ET"),
        "pdgm/TC": _present_mean(pdgm, "TC"),
        "pdgm/WT": _present_mean(pdgm, "WT"),
        "alptdg/NETC": _present_mean(alptdg, "NETC"),
        "alptdg/SNFH": _present_mean(alptdg, "SNFH"),
        "alptdg/ET": _present_mean(alptdg, "ET"),
        "alptdg/RC": _present_mean(alptdg, "RC"),
        "alptdg/TC": _present_mean(alptdg, "TC"),
        "alptdg/WT": _present_mean(alptdg, "WT"),
    }
    combined_present = {
        region: _present_mean(rows, region)
        for region in ("NETC", "SNFH", "ET", "RC", "TC", "WT")
    }
    return {
        "num_cases": len(rows),
        "selection_metrics": selection_metrics,
        "combined_present_dice": combined_present,
        "pdgm_false_rc_cases": int(
            sum(int(row.get("rc_false_positive_case", 0)) for row in pdgm)
        ),
        "alptdg_absent_et_cases": int(
            sum("absent_et_false_positive_case" in row for row in alptdg)
        ),
        "alptdg_false_et_cases": int(
            sum(int(row.get("absent_et_false_positive_case", 0)) for row in alptdg)
        ),
        "cases": list(rows),
    }


def paired_patient_bootstrap(
    rows: Sequence[Mapping[str, object]],
    metric: str,
    iterations: int = 2000,
    seed: int = 20261020,
) -> Dict[str, float]:
    grouped: Dict[str, List[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["patient_group_id"]), []).append(float(row[metric]))
    if len(grouped) != 59:
        raise ValueError("paired bootstrap requires exactly 59 patient groups")
    group_values = np.asarray([np.mean(values) for values in grouped.values()], dtype=np.float64)
    rng = np.random.RandomState(seed)
    samples = np.empty(int(iterations), dtype=np.float64)
    for index in range(int(iterations)):
        draw = rng.randint(0, len(group_values), size=len(group_values))
        samples[index] = float(group_values[draw].mean())
    return {
        "patient_groups": 59,
        "iterations": int(iterations),
        "mean": float(group_values.mean()),
        "ci95_low": float(np.percentile(samples, 2.5)),
        "ci95_high": float(np.percentile(samples, 97.5)),
    }


def paired_stage_difference_bootstrap(
    rows: Sequence[Mapping[str, object]],
    metric: str,
    iterations: int = 2000,
    seed: int = 20261020,
) -> Dict[str, float]:
    grouped: Dict[str, Dict[str, List[float]]] = {}
    for row in rows:
        if metric not in row:
            continue
        source = str(row["source"])
        if source not in ("pdgm", "alptdg"):
            raise ValueError("paired stage rows must use pdgm/alptdg sources")
        group = grouped.setdefault(
            str(row["patient_group_id"]), {"pdgm": [], "alptdg": []}
        )
        group[source].append(float(row[metric]))
    if len(grouped) != 59 or any(not value["pdgm"] or not value["alptdg"] for value in grouped.values()):
        raise ValueError("paired stage bootstrap requires 59 groups with pre and post scans")
    differences = np.asarray(
        [
            np.mean(value["alptdg"]) - np.mean(value["pdgm"])
            for value in grouped.values()
        ],
        dtype=np.float64,
    )
    rng = np.random.RandomState(seed)
    samples = np.empty(int(iterations), dtype=np.float64)
    for index in range(int(iterations)):
        draw = rng.randint(0, len(differences), size=len(differences))
        samples[index] = float(differences[draw].mean())
    return {
        "patient_groups": 59,
        "iterations": int(iterations),
        "post_minus_pre_mean": float(differences.mean()),
        "ci95_low": float(np.percentile(samples, 2.5)),
        "ci95_high": float(np.percentile(samples, 97.5)),
    }


def clustered_validation_difference_bootstrap(
    current_rows: Sequence[Mapping[str, object]],
    baseline_rows: Sequence[Mapping[str, object]],
    metric: str,
    iterations: int = 2000,
    seed: int = 20261020,
) -> Dict[str, float]:
    baseline_by_case = {
        str(row.get("scan_id", row.get("case_id"))): row for row in baseline_rows
    }
    grouped: Dict[str, List[float]] = {}
    for row in current_rows:
        if metric not in row:
            continue
        case_id = str(row["case_id"])
        baseline = baseline_by_case.get(case_id)
        if baseline is None or metric not in baseline:
            raise ValueError("baseline validation is missing case metric: {0}".format(case_id))
        present_key = metric.replace("_dice", "_present")
        if present_key in row and not bool(row[present_key]):
            continue
        grouped.setdefault(str(row["patient_group_id"]), []).append(
            float(row[metric]) - float(baseline[metric])
        )
    if not grouped:
        raise ValueError("no patient groups are available for validation bootstrap")
    group_values = np.asarray(
        [np.mean(values) for values in grouped.values()], dtype=np.float64
    )
    rng = np.random.RandomState(seed)
    samples = np.empty(int(iterations), dtype=np.float64)
    for index in range(int(iterations)):
        draw = rng.randint(0, len(group_values), size=len(group_values))
        samples[index] = float(group_values[draw].mean())
    return {
        "patient_groups": int(len(group_values)),
        "iterations": int(iterations),
        "mean_difference": float(group_values.mean()),
        "ci95_low": float(np.percentile(samples, 2.5)),
        "ci95_high": float(np.percentile(samples, 97.5)),
    }


def validate_split_access(
    split: str,
    final_mode: bool,
    confirm_paired_test: bool,
) -> None:
    if split == "val":
        return
    if split != "paired_test":
        raise ValueError("split must be val or paired_test")
    if not final_mode:
        raise PermissionError("paired_test requires a frozen final checkpoint")
    if not confirm_paired_test:
        raise PermissionError("paired_test requires explicit --confirm-paired-test")


def _load_case(case: IndexedCase) -> Tuple[torch.Tensor, torch.Tensor]:
    with np.load(str(case.cache_path)) as archive:
        array = np.asarray(archive["data"])
    return (
        torch.from_numpy(np.asarray(array[:4], dtype=np.float32).copy()),
        torch.from_numpy(np.asarray(array[4], dtype=np.int64).copy()),
    )


def _evaluate_cases(
    model: ECMTED,
    cases: Sequence[IndexedCase],
    config: ECMTEDConfig,
    tta: bool,
) -> Dict[str, object]:
    rows = []
    for case in cases:
        image, labels = _load_case(case)
        probabilities = predict_sliding_window(
            model,
            image,
            patch_size=config.training.patch_size,
            overlap=config.evaluation.sliding_window_overlap,
            tta=tta,
        )
        metrics = compute_case_metrics(
            probabilities, labels, case.source, (1.0, 1.0, 1.0)
        )
        rows.append(
            {
                "case_id": case.scan_id,
                "patient_group_id": case.patient_group_id,
                "source": case.source,
                **metrics,
            }
        )
    return aggregate_validation(rows)


def evaluate_validation_checkpoint(
    model: ECMTED,
    cache_index: str,
    config: ECMTEDConfig,
    workers: int = 0,
    tta: bool = False,
) -> Dict[str, object]:
    del workers
    validate_approved_cache_index(Path(cache_index))
    validate_split_access("val", final_mode=False, confirm_paired_test=False)
    cases = load_index_cases(Path(cache_index), split="val")
    if len(cases) != 137:
        raise ValueError("validation split must contain 137 scans")
    report = _evaluate_cases(model, cases, config, tta=tta)
    report["tta"] = "8view" if tta else "none"
    report["cache_index_sha256"] = _sha256(Path(cache_index))
    return report


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verified_checkpoint_fingerprint(
    checkpoint_path: Path,
    cache_index: Path,
    config: ECMTEDConfig,
) -> str:
    from .trainer import protocol_code_hashes

    sidecar = Path(str(checkpoint_path) + ".sha256")
    if not sidecar.is_file() or sidecar.read_text(encoding="ascii").strip() != _sha256(checkpoint_path):
        raise ValueError("checkpoint SHA256 sidecar mismatch")
    try:
        payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(str(checkpoint_path), map_location="cpu")
    metadata = payload.get("protocol_metadata", {})
    if (
        int(payload.get("schema_version", -1)) != 1
        or metadata.get("protocol") != config.protocol_version
        or metadata.get("config") != asdict(config)
        or metadata.get("code_hashes") != protocol_code_hashes()
        or metadata.get("cache_hash") != _sha256(cache_index)
    ):
        raise ValueError("checkpoint protocol provenance mismatch")
    runtime = metadata.get("runtime_schedule", {})
    if (
        int(runtime.get("max_epochs", -1)) != config.training.max_epochs
        or int(runtime.get("train_steps", -1)) != config.training.steps_per_epoch
    ):
        raise ValueError("checkpoint is not from the formal training schedule")
    canonical_metadata = dict(metadata)
    fingerprint = canonical_metadata.pop("protocol_fingerprint", None)
    canonical = json.dumps(
        canonical_metadata, sort_keys=True, separators=(",", ":"), default=str
    )
    if fingerprint != hashlib.sha256(canonical.encode("utf-8")).hexdigest():
        raise ValueError("checkpoint protocol fingerprint mismatch")
    return str(fingerprint)


def _baseline_present_dice(baseline: Mapping[str, object], region: str) -> float:
    if "combined_present_dice" in baseline:
        return float(baseline["combined_present_dice"][region])
    return float(
        baseline["summaries"]["combined"]["regions"][region]["dice_mean_present"]
    )


def assess_final_validation(
    report: Mapping[str, object],
    baseline: Mapping[str, object],
    config: ECMTEDConfig,
) -> Dict[str, object]:
    selection = report.get("selection_metrics", {})
    if set(selection) != set(SELECTION_TERMS):
        raise ValueError("final acceptance requires the exact eleven selection metrics")
    primary = float(np.mean([float(selection[name]) for name in SELECTION_TERMS]))
    combined = report["combined_present_dice"]
    snfh_floor = _baseline_present_dice(baseline, "SNFH") - config.evaluation.easy_tissue_max_regression
    wt_floor = _baseline_present_dice(baseline, "WT") - config.evaluation.easy_tissue_max_regression
    checks = {
        "primary": primary >= config.evaluation.primary_acceptance,
        "NETC": float(combined["NETC"]) >= config.evaluation.netc_acceptance,
        "ET": float(combined["ET"]) >= config.evaluation.et_acceptance,
        "RC": float(combined["RC"]) >= config.evaluation.rc_acceptance,
        "SNFH_regression": float(combined["SNFH"]) >= snfh_floor,
        "WT_regression": float(combined["WT"]) >= wt_floor,
        "pdgm_false_rc": int(report["pdgm_false_rc_cases"]) == 0,
        "alptdg_absent_et_count": int(report["alptdg_absent_et_cases"]) == 30,
        "alptdg_false_et": int(report["alptdg_false_et_cases"]) == 0,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "primary": primary,
        "primary_target_reached": primary >= config.evaluation.primary_target,
        "easy_tissue_floors": {"SNFH": snfh_floor, "WT": wt_floor},
    }


def seal_final_protocol(
    checkpoint_path: Path,
    cache_index: Path,
    validation_report_path: Path,
    baseline_validation_path: Path,
    config: ECMTEDConfig,
) -> Dict[str, object]:
    checkpoint_path = Path(checkpoint_path).resolve()
    cache_index = Path(cache_index).resolve()
    validation_report_path = Path(validation_report_path).resolve()
    baseline_validation_path = Path(baseline_validation_path).resolve()
    report = json.loads(validation_report_path.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_validation_path.read_text(encoding="utf-8"))
    validate_approved_cache_index(cache_index)
    checkpoint_hash = _sha256(checkpoint_path)
    cache_hash = _sha256(cache_index)
    protocol_fingerprint = _verified_checkpoint_fingerprint(
        checkpoint_path, cache_index, config
    )
    baseline_hash = _sha256(baseline_validation_path)
    if baseline_hash != config.evaluation.approved_baseline_validation_sha256:
        raise ValueError("baseline validation report is not the approved frozen baseline")
    if baseline.get("split") != "val" or baseline.get("tta") != "8view":
        raise ValueError("approved baseline must be the 8-view validation result")
    if baseline.get("cache_index_sha256") != cache_hash:
        raise ValueError("baseline validation cache hash does not match final cache index")
    if int(report.get("num_cases", -1)) != 137:
        raise ValueError("final seal requires the complete 137-case validation report")
    if report.get("tta") != "8view":
        raise ValueError("final seal requires 8-view validation")
    if report.get("checkpoint_sha256") != checkpoint_hash:
        raise ValueError("validation checkpoint hash does not match final checkpoint")
    if report.get("cache_index_sha256") != cache_hash:
        raise ValueError("validation cache hash does not match final cache index")
    validation_cases = load_index_cases(cache_index, split="val")
    expected_case_ids = {case.scan_id for case in validation_cases}
    report_rows = report.get("cases", [])
    report_case_ids = {str(row.get("case_id")) for row in report_rows}
    if len(report_rows) != 137 or report_case_ids != expected_case_ids:
        raise ValueError("validation report cases do not match the frozen validation split")
    acceptance = assess_final_validation(report, baseline, config)
    if not acceptance["passed"]:
        failed = [name for name, passed in acceptance["checks"].items() if not passed]
        raise ValueError("final validation acceptance failed: {0}".format(", ".join(failed)))
    difference_bootstrap = {
        region: clustered_validation_difference_bootstrap(
            report["cases"], baseline["cases"], region + "_dice"
        )
        for region in ("NETC", "SNFH", "ET", "RC", "TC", "WT")
    }
    return {
        "schema_version": 1,
        "protocol": config.protocol_version,
        "protocol_fingerprint": protocol_fingerprint,
        "checkpoint_sha256": checkpoint_hash,
        "cache_index_sha256": cache_hash,
        "validation_report_sha256": _sha256(validation_report_path),
        "baseline_validation_sha256": baseline_hash,
        "inference": {
            "tta": "8view",
            "patch_size": list(config.training.patch_size),
            "overlap": config.evaluation.sliding_window_overlap,
            "class_order": ["BG", "NETC", "SNFH", "ET", "RC"],
            "connectedness": 26,
        },
        "evaluation_thresholds": asdict(config.evaluation),
        "acceptance": acceptance,
        "validation_difference_bootstrap": difference_bootstrap,
    }


def validate_frozen_manifest(
    manifest_path: Path,
    checkpoint_path: Path,
    cache_index: Path,
    config: ECMTEDConfig,
) -> Mapping[str, object]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    expected_inference = {
        "tta": "8view",
        "patch_size": list(config.training.patch_size),
        "overlap": config.evaluation.sliding_window_overlap,
        "class_order": ["BG", "NETC", "SNFH", "ET", "RC"],
        "connectedness": 26,
    }
    mismatches = []
    try:
        expected_fingerprint = _verified_checkpoint_fingerprint(
            Path(checkpoint_path), Path(cache_index), config
        )
    except ValueError:
        expected_fingerprint = None
    if manifest.get("protocol") != config.protocol_version:
        mismatches.append("protocol")
    if manifest.get("protocol_fingerprint") != expected_fingerprint:
        mismatches.append("protocol_fingerprint")
    if manifest.get("checkpoint_sha256") != _sha256(Path(checkpoint_path)):
        mismatches.append("checkpoint")
    if manifest.get("cache_index_sha256") != _sha256(Path(cache_index)):
        mismatches.append("cache_index")
    if manifest.get("inference") != expected_inference:
        mismatches.append("inference")
    if manifest.get("evaluation_thresholds") != asdict(config.evaluation):
        mismatches.append("evaluation_thresholds")
    if manifest.get("baseline_validation_sha256") != config.evaluation.approved_baseline_validation_sha256:
        mismatches.append("baseline_validation")
    if not bool(manifest.get("acceptance", {}).get("passed", False)):
        mismatches.append("acceptance")
    if mismatches:
        raise ValueError("frozen manifest mismatch: {0}".format(", ".join(mismatches)))
    return manifest


def evaluate_frozen_test_checkpoint(
    model: ECMTED,
    checkpoint_path: str,
    cache_index: str,
    config: ECMTEDConfig,
    confirm_paired_test: bool,
    frozen_manifest_path: str,
) -> Dict[str, object]:
    validate_approved_cache_index(Path(cache_index))
    validate_split_access(
        "paired_test", final_mode=True, confirm_paired_test=confirm_paired_test
    )
    manifest = validate_frozen_manifest(
        Path(frozen_manifest_path), Path(checkpoint_path), Path(cache_index), config
    )
    cases = load_index_cases(Path(cache_index), split="paired_test")
    if len(cases) != 180:
        raise ValueError("paired_test must contain 180 scans")
    report = _evaluate_cases(model, cases, config, tta=True)
    report["checkpoint_sha256"] = _sha256(Path(checkpoint_path))
    report["tta"] = "8view"
    report["frozen_manifest_sha256"] = _sha256(Path(frozen_manifest_path))
    report["paired_stage_differences"] = {
        region: paired_stage_difference_bootstrap(report["cases"], region + "_dice")
        for region in ("NETC", "SNFH", "ET", "TC", "WT")
    }
    report["frozen_inference"] = manifest["inference"]
    return report

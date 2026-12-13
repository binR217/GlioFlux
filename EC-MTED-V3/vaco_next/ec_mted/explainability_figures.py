"""Publication figures from frozen EC-MTED predictions and real diagnostics.

This module is deliberately separate from protocol-hashed training and evaluation
files.  It never changes predictions or selects cases from their visual appearance.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from vaco_next.pdgm_alptdg_training.dataset import IndexedCase, load_index_cases
from vaco_next.pdgm_alptdg_training.prediction_export import (
    load_valid_prediction,
    resolve_spatial_metadata,
    save_prediction_atomic,
)

from .__main__ import _load_model
from .config import ECMTEDConfig, autocast_dtype
from .diagnostics import INTERPRETATION_WARNING, export_case_diagnostics
from .evaluate import predict_sliding_window


CASE_SPECS = (
    {
        "scan_id": "alptdg_100136_time1",
        "slice_mode": "max_gt_rc",
        "reason": "post-treatment RC improvement",
    },
    {
        "scan_id": "pdgm_sub-0150",
        "slice_mode": "max_gt_wt",
        "reason": "paired pre-treatment scan",
    },
    {
        "scan_id": "alptdg_100093_time1",
        "slice_mode": "max_gt_wt",
        "reason": "paired post-treatment time1 and diagnostic representative",
    },
    {
        "scan_id": "alptdg_100093_time2",
        "slice_mode": "max_gt_wt",
        "reason": "paired post-treatment time2",
    },
    {
        "scan_id": "pdgm_sub-0174",
        "slice_mode": "max_false_rc",
        "reason": "honest false-RC failure case",
    },
)
REPRESENTATIVE_CASE = "alptdg_100093_time1"
CLASS_NAMES = ("BG", "NETC", "SNFH", "ET", "RC")
MODALITY_NAMES = ("FLAIR", "T1", "T1ce", "T2")
TISSUE_COLORS = ("#000000", "#e41a1c", "#ffd92f", "#2ca25f", "#377eb8")
ERROR_COLORS = ("#000000", "#2ca25f", "#e41a1c", "#377eb8", "#984ea3")


def select_axial_slice(target: np.ndarray, ec_prediction: np.ndarray, mode: str) -> int:
    target = np.asarray(target)
    prediction = np.asarray(ec_prediction)
    if target.ndim != 3 or prediction.shape != target.shape:
        raise ValueError("target and EC prediction must be matching 3-D arrays")
    if mode == "max_gt_rc":
        mask = target == 4
    elif mode == "max_gt_wt":
        mask = np.isin(target, (1, 2, 3))
    elif mode == "max_false_rc":
        mask = (prediction == 4) & (target != 4)
    else:
        raise ValueError("unknown slice mode: {0}".format(mode))
    areas = mask.sum(axis=(1, 2))
    if not bool(areas.any()):
        areas = (target > 0).sum(axis=(1, 2))
    return int(areas.argmax())


def classification_error_map(target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    target = np.asarray(target)
    prediction = np.asarray(prediction)
    if target.shape != prediction.shape:
        raise ValueError("target and prediction shapes must match")
    result = np.zeros(target.shape, dtype=np.uint8)
    result[(target > 0) & (prediction == target)] = 1
    result[(target == 0) & (prediction > 0)] = 2
    result[(target > 0) & (prediction == 0)] = 3
    result[(target > 0) & (prediction > 0) & (prediction != target)] = 4
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_cached(case: IndexedCase) -> np.ndarray:
    with np.load(str(case.cache_path)) as archive:
        data = np.asarray(archive["data"])
    if data.dtype != np.float32 or data.ndim != 4 or data.shape[0] != 5:
        raise ValueError("invalid cached array for {0}".format(case.scan_id))
    if not np.isfinite(data[:4]).all():
        raise ValueError("non-finite MRI in {0}".format(case.scan_id))
    return data


def _display_image(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    sample = values[np.isfinite(values) & (values != 0)]
    if sample.size == 0:
        return np.zeros_like(values)
    low, high = np.percentile(sample, (1.0, 99.0))
    if high <= low:
        return np.zeros_like(values)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def _oriented(values: np.ndarray) -> np.ndarray:
    return np.rot90(np.asarray(values))


def _overlay(ax, base: np.ndarray, labels: np.ndarray, label_cmap) -> None:
    ax.imshow(_oriented(_display_image(base)), cmap="gray", vmin=0, vmax=1)
    shown = _oriented(labels)
    ax.imshow(
        np.ma.masked_where(shown == 0, shown),
        cmap=label_cmap,
        vmin=0,
        vmax=4,
        alpha=0.62,
        interpolation="nearest",
    )


def _case_rows(path: Path) -> Dict[str, Mapping[str, object]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    result = {}
    for row in payload.get("cases", []):
        scan_id = str(row.get("case_id", row.get("scan_id", "")))
        if scan_id:
            result[scan_id] = row
    return result


def _metric_caption(ec_row: Mapping[str, object], baseline_row: Mapping[str, object]) -> str:
    entries = []
    for name in ("NETC", "SNFH", "ET", "RC", "WT"):
        key = name + "_dice"
        if key in ec_row and key in baseline_row:
            entries.append(
                "{0} {1:.2f}/{2:.2f}".format(
                    name, float(baseline_row[key]), float(ec_row[key])
                )
            )
    return "Baseline/EC: " + " | ".join(entries)


def _ensure_predictions(
    model,
    cases: Sequence[IndexedCase],
    arrays: Mapping[str, np.ndarray],
    cache_index: Path,
    output_dir: Path,
) -> Dict[str, np.ndarray]:
    config = ECMTEDConfig()
    predictions = {}
    destination = Path(output_dir) / "predictions"
    destination.mkdir(parents=True, exist_ok=True)
    for index, case in enumerate(cases, start=1):
        metadata = resolve_spatial_metadata(cache_index, case)
        path = destination / (case.scan_id + ".nii.gz")
        if path.is_file():
            prediction = load_valid_prediction(path, metadata)
            status = "reused"
        else:
            print(
                json.dumps(
                    {"event": "prediction_start", "completed": index - 1, "total": len(cases), "case_id": case.scan_id}
                ),
                flush=True,
            )
            probabilities = predict_sliding_window(
                model,
                torch.from_numpy(np.asarray(arrays[case.scan_id][:4], dtype=np.float32).copy()),
                patch_size=config.training.patch_size,
                overlap=config.evaluation.sliding_window_overlap,
                tta=True,
            )
            prediction = probabilities.argmax(dim=0).numpy().astype(np.uint8, copy=False)
            save_prediction_atomic(path, prediction, metadata)
            status = "generated"
        predictions[case.scan_id] = prediction
        print(
            json.dumps(
                {"event": "prediction_complete", "completed": index, "total": len(cases), "case_id": case.scan_id, "status": status}
            ),
            flush=True,
        )
    return predictions


def _render_figure1(
    cases: Sequence[IndexedCase],
    arrays: Mapping[str, np.ndarray],
    baseline: Mapping[str, np.ndarray],
    ec: Mapping[str, np.ndarray],
    ec_rows: Mapping[str, Mapping[str, object]],
    baseline_rows: Mapping[str, Mapping[str, object]],
    output_dir: Path,
) -> Tuple[Path, Path, Dict[str, int]]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    label_cmap = ListedColormap(TISSUE_COLORS)
    error_cmap = ListedColormap(ERROR_COLORS)
    figure, axes = plt.subplots(5, 7, figsize=(21, 15), constrained_layout=True)
    titles = ("FLAIR", "T1ce", "Ground truth", "Baseline", "EC-MTED", "Baseline error", "EC-MTED error")
    slices = {}
    specs = {item["scan_id"]: item for item in CASE_SPECS}
    for row_index, case in enumerate(cases):
        data = arrays[case.scan_id]
        target = np.asarray(data[4], dtype=np.uint8)
        spec = specs[case.scan_id]
        z_index = select_axial_slice(target, ec[case.scan_id], str(spec["slice_mode"]))
        slices[case.scan_id] = z_index
        flair = data[0, z_index]
        t1ce = data[2, z_index]
        gt = target[z_index]
        base = baseline[case.scan_id][z_index]
        current = ec[case.scan_id][z_index]
        axes[row_index, 0].imshow(_oriented(_display_image(flair)), cmap="gray", vmin=0, vmax=1)
        axes[row_index, 1].imshow(_oriented(_display_image(t1ce)), cmap="gray", vmin=0, vmax=1)
        _overlay(axes[row_index, 2], flair, gt, label_cmap)
        _overlay(axes[row_index, 3], flair, base, label_cmap)
        _overlay(axes[row_index, 4], flair, current, label_cmap)
        for column, prediction in ((5, base), (6, current)):
            axes[row_index, column].imshow(_oriented(_display_image(flair)), cmap="gray", vmin=0, vmax=1)
            errors = _oriented(classification_error_map(gt, prediction))
            axes[row_index, column].imshow(
                np.ma.masked_where(errors == 0, errors), cmap=error_cmap,
                vmin=0, vmax=4, alpha=0.72, interpolation="nearest",
            )
        for column, title in enumerate(titles):
            if row_index == 0:
                axes[row_index, column].set_title(title, fontsize=12)
            axes[row_index, column].axis("off")
        stage = "pre" if case.source == "pdgm" else "post"
        axes[row_index, 0].set_ylabel(
            "{0}\n{1}\nz={2}\n{3}".format(stage, case.scan_id, z_index, spec["reason"]),
            fontsize=9,
        )
        axes[row_index, 3].set_xlabel(
            _metric_caption(ec_rows[case.scan_id], baseline_rows[case.scan_id]),
            fontsize=7,
        )
    handles = [Patch(color=TISSUE_COLORS[index], label=CLASS_NAMES[index]) for index in range(1, 5)]
    handles.extend(Patch(color=ERROR_COLORS[index], label=name) for index, name in ((1, "TP"), (2, "FP"), (3, "FN"), (4, "wrong class")))
    figure.legend(handles=handles, loc="lower center", ncol=8, fontsize=9)
    figure.suptitle("Frozen paired-test comparison: Baseline vs EC-MTED epoch 800 (8-view TTA)", fontsize=15)
    png = Path(output_dir) / "figure1_segmentation_comparison.png"
    pdf = Path(output_dir) / "figure1_segmentation_comparison.pdf"
    figure.savefig(str(png), dpi=300, bbox_inches="tight")
    figure.savefig(str(pdf), bbox_inches="tight")
    plt.close(figure)
    return png, pdf, slices


def _center_patch(data: np.ndarray, size: Sequence[int]) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    foreground = np.argwhere(data[4] > 0)
    center = np.rint(foreground.mean(axis=0)).astype(np.int64) if foreground.size else np.asarray(data.shape[1:]) // 2
    starts = tuple(
        min(max(0, int(coordinate) - int(patch) // 2), max(0, int(spatial) - int(patch)))
        for coordinate, spatial, patch in zip(center, data.shape[1:], size)
    )
    slices = tuple(slice(start, min(start + int(patch), int(spatial))) for start, patch, spatial in zip(starts, size, data.shape[1:]))
    patch = np.asarray(data[(slice(None),) + slices])
    padding = [(0, 0)] + [(0, int(wanted) - int(actual)) for wanted, actual in zip(size, patch.shape[1:])]
    if any(after > 0 for _before, after in padding):
        patch = np.pad(patch, padding, mode="constant")
    return np.array(patch, copy=True), starts


def _resize_labels(probabilities: torch.Tensor, size: Sequence[int]) -> np.ndarray:
    value = F.interpolate(probabilities.float(), size=tuple(size), mode="trilinear", align_corners=False)
    return value.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)


def _change_map(before: torch.Tensor, after: torch.Tensor, size: Sequence[int]) -> np.ndarray:
    first = _resize_labels(before, size)
    second = _resize_labels(after, size)
    result = np.zeros(tuple(size), dtype=np.uint8)
    result[(first == 0) & (second > 0)] = 1
    result[(first > 0) & (second == 0)] = 2
    result[(first > 0) & (second > 0) & (first != second)] = 3
    return result


def _roi_matrix_mean(field: torch.Tensor, target: np.ndarray) -> np.ndarray:
    value = field.detach().float().cpu()[0].numpy()
    roi = torch.from_numpy((target > 0).astype(np.float32))[None, None]
    roi = F.interpolate(roi, size=value.shape[:3], mode="nearest")[0, 0].numpy() > 0
    selected = value[roi]
    return selected.mean(axis=0) if selected.size else value.reshape(-1, 5, 5).mean(axis=0)


def _diagnostic_output(model, data: np.ndarray, output_dir: Path):
    config = ECMTEDConfig()
    patch, starts = _center_patch(data, config.training.patch_size)
    image = torch.from_numpy(np.asarray(patch[:4], dtype=np.float32)).cuda()
    with torch.no_grad(), torch.autocast(
        device_type="cuda", dtype=autocast_dtype("cuda", config.training.amp_dtype), enabled=True
    ):
        output = model(image.unsqueeze(0), epoch=800, return_diagnostics=True)
    if len(output.states) != 7 or len(output.traces) != 6 or len(output.evidence) != 4:
        raise ValueError("diagnostics must contain seven states, six traces, and four scales")
    exported = export_case_diagnostics(
        output, REPRESENTATIVE_CASE, Path(output_dir) / "diagnostics", np.eye(4), save_dense_fields=False
    )
    return output, patch, starts, exported


def _render_figure2(
    output,
    patch: np.ndarray,
    starts: Sequence[int],
    baseline_full: np.ndarray,
    ec_full: np.ndarray,
    output_dir: Path,
) -> Tuple[Path, Path, int]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    shape = tuple(int(value) for value in patch.shape[1:])
    target = np.asarray(patch[4], dtype=np.uint8)
    z_index = int(np.isin(target, (1, 2, 3)).sum(axis=(1, 2)).argmax())
    slices = tuple(slice(int(start), int(start) + int(size)) for start, size in zip(starts, shape))
    baseline = np.asarray(baseline_full[slices], dtype=np.uint8)
    ec = np.asarray(ec_full[slices], dtype=np.uint8)
    if baseline.shape != shape or ec.shape != shape:
        raise ValueError("representative prediction patch does not match diagnostic patch")
    evidence = output.evidence[-1]
    support = torch.softmax(evidence.modality_logits.float(), dim=2)
    support = F.interpolate(support[0].reshape(1, 20, *support.shape[-3:]), size=shape, mode="trilinear", align_corners=False)[0].reshape(4, 5, *shape).detach().cpu().numpy()
    reliability = evidence.reliability.float()[0].mean(dim=1)
    reliability = F.interpolate(
        reliability.unsqueeze(0), size=shape, mode="trilinear", align_corners=False
    )[0].detach().cpu().numpy()
    states = [_resize_labels(state, shape) for state in output.states]
    changes = [_change_map(trace.before, trace.terminal, shape) for trace in output.traces]
    transition = np.mean([_roi_matrix_mean(trace.transition, target) for trace in output.traces], axis=0)
    net_exchange = np.mean([_roi_matrix_mean(trace.net_exchange, target) for trace in output.traces], axis=0)

    label_cmap = ListedColormap(TISSUE_COLORS)
    change_cmap = ListedColormap(("#000000", "#2ca25f", "#377eb8", "#984ea3"))
    figure = plt.figure(figsize=(22, 24), constrained_layout=True)
    grid = figure.add_gridspec(
        9, 28, height_ratios=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.05, 1.0, 1.35)
    )

    for modality in range(4):
        ax = figure.add_subplot(grid[0, modality * 7 : (modality + 1) * 7])
        ax.imshow(_oriented(_display_image(patch[modality, z_index])), cmap="gray")
        ax.set_title(MODALITY_NAMES[modality])
        ax.axis("off")

    evidence_axes = []
    for modality in range(4):
        for tissue_offset, tissue in enumerate(range(1, 5)):
            ax = figure.add_subplot(
                grid[1 + modality, tissue_offset * 7 : (tissue_offset + 1) * 7]
            )
            evidence_axes.append(ax)
            image = ax.imshow(_oriented(support[modality, tissue, z_index]), cmap="magma", vmin=0, vmax=1)
            if modality == 0:
                ax.set_title(CLASS_NAMES[tissue] + " support")
            if tissue_offset == 0:
                ax.set_ylabel(MODALITY_NAMES[modality])
            ax.set_xticks([]); ax.set_yticks([])
    figure.colorbar(image, ax=evidence_axes, fraction=0.008, pad=0.005, label="softmax tissue support")

    roi = target > 0
    for modality in range(4):
        ax = figure.add_subplot(grid[5, modality * 7 : (modality + 1) * 7])
        value = reliability[modality]
        mean_value = float(value[roi].mean()) if roi.any() else float(value.mean())
        ax.imshow(_oriented(value[z_index]), cmap="viridis", vmin=0, vmax=1)
        ax.set_title("{0} reliability | ROI mean={1:.3f}".format(MODALITY_NAMES[modality], mean_value), fontsize=9)
        ax.axis("off")

    for index, state in enumerate(states):
        ax = figure.add_subplot(grid[6, index * 4 : (index + 1) * 4])
        _overlay(ax, patch[0, z_index], state[z_index], label_cmap)
        ax.set_title("Initial" if index == 0 else "Evolution {0}".format(index), fontsize=9)
        ax.axis("off")

    for index, change in enumerate(changes):
        start = index * 4 + 2
        ax = figure.add_subplot(grid[7, start : start + 4])
        ax.imshow(_oriented(_display_image(patch[0, z_index])), cmap="gray")
        shown = _oriented(change[z_index])
        ax.imshow(np.ma.masked_where(shown == 0, shown), cmap=change_cmap, vmin=0, vmax=3, alpha=0.72, interpolation="nearest")
        ax.set_title("Step {0}: add/remove/reclass".format(index + 1), fontsize=8)
        ax.axis("off")

    summary_spans = ((0, 6), (6, 12), (12, 17), (17, 22), (22, 28))
    for column, (matrix, title) in enumerate(((transition, "ROI mean Markov transition"), (net_exchange, "ROI mean net exchange"))):
        start, stop = summary_spans[column]
        ax = figure.add_subplot(grid[8, start:stop])
        shown = ax.imshow(matrix, cmap="coolwarm" if column else "viridis")
        ax.set_xticks(range(5)); ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(5)); ax.set_yticklabels(CLASS_NAMES, fontsize=7)
        ax.set_title(title, fontsize=9)
        figure.colorbar(shown, ax=ax, fraction=0.046, pad=0.04)
    for column, (labels, title) in enumerate(((target, "Ground truth"), (baseline, "Baseline"), (ec, "EC-MTED")), start=2):
        start, stop = summary_spans[column]
        ax = figure.add_subplot(grid[8, start:stop])
        _overlay(ax, patch[0, z_index], labels[z_index], label_cmap)
        ax.set_title(title)
        ax.axis("off")

    handles = [Patch(color=TISSUE_COLORS[index], label=CLASS_NAMES[index]) for index in range(1, 5)]
    handles.extend((Patch(color="#2ca25f", label="added"), Patch(color="#377eb8", label="removed"), Patch(color="#984ea3", label="reclassified")))
    figure.legend(handles=handles, loc="lower center", ncol=7, fontsize=9)
    figure.suptitle(
        "EC-MTED computational evidence evolution — {0}\n{1}".format(REPRESENTATIVE_CASE, INTERPRETATION_WARNING),
        fontsize=14,
    )
    png = Path(output_dir) / "figure2_mechanistic_explainability.png"
    pdf = Path(output_dir) / "figure2_mechanistic_explainability.pdf"
    figure.savefig(str(png), dpi=300, bbox_inches="tight")
    figure.savefig(str(pdf), bbox_inches="tight")
    plt.close(figure)
    return png, pdf, z_index


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-index", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--baseline-prediction-dir", required=True)
    parser.add_argument("--ec-test-json", required=True)
    parser.add_argument("--baseline-test-json", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser


def main(argv=None) -> int:
    arguments = build_parser().parse_args(argv)
    cache_index = Path(arguments.cache_index).resolve()
    checkpoint = Path(arguments.checkpoint).resolve()
    baseline_prediction_dir = Path(arguments.baseline_prediction_dir).resolve()
    output_dir = Path(arguments.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_cases = {case.scan_id: case for case in load_index_cases(cache_index, split="paired_test")}
    case_ids = [str(spec["scan_id"]) for spec in CASE_SPECS]
    missing = [scan_id for scan_id in case_ids if scan_id not in all_cases]
    if missing:
        raise ValueError("locked paired-test cases missing: {0}".format(", ".join(missing)))
    cases = [all_cases[scan_id] for scan_id in case_ids]
    arrays = {case.scan_id: _load_cached(case) for case in cases}
    baseline = {}
    for case in cases:
        metadata = resolve_spatial_metadata(cache_index, case)
        path = baseline_prediction_dir / (case.scan_id + ".nii.gz")
        if not path.is_file():
            raise FileNotFoundError(str(path))
        baseline[case.scan_id] = load_valid_prediction(path, metadata)
        if baseline[case.scan_id].shape != arrays[case.scan_id].shape[1:]:
            raise ValueError("baseline/cache shape mismatch for {0}".format(case.scan_id))
    model = _load_model(str(checkpoint), str(cache_index))
    ec = _ensure_predictions(model, cases, arrays, cache_index, output_dir)
    ec_rows = _case_rows(Path(arguments.ec_test_json))
    baseline_rows = _case_rows(Path(arguments.baseline_test_json))
    for scan_id in case_ids:
        if scan_id not in ec_rows or scan_id not in baseline_rows:
            raise ValueError("test metrics missing locked case: {0}".format(scan_id))
    figure1_png, figure1_pdf, slice_indices = _render_figure1(
        cases, arrays, baseline, ec, ec_rows, baseline_rows, output_dir
    )
    output, patch, starts, diagnostics = _diagnostic_output(
        model, arrays[REPRESENTATIVE_CASE], output_dir
    )
    figure2_png, figure2_pdf, diagnostic_slice = _render_figure2(
        output, patch, starts, baseline[REPRESENTATIVE_CASE], ec[REPRESENTATIVE_CASE], output_dir
    )
    manifest = {
        "schema_version": 1,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "cache_index": str(cache_index),
        "cache_index_sha256": _sha256(cache_index),
        "inference": {"tta": "8view", "patch_size": [128, 128, 128], "overlap": 0.5},
        "cases": [dict(spec, axial_slice=slice_indices[spec["scan_id"]]) for spec in CASE_SPECS],
        "representative": {
            "scan_id": REPRESENTATIVE_CASE,
            "diagnostic_patch_start_zyx": list(starts),
            "diagnostic_patch_slice_z": diagnostic_slice,
        },
        "interpretation_warning": INTERPRETATION_WARNING,
        "artifacts": {
            "figure1_png": str(figure1_png), "figure1_pdf": str(figure1_pdf),
            "figure2_png": str(figure2_png), "figure2_pdf": str(figure2_pdf),
            "diagnostics_npz": str(diagnostics),
        },
    }
    manifest_path = output_dir / "figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"event": "complete", "output_dir": str(output_dir), "manifest": str(manifest_path)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

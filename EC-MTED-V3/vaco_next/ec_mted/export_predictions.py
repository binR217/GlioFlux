"""Resumable export of the frozen EC-MTED paired-test predictions."""

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence

import numpy as np
import torch

from vaco_next.pdgm_alptdg_training.dataset import load_index_cases
from vaco_next.pdgm_alptdg_training.prediction_export import (
    load_completed_manifest,
    load_valid_prediction,
    manifest_provenance,
    resolve_spatial_metadata,
    save_prediction_atomic,
    write_completed_manifest_atomic,
)

from .__main__ import _load_model, _write_json_atomic
from .config import ECMTEDConfig
from .data import validate_approved_cache_index
from .evaluate import (
    _load_case,
    _sha256,
    compute_case_metrics,
    predict_sliding_window,
)


@dataclass(frozen=True)
class ExportContext:
    checkpoint: Path
    cache_index: Path
    expected_metrics: Path
    checkpoint_sha256: str
    cache_index_sha256: str
    expected_metrics_sha256: str
    expected_rows: Mapping[str, Mapping[str, object]]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vaco_next.ec_mted.export_predictions"
    )
    parser.add_argument("--cache-index", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--expected-metrics", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--confirm-paired-test-export", action="store_true", required=True
    )
    return parser


def _read_json_mapping(path: Path) -> Mapping[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("invalid JSON file: {0}".format(path)) from error
    if not isinstance(payload, Mapping):
        raise ValueError("JSON root must be an object: {0}".format(path))
    return payload


def load_export_context(
    checkpoint: Path, cache_index: Path, expected_metrics: Path
) -> ExportContext:
    checkpoint = Path(checkpoint).resolve()
    cache_index = Path(cache_index).resolve()
    expected_metrics = Path(expected_metrics).resolve()
    for name, path in (
        ("checkpoint", checkpoint),
        ("cache index", cache_index),
        ("expected metrics", expected_metrics),
    ):
        if not path.is_file():
            raise FileNotFoundError("{0}: {1}".format(name, path))

    checkpoint_hash = _sha256(checkpoint)
    cache_hash = _sha256(cache_index)
    payload = _read_json_mapping(expected_metrics)
    if int(payload.get("num_cases", -1)) != 180:
        raise ValueError("expected metrics must contain num_cases=180")
    if payload.get("tta") != "8view":
        raise ValueError("expected metrics must use tta=8view")
    if payload.get("checkpoint_sha256") != checkpoint_hash:
        raise ValueError("checkpoint SHA256 does not match expected metrics")
    if payload.get("cache_index_sha256") != cache_hash:
        raise ValueError("cache-index SHA256 does not match expected metrics")

    rows = payload.get("cases")
    if not isinstance(rows, list) or len(rows) != 180:
        raise ValueError("expected metrics must contain exactly 180 case rows")
    expected_rows = {}
    for row in rows:
        if not isinstance(row, Mapping) or not row.get("case_id"):
            raise ValueError("expected metrics contains an invalid case row")
        case_id = str(row["case_id"])
        if case_id in expected_rows:
            raise ValueError("duplicate case_id in expected metrics: {0}".format(case_id))
        expected_rows[case_id] = row

    return ExportContext(
        checkpoint=checkpoint,
        cache_index=cache_index,
        expected_metrics=expected_metrics,
        checkpoint_sha256=checkpoint_hash,
        cache_index_sha256=cache_hash,
        expected_metrics_sha256=_sha256(expected_metrics),
        expected_rows=expected_rows,
    )


def _print_progress(event: Mapping[str, object]) -> None:
    print(json.dumps(dict(event), sort_keys=True, default=str), flush=True)


def _validate_cases(cases: Sequence[object]) -> None:
    if len(cases) != 180:
        raise ValueError("paired_test must contain exactly 180 scans")
    scan_ids = [str(case.scan_id) for case in cases]
    if len(scan_ids) != len(set(scan_ids)):
        raise ValueError("paired_test contains duplicate scan IDs")
    if any(getattr(case, "split", None) != "paired_test" for case in cases):
        raise ValueError("prediction export accepts only paired_test cases")


def export_prediction_set(
    model,
    cases: Sequence[object],
    config,
    context: ExportContext,
    output_dir: Path,
    emit: Callable[[Mapping[str, object]], None] = _print_progress,
    clock: Callable[[], float] = time.perf_counter,
) -> Mapping[str, object]:
    _validate_cases(cases)
    cases = tuple(sorted(cases, key=lambda item: str(item.scan_id)))
    output_dir = Path(output_dir).resolve()
    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "prediction_export_manifest.json"
    provenance: Dict[str, object] = manifest_provenance(
        context.checkpoint_sha256, context.cache_index_sha256, "8view"
    )
    provenance.update(
        {
            "expected_metrics_sha256": context.expected_metrics_sha256,
            "split": "paired_test",
            "expected_count": 180,
            "case_ids": [str(case.scan_id) for case in cases],
        }
    )
    completed = set(load_completed_manifest(manifest_path, provenance))
    expected_ids = set(provenance["case_ids"])
    completed.intersection_update(expected_ids)
    started = clock()
    generated = 0
    reused = 0

    for index, case in enumerate(cases, 1):
        case_started = clock()
        metadata = resolve_spatial_metadata(context.cache_index, case)
        path = prediction_dir / (str(case.scan_id) + ".nii.gz")
        prediction = None
        if str(case.scan_id) in completed and path.is_file():
            try:
                prediction = load_valid_prediction(path, metadata)
            except (OSError, ValueError):
                completed.discard(str(case.scan_id))

        if prediction is None:
            image, _ = _load_case(case)
            probabilities = predict_sliding_window(
                model,
                image,
                patch_size=config.training.patch_size,
                overlap=config.evaluation.sliding_window_overlap,
                tta=True,
            )
            prediction = probabilities.argmax(dim=0).numpy().astype(
                np.uint8, copy=False
            )
            save_prediction_atomic(path, prediction, metadata)
            load_valid_prediction(path, metadata)
            status = "generated"
            generated += 1
        else:
            status = "reused"
            reused += 1

        completed.add(str(case.scan_id))
        write_completed_manifest_atomic(manifest_path, provenance, completed)
        finished = clock()
        elapsed = finished - started
        emit(
            {
                "event": "prediction_export_progress",
                "completed": index,
                "total": len(cases),
                "case_id": str(case.scan_id),
                "status": status,
                "case_seconds": finished - case_started,
                "elapsed_seconds": elapsed,
                "estimated_seconds_remaining": (
                    elapsed / float(index) * float(len(cases) - index)
                ),
            }
        )

    return {
        "completed": len(completed),
        "generated": generated,
        "reused": reused,
        "elapsed_seconds": clock() - started,
        "manifest": str(manifest_path),
        "prediction_dir": str(prediction_dir),
    }


def compare_metric_rows(
    observed: Mapping[str, object], expected: Mapping[str, object]
) -> Sequence[Mapping[str, object]]:
    mismatches = []
    metric_keys = sorted(
        key
        for key in expected
        if key not in ("case_id", "patient_group_id", "source")
    )
    for key in metric_keys:
        if key not in observed:
            mismatches.append(
                {"metric": key, "reason": "missing", "expected": expected[key]}
            )
            continue
        expected_value = expected[key]
        observed_value = observed[key]
        if isinstance(expected_value, (bool, int)) and not isinstance(
            expected_value, float
        ):
            equal = observed_value == expected_value
        elif isinstance(expected_value, (int, float)) and isinstance(
            observed_value, (int, float)
        ):
            expected_float = float(expected_value)
            observed_float = float(observed_value)
            if math.isnan(expected_float) or math.isnan(observed_float):
                equal = False
            elif math.isinf(expected_float) or math.isinf(observed_float):
                equal = expected_float == observed_float
            else:
                absolute_tolerance = 1e-6 if key.endswith("_hd95") else 1e-9
                equal = math.isclose(
                    observed_float,
                    expected_float,
                    rel_tol=1e-9,
                    abs_tol=absolute_tolerance,
                )
        else:
            equal = observed_value == expected_value
        if not equal:
            mismatches.append(
                {
                    "metric": key,
                    "reason": "different",
                    "expected": expected_value,
                    "observed": observed_value,
                }
            )
    return tuple(mismatches)


def verify_exported_predictions(
    cases: Sequence[object], context: ExportContext, output_dir: Path
) -> Mapping[str, object]:
    _validate_cases(cases)
    cases = tuple(sorted(cases, key=lambda item: str(item.scan_id)))
    output_dir = Path(output_dir).resolve()
    prediction_dir = output_dir / "predictions"
    expected_ids = {str(case.scan_id) for case in cases}
    observed_ids = (
        {
            path.name[:-7]
            for path in prediction_dir.glob("*.nii.gz")
            if path.is_file()
        }
        if prediction_dir.is_dir()
        else set()
    )
    missing = sorted(expected_ids - observed_ids)
    extra = sorted(observed_ids - expected_ids)
    reference_ids = set(context.expected_rows)
    reference_missing = sorted(expected_ids - reference_ids)
    reference_extra = sorted(reference_ids - expected_ids)
    invalid_files = []
    metadata_mismatches = []
    metric_mismatches = []
    verified = 0

    for case in cases:
        case_id = str(case.scan_id)
        if case_id not in observed_ids or case_id not in context.expected_rows:
            continue
        expected_row = context.expected_rows[case_id]
        for key, observed_value in (
            ("case_id", case_id),
            ("patient_group_id", str(case.patient_group_id)),
            ("source", str(case.source)),
        ):
            if str(expected_row.get(key)) != observed_value:
                metadata_mismatches.append(
                    {
                        "case_id": case_id,
                        "field": key,
                        "expected": expected_row.get(key),
                        "observed": observed_value,
                    }
                )
        try:
            metadata = resolve_spatial_metadata(context.cache_index, case)
            prediction = load_valid_prediction(
                prediction_dir / (case_id + ".nii.gz"), metadata
            )
            _, labels = _load_case(case)
            metrics = compute_case_metrics(
                torch.from_numpy(prediction.astype(np.int64, copy=False)),
                labels,
                str(case.source),
                (1.0, 1.0, 1.0),
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            invalid_files.append({"case_id": case_id, "error": str(error)})
            continue
        for mismatch in compare_metric_rows(metrics, expected_row):
            metric_mismatches.append({"case_id": case_id, **dict(mismatch)})
        verified += 1

    passed = not any(
        (
            missing,
            extra,
            reference_missing,
            reference_extra,
            invalid_files,
            metadata_mismatches,
            metric_mismatches,
        )
    ) and verified == 180
    result = {
        "schema_version": 1,
        "passed": passed,
        "expected_count": 180,
        "observed_count": len(observed_ids),
        "verified_count": verified,
        "checkpoint_sha256": context.checkpoint_sha256,
        "cache_index_sha256": context.cache_index_sha256,
        "expected_metrics_sha256": context.expected_metrics_sha256,
        "tta": "8view",
        "missing_scan_ids": missing,
        "extra_scan_ids": extra,
        "reference_missing_scan_ids": reference_missing,
        "reference_extra_scan_ids": reference_extra,
        "invalid_files": invalid_files,
        "metadata_mismatches": metadata_mismatches,
        "metric_mismatches": metric_mismatches,
    }
    _write_json_atomic(
        str(output_dir / "prediction_export_verification.json"), result
    )
    return result


def _validate_reference_cases(
    cases: Sequence[object], context: ExportContext
) -> None:
    _validate_cases(cases)
    case_by_id = {str(case.scan_id): case for case in cases}
    if set(case_by_id) != set(context.expected_rows):
        missing = sorted(set(case_by_id) - set(context.expected_rows))
        extra = sorted(set(context.expected_rows) - set(case_by_id))
        raise ValueError(
            "expected metrics case IDs do not match paired_test: missing={0}, extra={1}".format(
                missing, extra
            )
        )
    for case_id, case in case_by_id.items():
        row = context.expected_rows[case_id]
        if str(row.get("case_id")) != case_id:
            raise ValueError("reference case_id mismatch: {0}".format(case_id))
        if str(row.get("patient_group_id")) != str(case.patient_group_id):
            raise ValueError("reference patient_group_id mismatch: {0}".format(case_id))
        if str(row.get("source")) != str(case.source):
            raise ValueError("reference source mismatch: {0}".format(case_id))


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.workers < 0:
        raise ValueError("workers must be non-negative")
    context = load_export_context(
        Path(arguments.checkpoint),
        Path(arguments.cache_index),
        Path(arguments.expected_metrics),
    )
    validate_approved_cache_index(context.cache_index)
    cases = load_index_cases(context.cache_index, split="paired_test")
    _validate_reference_cases(cases, context)
    model = _load_model(str(context.checkpoint), str(context.cache_index))
    output_dir = Path(arguments.output_dir).resolve()
    export_result = export_prediction_set(
        model=model,
        cases=cases,
        config=ECMTEDConfig(),
        context=context,
        output_dir=output_dir,
    )
    verification = verify_exported_predictions(cases, context, output_dir)
    summary = {
        **dict(export_result),
        "schema_version": 1,
        "passed": bool(verification.get("passed", False)),
        "verified_count": int(verification.get("verified_count", 0)),
        "checkpoint_sha256": context.checkpoint_sha256,
        "cache_index_sha256": context.cache_index_sha256,
        "expected_metrics_sha256": context.expected_metrics_sha256,
        "tta": "8view",
        "expected": 180,
        "verification": str(
            output_dir / "prediction_export_verification.json"
        ),
    }
    _write_json_atomic(
        str(output_dir / "prediction_export_summary.json"), summary
    )
    print(json.dumps(summary, sort_keys=True, default=str), flush=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

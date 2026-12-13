"""Explicitly non-final EC-MTED evaluation on the fixed paired test split."""

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

from vaco_next.pdgm_alptdg_training.dataset import load_index_cases

from .__main__ import _load_model, _write_json_atomic
from .config import ECMTEDConfig
from .data import validate_approved_cache_index
from .evaluate import (
    _load_case,
    _sha256,
    aggregate_validation,
    compute_case_metrics,
    predict_sliding_window,
)
from .model import ECMTED


EXPLORATORY_WARNING = (
    "Exploratory paired-test result; do not use for model selection or final reporting."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vaco_next.ec_mted.exploratory_test"
    )
    parser.add_argument("--cache-index", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--confirm-exploratory-paired-test", action="store_true", required=True
    )
    return parser


def _print_progress(event: Dict[str, object]) -> None:
    print(json.dumps(event, sort_keys=True, default=str), flush=True)


def evaluate_cases_with_progress(
    model: ECMTED,
    cases: Sequence[object],
    config: ECMTEDConfig,
    tta: bool,
    emit: Callable[[Dict[str, object]], None] = _print_progress,
    clock: Callable[[], float] = time.perf_counter,
) -> Dict[str, object]:
    rows = []
    total = len(cases)
    started = clock()
    for index, case in enumerate(cases, 1):
        case_started = clock()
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
        completed_at = clock()
        elapsed = completed_at - started
        emit(
            {
                "event": "exploratory_test_progress",
                "completed": index,
                "total": total,
                "case_id": case.scan_id,
                "source": case.source,
                "case_seconds": completed_at - case_started,
                "elapsed_seconds": elapsed,
                "estimated_remaining_seconds": (
                    elapsed / float(index) * float(total - index)
                ),
            }
        )
    return aggregate_validation(rows)


def evaluate_exploratory_checkpoint(
    model: ECMTED,
    checkpoint_path: Path,
    cache_index: Path,
    config: ECMTEDConfig,
    confirmed: bool,
) -> Dict[str, object]:
    if not confirmed:
        raise PermissionError(
            "exploratory paired_test requires explicit "
            "--confirm-exploratory-paired-test"
        )
    validate_approved_cache_index(cache_index)
    cases = load_index_cases(cache_index, split="paired_test")
    if len(cases) != 180:
        raise ValueError("paired_test must contain 180 scans")
    report = evaluate_cases_with_progress(model, cases, config, tta=True)
    report.update(
        {
            "evaluation_status": "exploratory",
            "exploratory": True,
            "warning": EXPLORATORY_WARNING,
            "checkpoint_sha256": _sha256(checkpoint_path),
            "cache_index_sha256": _sha256(cache_index),
            "tta": "8view",
        }
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = build_parser().parse_args(argv)
    checkpoint = Path(arguments.checkpoint).resolve()
    cache_index = Path(arguments.cache_index).resolve()
    model = _load_model(str(checkpoint), str(cache_index))
    report = evaluate_exploratory_checkpoint(
        model=model,
        checkpoint_path=checkpoint,
        cache_index=cache_index,
        config=ECMTEDConfig(),
        confirmed=arguments.confirm_exploratory_paired_test,
    )
    _write_json_atomic(arguments.output, report)
    print(json.dumps(report, sort_keys=True, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

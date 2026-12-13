"""Command-line interface for EC-MTED training and evaluation."""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Optional, Sequence

import torch

from vaco_next.pdgm_alptdg_training.dataset import load_index_cases

from .config import ECMTEDConfig
from .data import _extract_patch
from .diagnostics import export_case_diagnostics
from .engineering import run_engineering_gate
from .evaluate import (
    evaluate_frozen_test_checkpoint,
    evaluate_validation_checkpoint,
    predict_sliding_window,
    seal_final_protocol,
)
from .model import ECMTED
from .regions import CLASS_NAMES
from .trainer import _file_sha256, protocol_code_hashes, run_training


def _add_common_checkpoint_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cache-index", required=True)
    parser.add_argument("--checkpoint", required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m vaco_next.ec_mted")
    commands = parser.add_subparsers(dest="command", required=True)

    gate = commands.add_parser("engineering-gate")
    gate.add_argument("--cache-index", required=True)
    gate.add_argument("--output-dir", required=True)
    gate.add_argument("--workers", type=int, default=0)
    gate.add_argument("--warmup-steps", type=int, default=5)
    gate.add_argument("--measure-steps", type=int, default=20)

    train = commands.add_parser("train")
    train.add_argument("--cache-index", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--max-epochs", type=int, default=1000)
    train.add_argument("--train-steps", type=int, default=250)
    train.add_argument("--workers", type=int, default=2)
    train.add_argument("--resume")
    train.add_argument("--confirm-full-training", action="store_true", required=True)

    validate = commands.add_parser("validate")
    _add_common_checkpoint_arguments(validate)
    validate.add_argument("--output", required=True)
    validate.add_argument("--workers", type=int, default=0)
    validate.add_argument("--tta", choices=("none", "8view"), default="none")

    seal = commands.add_parser("seal-final")
    _add_common_checkpoint_arguments(seal)
    seal.add_argument("--validation-report", required=True)
    seal.add_argument("--baseline-validation", required=True)
    seal.add_argument("--output", required=True)

    test = commands.add_parser("evaluate-test")
    _add_common_checkpoint_arguments(test)
    test.add_argument("--output", required=True)
    test.add_argument("--frozen-manifest", required=True)
    test.add_argument("--confirm-paired-test", action="store_true", required=True)

    diagnose = commands.add_parser("diagnose")
    _add_common_checkpoint_arguments(diagnose)
    diagnose.add_argument("--case-id", required=True)
    diagnose.add_argument("--output-dir", required=True)
    diagnose.add_argument("--dense-fields", action="store_true")
    return parser


def _load_verified_checkpoint_payload(
    checkpoint_path: Path,
    config: ECMTEDConfig,
    cache_index: Optional[Path] = None,
) -> Mapping[str, object]:
    checkpoint_path = Path(checkpoint_path).resolve()
    sidecar = Path(str(checkpoint_path) + ".sha256")
    if not sidecar.is_file():
        raise ValueError("checkpoint SHA256 sidecar is missing")
    expected_hash = sidecar.read_text(encoding="ascii").strip()
    if len(expected_hash) != 64 or _file_sha256(checkpoint_path) != expected_hash:
        raise ValueError("checkpoint SHA256 mismatch")
    try:
        payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(str(checkpoint_path), map_location="cpu")
    if int(payload.get("schema_version", -1)) != 1:
        raise ValueError("unsupported EC-MTED checkpoint schema")
    metadata = payload.get("protocol_metadata", {})
    expected = {
        "protocol": config.protocol_version,
        "config": asdict(config),
        "class_order": CLASS_NAMES,
        "region_order": ("AF", "WT", "RC", "TC"),
        "code_hashes": protocol_code_hashes(),
    }
    mismatches = [name for name, value in expected.items() if metadata.get(name) != value]
    if mismatches:
        raise ValueError(
            "inference checkpoint protocol mismatch: {0}".format(", ".join(mismatches))
        )
    if cache_index is not None and metadata.get("cache_hash") != _file_sha256(
        Path(cache_index).resolve()
    ):
        raise ValueError("inference checkpoint cache hash mismatch")
    fingerprint = metadata.get("protocol_fingerprint")
    canonical_metadata = dict(metadata)
    canonical_metadata.pop("protocol_fingerprint", None)
    canonical = json.dumps(
        canonical_metadata, sort_keys=True, separators=(",", ":"), default=str
    )
    expected_fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if fingerprint != expected_fingerprint:
        raise ValueError("inference checkpoint protocol fingerprint mismatch")
    runtime = metadata.get("runtime_schedule", {})
    if (
        int(runtime.get("max_epochs", -1)) != config.training.max_epochs
        or int(runtime.get("train_steps", -1)) != config.training.steps_per_epoch
    ):
        raise ValueError("inference checkpoint is not from the formal training schedule")
    if "model" not in payload:
        raise ValueError("checkpoint is missing model state")
    return payload


def _load_model(checkpoint_path: str, cache_index: str) -> ECMTED:
    if not torch.cuda.is_available():
        raise RuntimeError("EC-MTED inference requires CUDA")
    config = ECMTEDConfig()
    checkpoint = _load_verified_checkpoint_payload(
        Path(checkpoint_path), config, Path(cache_index)
    )
    model = ECMTED(config).cuda()
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()


def _write_json_atomic(path: str, payload: Mapping[str, object]) -> None:
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, indent=2, sort_keys=True, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(target))
    finally:
        if temporary.exists():
            temporary.unlink()


def _diagnose(arguments) -> Mapping[str, object]:
    numpy = __import__("numpy")
    config = ECMTEDConfig()
    model = _load_model(arguments.checkpoint, arguments.cache_index)
    cases = load_index_cases(Path(arguments.cache_index), split="val")
    selected = [case for case in cases if case.scan_id == arguments.case_id]
    if len(selected) != 1:
        raise ValueError("diagnose accepts exactly one validation case ID")
    case = selected[0]
    with numpy.load(str(case.cache_path)) as archive:
        array = archive["data"]
    foreground = numpy.argwhere(array[4] > 0)
    center = (
        numpy.rint(foreground.mean(axis=0)).astype(numpy.int64)
        if foreground.size
        else numpy.asarray(array.shape[1:]) // 2
    )
    patch = _extract_patch(
        array,
        config.training.patch_size,
        center,
        numpy.random.RandomState(20261020),
    )
    image = torch.from_numpy(patch[:4]).cuda()
    with torch.no_grad():
        output = model(
            image.unsqueeze(0),
            epoch=1000,
            return_diagnostics=True,
        )
    exported = export_case_diagnostics(
        output,
        case.scan_id,
        Path(arguments.output_dir),
        affine=numpy.eye(4),
        save_dense_fields=arguments.dense_fields,
    )
    return {
        "output": str(exported.resolve()),
        "case_id": case.scan_id,
        "diagnostic_patch_center": center.tolist(),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.command == "engineering-gate":
        result = run_engineering_gate(
            arguments.cache_index,
            arguments.output_dir,
            arguments.workers,
            arguments.warmup_steps,
            arguments.measure_steps,
        )
    elif arguments.command == "train":
        result = run_training(
            arguments.cache_index,
            arguments.output_dir,
            arguments.workers,
            resume=arguments.resume,
            confirm_full_training=arguments.confirm_full_training,
            max_epochs=arguments.max_epochs,
            train_steps=arguments.train_steps,
        )
    elif arguments.command == "validate":
        model = _load_model(arguments.checkpoint, arguments.cache_index)
        result = evaluate_validation_checkpoint(
            model,
            arguments.cache_index,
            ECMTEDConfig(),
            workers=arguments.workers,
            tta=arguments.tta == "8view",
        )
        from .evaluate import _sha256

        result["checkpoint_sha256"] = _sha256(Path(arguments.checkpoint))
        _write_json_atomic(arguments.output, result)
    elif arguments.command == "seal-final":
        _load_verified_checkpoint_payload(
            Path(arguments.checkpoint), ECMTEDConfig(), Path(arguments.cache_index)
        )
        result = seal_final_protocol(
            Path(arguments.checkpoint),
            Path(arguments.cache_index),
            Path(arguments.validation_report),
            Path(arguments.baseline_validation),
            ECMTEDConfig(),
        )
        _write_json_atomic(arguments.output, result)
    elif arguments.command == "evaluate-test":
        model = _load_model(arguments.checkpoint, arguments.cache_index)
        result = evaluate_frozen_test_checkpoint(
            model,
            arguments.checkpoint,
            arguments.cache_index,
            ECMTEDConfig(),
            confirm_paired_test=arguments.confirm_paired_test,
            frozen_manifest_path=arguments.frozen_manifest,
        )
        _write_json_atomic(arguments.output, result)
    elif arguments.command == "diagnose":
        result = _diagnose(arguments)
    else:
        raise ValueError("unsupported command")
    print(json.dumps(result, sort_keys=True, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

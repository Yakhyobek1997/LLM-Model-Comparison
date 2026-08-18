"""Regenerate improved plots and JSON reports from existing result JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from model_analysis.config import MODEL_NAMES
from model_analysis.logging_utils import LOG_LEVELS, configure_logging
from model_analysis.metrics import MatrixMap
from model_analysis.reporting import (
    save_between_model_result,
    save_within_model_result,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Regenerate report images without loading the language models."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory containing existing JSON results.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for regenerated reports.",
    )
    parser.add_argument("--dpi", type=int, default=240, help="Output image DPI.")
    parser.add_argument(
        "--log-level",
        choices=LOG_LEVELS,
        default="INFO",
        help="Logging verbosity.",
    )
    return parser


def _load_payload(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if payload.get("schema_version") != 3:
        raise ValueError(
            f"{path} uses unsupported schema version "
            f"{payload.get('schema_version')!r}; expected 3."
        )
    if payload.get("comparison_type") not in {"between_models", "within_model"}:
        raise ValueError(f"{path} has an invalid comparison_type.")
    return payload


def _matrix_map(payload: dict[str, Any]) -> MatrixMap:
    raw_matrices = payload.get("matrices")
    if not raw_matrices:
        raise ValueError("The JSON file does not contain matrices.")
    return {
        name: torch.tensor(values, dtype=torch.float32)
        for name, values in raw_matrices.items()
    }


def _metric_name(payload: dict[str, Any]) -> str:
    metric = payload["metric"]
    if not isinstance(metric, str):
        raise ValueError("The metric field must be a string.")
    return metric


def _between_layers(payload: dict[str, Any]) -> tuple[int, int, int]:
    return tuple(
        int(payload["layers_by_model"][name]) for name in MODEL_NAMES
    )


def _source_files(source_dir: Path) -> tuple[list[Path], list[Path]]:
    between_files = list(source_dir.glob("between_models/*/*.json"))
    within_files = list(source_dir.glob("within_model/*/*.json"))
    return sorted(set(between_files)), sorted(set(within_files))


def regenerate_between_report(
    source_path: Path,
    output_dir: Path,
    dpi: int,
) -> tuple[Path, Path]:
    payload = _load_payload(source_path)
    if payload["comparison_type"] != "between_models":
        raise ValueError(f"{source_path} is not a between-model report.")
    metric = _metric_name(payload)
    matrices = _matrix_map(payload)
    parameters = tuple(payload["parameters"])
    return save_between_model_result(
        matrices=matrices,
        output_dir=output_dir / "between_models" / metric,
        layer_indices=_between_layers(payload),
        parameters=parameters,
        metric=metric,
        dpi=dpi,
        data_origin=payload["report_info"]["data_origin"],
        generation_mode="regenerated_from_json",
    )


def regenerate_within_report(
    source_path: Path,
    output_dir: Path,
    dpi: int,
) -> tuple[Path, Path]:
    payload = _load_payload(source_path)
    if payload["comparison_type"] != "within_model":
        raise ValueError(f"{source_path} is not a within-model report.")
    metric = _metric_name(payload)
    matrices = _matrix_map(payload)
    parameters = tuple(payload["parameters"])
    return save_within_model_result(
        matrices=matrices,
        output_dir=output_dir / "within_model" / metric,
        model_name=payload["model"],
        layer_indices=tuple(int(layer) for layer in payload["layers"]),
        parameters=parameters,
        metric=metric,
        dpi=dpi,
        data_origin=payload["report_info"]["data_origin"],
        generation_mode="regenerated_from_json",
    )


def main() -> int:
    args = build_parser().parse_args()
    log_file = args.output_dir / "logs" / "report_regeneration.log"
    logger = configure_logging(args.log_level, log_file)
    between_files, within_files = _source_files(args.source_dir)

    if not between_files and not within_files:
        logger.error("No JSON result files found under %s", args.source_dir)
        return 1

    logger.info(
        "Regenerating %d between-model and %d within-model reports",
        len(between_files),
        len(within_files),
    )
    try:
        for source_path in between_files:
            png_path, json_path = regenerate_between_report(
                source_path, args.output_dir, args.dpi
            )
            logger.debug("Generated %s and %s", png_path, json_path)

        for source_path in within_files:
            png_path, json_path = regenerate_within_report(
                source_path, args.output_dir, args.dpi
            )
            logger.debug("Generated %s and %s", png_path, json_path)
    except Exception:
        logger.exception("Report regeneration failed")
        return 1

    logger.info("Report regeneration completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

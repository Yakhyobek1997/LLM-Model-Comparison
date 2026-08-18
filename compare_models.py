"""Command-line entry point for the model parameter comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from model_analysis.config import (
    DEFAULT_LAYERS,
    DEFAULT_METRICS,
    DEFAULT_MIXED_LAYERS,
    DEFAULT_PARAMETERS,
    AnalysisConfig,
)
from model_analysis.logging_utils import LOG_LEVELS, configure_logging
from model_analysis.runtime import DTYPE_NAMES, resolve_device, resolve_dtype


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare Solar, GLM, and Phi parameters across selected layers."
    )
    parser.add_argument(
        "--layers", nargs="+", type=int, default=list(DEFAULT_LAYERS),
        help="Layer indices used for same-layer and within-model comparisons.",
    )
    parser.add_argument(
        "--mixed-layers", nargs=3, type=int, metavar=("SOLAR", "GLM", "PHI"),
        default=list(DEFAULT_MIXED_LAYERS),
        help="Layer indices used for the mixed-layer comparison.",
    )
    parser.add_argument(
        "--metrics", nargs="+", choices=DEFAULT_METRICS,
        default=list(DEFAULT_METRICS), help="Metrics to calculate.",
    )
    parser.add_argument(
        "--parameters", nargs="+", choices=DEFAULT_PARAMETERS,
        default=list(DEFAULT_PARAMETERS), help="Model parameters to compare.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs"),
        help="Directory for PNG, JSON, and log files.",
    )
    parser.add_argument(
        "--device", default="auto",
        help="Comparison device: auto, cpu, cuda, or a value such as cuda:1.",
    )
    parser.add_argument(
        "--dtype", choices=DTYPE_NAMES, default="float32",
        help="Tensor dtype used while calculating metrics.",
    )
    parser.add_argument("--dpi", type=int, default=200, help="Output image DPI.")
    parser.add_argument(
        "--log-level", choices=LOG_LEVELS,
        default="INFO", help="Logging verbosity.",
    )
    parser.add_argument(
        "--log-file", type=Path, default=None,
        help="Optional log path. Defaults to OUTPUT_DIR/logs/model_comparison.log.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    log_file = args.log_file or args.output_dir / "logs" / "model_comparison.log"
    logger = configure_logging(args.log_level, log_file)
    try:
        config = AnalysisConfig(
            layers=tuple(args.layers),
            mixed_layers=tuple(args.mixed_layers),
            metrics=tuple(args.metrics),
            parameters=tuple(args.parameters),
            output_dir=args.output_dir,
            device=resolve_device(args.device),
            dtype=resolve_dtype(args.dtype),
            dpi=args.dpi,
        )
        config.validate()
        logger.info("Starting model parameter analysis")
        logger.info(
            "Configuration: layers=%s, mixed_layers=%s, metrics=%s, parameters=%s",
            config.layers, config.mixed_layers, config.metrics, config.parameters,
        )
        logger.info(
            "Runtime: device=%s, dtype=%s, output_dir=%s, log_file=%s",
            config.device, config.dtype, config.output_dir, log_file,
        )
        from model_analysis.models import load_parameter_store
        from model_analysis.runner import run_analysis

        parameter_store = load_parameter_store(config, logger)
        run_analysis(parameter_store, config, logger)
    except Exception:
        logger.exception("Model parameter analysis failed")
        return 1
    logger.info("Model parameter analysis completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

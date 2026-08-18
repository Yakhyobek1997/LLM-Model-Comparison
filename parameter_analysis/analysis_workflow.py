"""High-level orchestration for a complete analysis run."""

from __future__ import annotations

import logging
from time import perf_counter
from typing import TYPE_CHECKING

from parameter_analysis.comparison_matrices import (
    between_model_matrices,
    within_model_matrices,
)
from parameter_analysis.analysis_settings import (
    CROSS_MODEL_OUTPUT_DIRECTORY,
    METRIC_OUTPUT_DIRECTORIES,
    MODEL_NAMES,
    MODEL_REVISIONS,
    WITHIN_MODEL_OUTPUT_DIRECTORY,
    AnalysisConfig,
)
from parameter_analysis.report_generation import (
    save_between_model_result,
    save_within_model_result,
)

if TYPE_CHECKING:
    from parameter_analysis.parameter_extraction import ParameterStore


def run_analysis(
    models: ParameterStore,
    config: AnalysisConfig,
    logger: logging.Logger,
) -> None:
    """Calculate every configured metric and save all output artifacts."""

    analysis_started_at = perf_counter()
    for metric in config.metrics:
        metric_started_at = perf_counter()
        metric_directory = METRIC_OUTPUT_DIRECTORIES[metric]
        between_output_dir = (
            config.output_dir / CROSS_MODEL_OUTPUT_DIRECTORY / metric_directory
        )
        within_output_dir = (
            config.output_dir / WITHIN_MODEL_OUTPUT_DIRECTORY / metric_directory
        )
        logger.info("Starting metric: %s", metric)

        for layer_index in config.layers:
            layer_indices = (layer_index, layer_index, layer_index)
            logger.info(
                "Comparing models at layer %d with metric %s", layer_index, metric
            )
            matrices = between_model_matrices(
                models=models,
                layer_indices=layer_indices,
                parameters=config.parameters,
                device=config.device,
                dtype=config.dtype,
                metric=metric,
            )
            png_path, json_path = save_between_model_result(
                matrices=matrices,
                output_dir=between_output_dir,
                layer_indices=layer_indices,
                parameters=config.parameters,
                metric=metric,
                dpi=config.dpi,
                alignment_method=config.alignment,
                model_revisions=MODEL_REVISIONS,
            )
            logger.debug("Saved outputs: %s, %s", png_path, json_path)

        logger.info(
            "Comparing mixed layers solar=%d, glm=%d, phi=%d with metric %s",
            *config.mixed_layers,
            metric,
        )
        mixed_matrices = between_model_matrices(
            models=models,
            layer_indices=config.mixed_layers,
            parameters=config.parameters,
            device=config.device,
            dtype=config.dtype,
            metric=metric,
        )
        png_path, json_path = save_between_model_result(
            matrices=mixed_matrices,
            output_dir=between_output_dir,
            layer_indices=config.mixed_layers,
            parameters=config.parameters,
            metric=metric,
            dpi=config.dpi,
            alignment_method=config.alignment,
            model_revisions=MODEL_REVISIONS,
        )
        logger.debug("Saved outputs: %s, %s", png_path, json_path)

        for model_name in MODEL_NAMES:
            logger.info(
                "Comparing %s layers %s with metric %s",
                model_name,
                config.layers,
                metric,
            )
            matrices = within_model_matrices(
                models=models,
                model_name=model_name,
                layer_indices=config.layers,
                parameters=config.parameters,
                device=config.device,
                dtype=config.dtype,
                metric=metric,
            )
            png_path, json_path = save_within_model_result(
                matrices=matrices,
                output_dir=within_output_dir,
                model_name=model_name,
                layer_indices=config.layers,
                parameters=config.parameters,
                metric=metric,
                dpi=config.dpi,
                alignment_method=config.alignment,
                model_revisions=MODEL_REVISIONS,
            )
            logger.debug("Saved outputs: %s, %s", png_path, json_path)

        logger.info(
            "Finished metric %s in %.2f seconds",
            metric,
            perf_counter() - metric_started_at,
        )

    logger.info(
        "Finished all configured comparisons in %.2f seconds",
        perf_counter() - analysis_started_at,
    )

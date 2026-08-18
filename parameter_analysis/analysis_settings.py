"""Shared configuration and constants for the analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

MODEL_NAMES = ("solar", "glm", "phi")
MODEL_IDS = {
    "solar": "upstage/Solar-Open-100B",
    "glm": "zai-org/GLM-4.5-Air",
    "phi": "microsoft/Phi-3.5-MoE-instruct",
}
MODEL_REVISIONS = {
    "solar": "1f591439b14055004d1a5d1a975608953a022fea",
    "glm": "a24ceef6ce4f3536971efe9b778bdaa1bab18daa",
    "phi": "43688451b462a3351d8580625ebe1931adb3986d",
}
DEFAULT_LAYERS = (10, 20, 30)
DEFAULT_MIXED_LAYERS = (10, 20, 30)
ALIGNMENT_METHODS = ("raw", "sorted_quantile")
DEFAULT_ALIGNMENT = "sorted_quantile"
DEFAULT_PARAMETERS = (
    "input_layernorm",
    "post_attention_layernorm",
    "k_proj",
    "v_proj",
)
DEFAULT_METRICS = (
    "cosine",
    "centered_cosine",
    "pearson",
    "mean_abs_diff",
    "normalized_l2",
    "cv_diff",
    "p99_abs_diff",
)


CROSS_MODEL_OUTPUT_DIRECTORY = "cross_model_comparison"
WITHIN_MODEL_OUTPUT_DIRECTORY = "within_model_comparison"
METRIC_OUTPUT_DIRECTORIES = {
    "cosine": "cosine_similarity",
    "centered_cosine": "centered_cosine_similarity",
    "pearson": "pearson_correlation",
    "mean_abs_diff": "mean_absolute_difference",
    "normalized_l2": "normalized_l2_distance",
    "cv_diff": "coefficient_of_variation_difference",
    "p99_abs_diff": "p99_absolute_difference",
}


@dataclass(frozen=True)
class AnalysisConfig:
    """Validated runtime settings for a complete comparison run."""

    layers: tuple[int, ...]
    mixed_layers: tuple[int, int, int]
    metrics: tuple[str, ...]
    parameters: tuple[str, ...]
    output_dir: Path
    device: torch.device
    dtype: torch.dtype
    alignment: str = DEFAULT_ALIGNMENT
    dpi: int = 200

    def validate(self) -> None:
        if not self.layers:
            raise ValueError("At least one layer index is required.")
        if len(self.mixed_layers) != len(MODEL_NAMES):
            raise ValueError(
                f"Mixed layers must contain exactly {len(MODEL_NAMES)} values."
            )
        if any(layer < 0 for layer in (*self.layers, *self.mixed_layers)):
            raise ValueError("Layer indices must be zero or positive.")
        if not self.metrics or not self.parameters:
            raise ValueError("At least one metric and parameter are required.")
        if unknown := set(self.metrics) - set(DEFAULT_METRICS):
            raise ValueError(f"Unknown metrics: {sorted(unknown)}")
        if unknown := set(self.parameters) - set(DEFAULT_PARAMETERS):
            raise ValueError(f"Unknown parameters: {sorted(unknown)}")
        if self.alignment not in ALIGNMENT_METHODS:
            raise ValueError(f"Unknown alignment method: {self.alignment}")
        if self.dpi <= 0:
            raise ValueError("DPI must be greater than zero.")

    def required_layers_by_model(self) -> dict[str, tuple[int, ...]]:
        """Return the minimal layer set that must be extracted from each model."""

        return {
            model_name: tuple(
                sorted({*self.layers, self.mixed_layers[model_index]})
            )
            for model_index, model_name in enumerate(MODEL_NAMES)
        }

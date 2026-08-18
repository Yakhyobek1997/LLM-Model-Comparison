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
DEFAULT_LAYERS = (10, 20, 30)
DEFAULT_MIXED_LAYERS = (10, 20, 30)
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

"""Matrix calculations for between-model and within-model comparisons."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from parameter_analysis.analysis_settings import MODEL_NAMES
from parameter_analysis.metric_definitions import (
    MatrixMap,
    calculate_pair,
    diagonal_value,
    flatten_parameter,
)
if TYPE_CHECKING:
    from parameter_analysis.parameter_extraction import ParameterStore


def _ensure_same_size(
    tensors: dict[str, torch.Tensor],
    parameter_name: str,
) -> None:
    sizes = {model_name: tensor.numel() for model_name, tensor in tensors.items()}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"Parameter '{parameter_name}' has incompatible sizes: {sizes}")


@torch.no_grad()
def between_model_matrices(
    models: ParameterStore,
    layer_indices: tuple[int, int, int],
    parameters: Sequence[str],
    device: torch.device,
    dtype: torch.dtype,
    metric: str,
) -> MatrixMap:
    """Compare one selected layer from each model in a 3x3 matrix."""

    parameters_by_model = {
        model_name: models.parameters_for(model_name, layer_index)
        for model_name, layer_index in zip(MODEL_NAMES, layer_indices)
    }
    output: MatrixMap = {}
    diagonal = diagonal_value(metric)

    for parameter_name in parameters:
        flattened = {
            model_name: flatten_parameter(
                parameters_by_model[model_name][parameter_name], device, dtype
            )
            for model_name in MODEL_NAMES
        }
        _ensure_same_size(flattened, parameter_name)
        matrix = torch.empty(3, 3, device="cpu", dtype=torch.float32)
        matrix.fill_diagonal_(diagonal)
        for left_index in range(3):
            for right_index in range(left_index + 1, 3):
                value = calculate_pair(
                    flattened[MODEL_NAMES[left_index]],
                    flattened[MODEL_NAMES[right_index]],
                    metric,
                )
                matrix[left_index, right_index] = value
                matrix[right_index, left_index] = value
        output[parameter_name] = matrix
    return output


@torch.no_grad()
def within_model_matrices(
    models: ParameterStore,
    model_name: str,
    layer_indices: Sequence[int],
    parameters: Sequence[str],
    device: torch.device,
    dtype: torch.dtype,
    metric: str,
) -> MatrixMap:
    """Compare selected layers with each other inside one model."""

    flattened: dict[str, list[torch.Tensor]] = {
        parameter_name: [] for parameter_name in parameters
    }
    for layer_index in layer_indices:
        layer_parameters = models.parameters_for(model_name, layer_index)
        for parameter_name in parameters:
            flattened[parameter_name].append(
                flatten_parameter(layer_parameters[parameter_name], device, dtype)
            )

    layer_count = len(layer_indices)
    diagonal = diagonal_value(metric)
    output: MatrixMap = {}
    for parameter_name in parameters:
        matrix = torch.empty(
            layer_count, layer_count, device="cpu", dtype=torch.float32
        )
        matrix.fill_diagonal_(diagonal)
        for left_index in range(layer_count):
            for right_index in range(left_index + 1, layer_count):
                value = calculate_pair(
                    flattened[parameter_name][left_index],
                    flattened[parameter_name][right_index],
                    metric,
                )
                matrix[left_index, right_index] = value
                matrix[right_index, left_index] = value
        output[parameter_name] = matrix
    return output

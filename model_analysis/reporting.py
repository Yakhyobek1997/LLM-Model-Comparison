"""Create consistent JSON reports and publication-ready matrix plots."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from model_analysis.config import MODEL_NAMES
from model_analysis.metrics import MatrixMap, color_limits

MODEL_LABELS = {
    "solar": "Solar",
    "glm": "GLM",
    "phi": "Phi",
}
PARAMETER_LABELS = {
    "input_layernorm": "Input LayerNorm",
    "post_attention_layernorm": "Post-attention LayerNorm",
    "k_proj": "Key projection",
    "v_proj": "Value projection",
}
METRIC_PRESENTATION = {
    "cosine": ("Cosine similarity", "RdBu_r", True),
    "centered_cosine": ("Centered cosine similarity", "RdBu_r", True),
    "pearson": ("Pearson correlation", "RdBu_r", True),
    "mean_abs_diff": ("Mean absolute difference", "YlOrRd", False),
    "normalized_l2": ("Normalized L2 distance", "YlOrRd", False),
    "cv_diff": ("Coefficient of variation difference", "YlOrRd", False),
    "p99_abs_diff": ("P99 absolute-value difference", "YlOrRd", False),
}
METRIC_DEFINITIONS = {
    "cosine": "dot(a, b) / (norm(a) * norm(b))",
    "centered_cosine": "cosine(a - mean(a), b - mean(b))",
    "pearson": "mean(zscore(a) * zscore(b))",
    "mean_abs_diff": "mean(abs(a - b))",
    "normalized_l2": "2 * norm(a - b) / (norm(a) + norm(b))",
    "cv_diff": "abs(CV(a) - CV(b))",
    "p99_abs_diff": "abs(p99(abs(a)) - p99(abs(b)))",
}


def matrices_to_json(matrices: MatrixMap) -> dict[str, list[list[float]]]:
    return {
        name: [[float(value) for value in row] for row in matrix.tolist()]
        for name, matrix in matrices.items()
    }


def save_json(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def _metric_presentation(metric: str) -> tuple[str, str, bool]:
    try:
        return METRIC_PRESENTATION[metric]
    except KeyError as error:
        raise ValueError(f"Unknown metric presentation: {metric}") from error


def _metric_metadata(metric: str) -> dict[str, Any]:
    display_name, _, higher_is_more_similar = _metric_presentation(metric)
    return {
        "display_name": display_name,
        "definition": METRIC_DEFINITIONS[metric],
        "higher_is_more_similar": higher_is_more_similar,
        "symmetric": True,
    }


def _format_value(value: float, metric: str) -> str:
    if metric in {"cosine", "centered_cosine", "pearson"}:
        return f"{value:.4f}"
    if value == 0:
        return "0"
    if abs(value) < 0.001 or abs(value) >= 1000:
        return f"{value:.2e}"
    return f"{value:.4f}"


def _annotation_color(
    value: float,
    color_map: Any,
    normalization: Normalize,
) -> str:
    red, green, blue, _ = color_map(normalization(value))
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "white" if luminance < 0.48 else "#172033"


def _pairwise_summary(
    matrix: Any,
    labels: Sequence[str],
    metric: str,
) -> dict[str, Any]:
    _, _, higher_is_more_similar = _metric_presentation(metric)
    pairwise_values = []
    for left_index in range(len(labels)):
        for right_index in range(left_index + 1, len(labels)):
            pairwise_values.append(
                {
                    "pair": [labels[left_index], labels[right_index]],
                    "value": float(matrix[left_index, right_index]),
                }
            )

    ordered = sorted(
        pairwise_values,
        key=lambda item: item["value"],
        reverse=higher_is_more_similar,
    )
    return {
        "closest_pair": ordered[0] if ordered else None,
        "farthest_pair": ordered[-1] if ordered else None,
        "pairwise_values": pairwise_values,
    }


def _save_matrix_plot(
    matrices: MatrixMap,
    labels: Sequence[str],
    output_path: Path,
    title: str,
    parameters: Sequence[str],
    metric: str,
    axis_label: str,
    dpi: int,
) -> None:
    metric_label, color_map_name, higher_is_more_similar = _metric_presentation(metric)
    vmin, vmax = color_limits(matrices, parameters, metric)
    normalization = Normalize(vmin=vmin, vmax=vmax)
    color_map = plt.get_cmap(color_map_name)
    interpretation = (
        "Higher values indicate greater similarity"
        if higher_is_more_similar
        else "Lower values indicate greater similarity"
    )

    figure, axes_grid = plt.subplots(
        1,
        len(parameters),
        figsize=(4.4 * len(parameters), 5.0),
        squeeze=False,
        constrained_layout=True,
    )
    axes = list(axes_grid[0])

    for axis, parameter_name in zip(axes, parameters):
        matrix = matrices[parameter_name].numpy()
        axis.imshow(matrix, cmap=color_map, norm=normalization)
        axis.set_xticks(range(len(labels)), labels=labels, rotation=25, ha="right")
        axis.set_yticks(range(len(labels)), labels=labels)
        axis.set_xlabel(axis_label)
        axis.set_ylabel(axis_label)
        axis.set_title(
            PARAMETER_LABELS.get(parameter_name, parameter_name),
            fontsize=11,
            fontweight="semibold",
            pad=10,
        )
        axis.set_xticks(
            [index - 0.5 for index in range(1, len(labels))],
            minor=True,
        )
        axis.set_yticks(
            [index - 0.5 for index in range(1, len(labels))],
            minor=True,
        )
        axis.grid(which="minor", color="white", linewidth=1.5)
        axis.tick_params(which="minor", bottom=False, left=False)
        for spine in axis.spines.values():
            spine.set_visible(False)

        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = float(matrix[row, column])
                axis.text(
                    column,
                    row,
                    _format_value(value, metric),
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="medium",
                    color=_annotation_color(value, color_map, normalization),
                )

    color_bar = figure.colorbar(
        ScalarMappable(norm=normalization, cmap=color_map),
        ax=axes,
        shrink=0.82,
        pad=0.02,
    )
    color_bar.set_label(metric_label, rotation=90, labelpad=12)
    figure.suptitle(
        f"{title}\n{metric_label} — {interpretation}",
        fontsize=14,
        fontweight="bold",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def save_between_model_result(
    matrices: MatrixMap,
    output_dir: Path,
    layer_indices: tuple[int, int, int],
    parameters: Sequence[str],
    metric: str,
    dpi: int,
    data_origin: str = "model_parameters",
    generation_mode: str = "direct",
) -> tuple[Path, Path]:
    solar_layer, glm_layer, phi_layer = layer_indices
    same_layer = solar_layer == glm_layer == phi_layer
    display_labels = [MODEL_LABELS[name] for name in MODEL_NAMES]

    if same_layer:
        filename = f"between_models_{metric}_layer_{solar_layer}"
        title = f"Between-model comparison at layer {solar_layer}"
    else:
        filename = (
            f"between_models_{metric}_mixed_layers_"
            f"solar_{solar_layer}_glm_{glm_layer}_phi_{phi_layer}"
        )
        title = (
            "Between-model comparison at mixed layers "
            f"(Solar {solar_layer}, GLM {glm_layer}, Phi {phi_layer})"
        )

    png_path = output_dir / f"{filename}.png"
    json_path = output_dir / f"{filename}.json"
    _save_matrix_plot(
        matrices,
        display_labels,
        png_path,
        title,
        parameters,
        metric,
        "Model",
        dpi,
    )

    save_json(
        {
            "schema_version": 3,
            "comparison_type": "between_models",
            "metric": metric,
            "metric_info": _metric_metadata(metric),
            "report_info": {
                "data_origin": data_origin,
                "generation_mode": generation_mode,
            },
            "models": list(MODEL_NAMES),
            "layers_by_model": dict(zip(MODEL_NAMES, layer_indices)),
            "parameters": list(parameters),
            "matrices": matrices_to_json(matrices),
            "summary": {
                name: _pairwise_summary(matrix, list(MODEL_NAMES), metric)
                for name, matrix in matrices.items()
            },
        },
        json_path,
    )
    return png_path, json_path


def save_within_model_result(
    matrices: MatrixMap,
    output_dir: Path,
    model_name: str,
    layer_indices: Sequence[int],
    parameters: Sequence[str],
    metric: str,
    dpi: int,
    data_origin: str = "model_parameters",
    generation_mode: str = "direct",
) -> tuple[Path, Path]:
    layer_tag = "_".join(str(layer_index) for layer_index in layer_indices)
    filename = f"within_{model_name}_{metric}_layers_{layer_tag}"
    png_path = output_dir / f"{filename}.png"
    json_path = output_dir / f"{filename}.json"
    labels = [str(layer_index) for layer_index in layer_indices]
    title = f"Within-model layer comparison — {MODEL_LABELS[model_name]}"

    _save_matrix_plot(
        matrices,
        labels,
        png_path,
        title,
        parameters,
        metric,
        "Layer",
        dpi,
    )

    save_json(
        {
            "schema_version": 3,
            "comparison_type": "within_model",
            "metric": metric,
            "metric_info": _metric_metadata(metric),
            "report_info": {
                "data_origin": data_origin,
                "generation_mode": generation_mode,
            },
            "model": model_name,
            "layers": list(layer_indices),
            "parameters": list(parameters),
            "matrices": matrices_to_json(matrices),
            "summary": {
                name: _pairwise_summary(matrix, labels, metric)
                for name, matrix in matrices.items()
            },
        },
        json_path,
    )
    return png_path, json_path

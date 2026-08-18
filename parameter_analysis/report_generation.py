"""Create consistent JSON reports and publication-ready matrix plots."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from parameter_analysis.analysis_settings import MODEL_NAMES
from parameter_analysis.metric_definitions import MatrixMap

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
    "cosine": ("Cosine similarity", "coolwarm", True),
    "centered_cosine": ("Centered cosine similarity", "coolwarm", True),
    "pearson": ("Pearson correlation", "coolwarm", True),
    "mean_abs_diff": ("Mean absolute difference", "viridis", False),
    "normalized_l2": ("Normalized L2 distance", "viridis", False),
    "cv_diff": ("Coefficient of variation difference", "viridis", False),
    "p99_abs_diff": ("P99 absolute-value difference", "viridis", False),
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

SCORE_TRANSFORMS = {
    "cosine": "100 * clip((raw + 1) / 2, 0, 1)",
    "centered_cosine": "100 * clip((raw + 1) / 2, 0, 1)",
    "pearson": "100 * clip((raw + 1) / 2, 0, 1)",
    "normalized_l2": "100 * clip(1 - raw / 2, 0, 1)",
    "mean_abs_diff": "100 / (1 + max(raw, 0))",
    "cv_diff": "100 / (1 + max(raw, 0))",
    "p99_abs_diff": "100 / (1 + max(raw, 0))",
}


def matrices_to_json(matrices: MatrixMap) -> dict[str, list[list[float]]]:
    return {
        name: [[float(value) for value in row] for row in matrix.tolist()]
        for name, matrix in matrices.items()
    }


def similarity_score_matrices(matrices: MatrixMap, metric: str) -> MatrixMap:
    """Convert raw metrics to a monotonic, intuitive 0--100 score.

    Raw matrices remain in each JSON report so the conversion is transparent
    and reproducible. Pair rankings are never changed by this transform.
    """

    if metric not in SCORE_TRANSFORMS:
        raise ValueError(f"Unknown score transform: {metric}")

    scores: MatrixMap = {}
    for name, matrix in matrices.items():
        values = matrix.detach().to(device="cpu", dtype=torch.float32)
        if metric in {"cosine", "centered_cosine", "pearson"}:
            score = ((values + 1.0) / 2.0).clamp(0.0, 1.0) * 100.0
        elif metric == "normalized_l2":
            score = (1.0 - values / 2.0).clamp(0.0, 1.0) * 100.0
        else:
            score = 100.0 / (1.0 + values.clamp_min(0.0))
        scores[name] = score
    return scores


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


def _score_metadata(metric: str) -> dict[str, Any]:
    return {
        "display_name": "Normalized similarity score",
        "source_metric": metric,
        "definition": SCORE_TRANSFORMS[metric],
        "range": [0.0, 100.0],
        "higher_is_more_similar": True,
        "ranking_preserved": True,
    }


def _format_value(value: float, metric: str) -> str:
    if metric in {"cosine", "centered_cosine", "pearson"}:
        return f"{value:.4f}"
    if value == 0:
        return "0"
    if abs(value) < 0.001 or abs(value) >= 1000:
        return f"{value:.2e}"
    return f"{value:.4f}"


def _format_score(value: float) -> str:
    return f"{value:.1f}"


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
    alignment_method: str,
) -> None:
    """Render an aligned-score dashboard while retaining raw metric context."""

    metric_label, _, _ = _metric_presentation(metric)
    score_matrices = similarity_score_matrices(matrices, metric)
    normalization = Normalize(vmin=0.0, vmax=100.0)
    color_map = LinearSegmentedColormap.from_list(
        "aligned_similarity",
        ["#991B1B", "#EA580C", "#FACC15", "#14B8A6", "#0F4C5C"],
    )
    color_map.set_bad("#EEF2F7")

    column_count = min(2, len(parameters))
    row_count = (len(parameters) + column_count - 1) // column_count
    figure, axes_grid = plt.subplots(
        row_count,
        column_count,
        figsize=(6.35 * column_count, 5.35 * row_count + 1.35),
        squeeze=False,
    )
    figure.patch.set_facecolor("#F7F9FC")
    axes = list(axes_grid.flat)

    for panel_index, (axis, parameter_name) in enumerate(
        zip(axes, parameters),
        start=1,
    ):
        score_matrix = score_matrices[parameter_name].numpy()
        raw_matrix = matrices[parameter_name].numpy()
        upper_triangle = np.triu(np.ones_like(score_matrix, dtype=bool), k=1)
        visible_matrix = np.ma.masked_where(upper_triangle, score_matrix)
        axis.imshow(visible_matrix, cmap=color_map, norm=normalization)
        axis.set_facecolor("#EEF2F7")
        axis.set_xticks(range(len(labels)), labels=labels)
        axis.set_yticks(range(len(labels)), labels=labels)
        axis.set_xlabel(axis_label, color="#52647A", fontweight="medium")
        axis.set_ylabel(axis_label, color="#52647A", fontweight="medium")
        axis.set_title(
            f"{panel_index:02d}   "
            f"{PARAMETER_LABELS.get(parameter_name, parameter_name)}",
            fontsize=12,
            fontweight="bold",
            color="#102A43",
            loc="left",
            pad=13,
        )
        axis.set_xticks(
            [index - 0.5 for index in range(1, len(labels))],
            minor=True,
        )
        axis.set_yticks(
            [index - 0.5 for index in range(1, len(labels))],
            minor=True,
        )
        axis.grid(which="minor", color="#FFFFFF", linewidth=2.4)
        axis.tick_params(which="minor", bottom=False, left=False)
        axis.tick_params(colors="#334E68", labelsize=10)
        for spine in axis.spines.values():
            spine.set_visible(False)

        for row in range(score_matrix.shape[0]):
            for column in range(row + 1):
                score = float(score_matrix[row, column])
                raw = float(raw_matrix[row, column])
                color = _annotation_color(score, color_map, normalization)
                axis.text(
                    column,
                    row - 0.075,
                    _format_score(score),
                    ha="center",
                    va="center",
                    fontsize=13,
                    fontweight="bold",
                    color=color,
                )
                axis.text(
                    column,
                    row + 0.19,
                    f"raw {_format_value(raw, metric)}",
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    color=color,
                    alpha=0.88,
                )

        summary = _pairwise_summary(score_matrix, labels, "cosine")
        closest = summary["closest_pair"]
        farthest = summary["farthest_pair"]
        if closest and farthest:
            closest_pair = " vs ".join(closest["pair"])
            farthest_pair = " vs ".join(farthest["pair"])
            pair_lookup = {label: index for index, label in enumerate(labels)}
            for item, edge_color, line_style in (
                (closest, "#34D399", "-"),
                (farthest, "#FB923C", "--"),
            ):
                first, second = item["pair"]
                row = max(pair_lookup[first], pair_lookup[second])
                column = min(pair_lookup[first], pair_lookup[second])
                axis.add_patch(
                    Rectangle(
                        (column - 0.47, row - 0.47),
                        0.94,
                        0.94,
                        fill=False,
                        edgecolor=edge_color,
                        linewidth=2.4,
                        linestyle=line_style,
                    )
                )
            axis.text(
                0.0,
                -0.21,
                f"BEST  {closest_pair}  {_format_score(closest['value'])}    "
                f"LOWEST  {farthest_pair}  {_format_score(farthest['value'])}",
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=8.6,
                fontweight="medium",
                color="#52647A",
            )

    for unused_axis in axes[len(parameters):]:
        unused_axis.set_visible(False)

    figure.text(
        0.055,
        0.962,
        title,
        ha="left",
        va="top",
        fontsize=19,
        fontweight="bold",
        color="#102A43",
    )
    alignment_label = alignment_method.replace("_", "-")
    figure.text(
        0.055,
        0.928,
        f"{alignment_label.upper()} ALIGNED  |  source: {metric_label}  |  "
        "large = similarity score, small = raw metric",
        ha="left",
        va="top",
        fontsize=9.7,
        fontweight="medium",
        color="#52647A",
    )
    figure.text(
        0.945,
        0.928,
        "HIGH 80-100   MODERATE 50-79   LOW 0-49",
        ha="right",
        va="top",
        fontsize=8.6,
        color="#627D98",
    )
    figure.tight_layout(rect=(0.035, 0.14, 0.975, 0.875), h_pad=4.4, w_pad=3.1)
    color_axis = figure.add_axes((0.29, 0.055, 0.42, 0.021))
    color_bar = figure.colorbar(
        ScalarMappable(norm=normalization, cmap=color_map),
        cax=color_axis,
        orientation="horizontal",
        ticks=(0, 25, 50, 75, 100),
    )
    color_bar.set_label(
        "Aligned similarity score (0-100)",
        labelpad=7,
        color="#334E68",
        fontweight="medium",
    )
    color_bar.outline.set_visible(False)
    color_bar.ax.tick_params(colors="#627D98", labelsize=8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor=figure.get_facecolor(),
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
    alignment_method: str = "raw",
    model_revisions: dict[str, str] | None = None,
) -> tuple[Path, Path]:
    solar_layer, glm_layer, phi_layer = layer_indices
    same_layer = solar_layer == glm_layer == phi_layer
    display_labels = [MODEL_LABELS[name] for name in MODEL_NAMES]

    if same_layer:
        filename = f"same_layer_{solar_layer}"
        title = f"Between-model comparison at layer {solar_layer}"
    else:
        filename = (
            "mixed_layers_"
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
        alignment_method,
    )

    scores = similarity_score_matrices(matrices, metric)
    save_json(
        {
            "schema_version": 5,
            "comparison_type": "between_models",
            "metric": metric,
            "metric_info": _metric_metadata(metric),
            "score_info": _score_metadata(metric),
            "report_info": {
                "data_origin": data_origin,
                "generation_mode": generation_mode,
                "alignment_method": alignment_method,
                "model_revisions": model_revisions or {},
                "visualization_style": "aligned_similarity_dashboard_v3",
            },
            "models": list(MODEL_NAMES),
            "layers_by_model": dict(zip(MODEL_NAMES, layer_indices)),
            "parameters": list(parameters),
            "matrices": matrices_to_json(matrices),
            "similarity_scores": matrices_to_json(scores),
            "summary": {
                name: _pairwise_summary(matrix, list(MODEL_NAMES), metric)
                for name, matrix in matrices.items()
            },
            "score_summary": {
                name: _pairwise_summary(matrix, list(MODEL_NAMES), "cosine")
                for name, matrix in scores.items()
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
    alignment_method: str = "raw",
    model_revisions: dict[str, str] | None = None,
) -> tuple[Path, Path]:
    layer_tag = "_".join(str(layer_index) for layer_index in layer_indices)
    filename = f"{model_name}_layers_{layer_tag}"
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
        alignment_method,
    )

    scores = similarity_score_matrices(matrices, metric)
    save_json(
        {
            "schema_version": 5,
            "comparison_type": "within_model",
            "metric": metric,
            "metric_info": _metric_metadata(metric),
            "score_info": _score_metadata(metric),
            "report_info": {
                "data_origin": data_origin,
                "generation_mode": generation_mode,
                "alignment_method": alignment_method,
                "model_revisions": model_revisions or {},
                "visualization_style": "aligned_similarity_dashboard_v3",
            },
            "model": model_name,
            "layers": list(layer_indices),
            "parameters": list(parameters),
            "matrices": matrices_to_json(matrices),
            "similarity_scores": matrices_to_json(scores),
            "summary": {
                name: _pairwise_summary(matrix, labels, metric)
                for name, matrix in matrices.items()
            },
            "score_summary": {
                name: _pairwise_summary(matrix, labels, "cosine")
                for name, matrix in scores.items()
            },
        },
        json_path,
    )
    return png_path, json_path

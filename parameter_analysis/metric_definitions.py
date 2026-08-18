"""Tensor preparation and pairwise comparison metrics."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F

EPSILON = 1e-12
SIMILARITY_METRICS = frozenset({"cosine", "centered_cosine", "pearson"})
MatrixMap = dict[str, torch.Tensor]
MetricFunction = Callable[[torch.Tensor, torch.Tensor], float]


@torch.no_grad()
def flatten_parameter(
    tensor: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    return tensor.detach().to(device=device, dtype=dtype).contiguous().view(-1)


@torch.no_grad()
def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a, b, dim=0).item()


@torch.no_grad()
def centered_cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    centered_a = a - a.mean()
    centered_b = b - b.mean()
    norm_a = centered_a.norm().clamp_min(EPSILON)
    norm_b = centered_b.norm().clamp_min(EPSILON)
    return (centered_a @ centered_b / (norm_a * norm_b)).item()


@torch.no_grad()
def pearson_correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    centered_a = a - a.mean()
    centered_b = b - b.mean()
    std_a = centered_a.std(unbiased=False).clamp_min(EPSILON)
    std_b = centered_b.std(unbiased=False).clamp_min(EPSILON)
    return ((centered_a / std_a) * (centered_b / std_b)).mean().item()


@torch.no_grad()
def mean_absolute_difference(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.mean(torch.abs(a - b)).item()


@torch.no_grad()
def normalized_l2_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Symmetric L2 distance normalized by the mean vector norm."""

    denominator = (a.norm() + b.norm()).clamp_min(EPSILON)
    return (2.0 * (a - b).norm() / denominator).item()


@torch.no_grad()
def coefficient_of_variation_difference(a: torch.Tensor, b: torch.Tensor) -> float:
    cv_a = a.std(unbiased=False) / a.mean().abs().clamp_min(EPSILON)
    cv_b = b.std(unbiased=False) / b.mean().abs().clamp_min(EPSILON)
    return torch.abs(cv_a - cv_b).item()


@torch.no_grad()
def percentile_99_absolute_difference(a: torch.Tensor, b: torch.Tensor) -> float:
    quantile = torch.tensor(0.99, device=a.device, dtype=a.dtype)
    p99_a = torch.quantile(torch.abs(a), quantile)
    p99_b = torch.quantile(torch.abs(b), quantile)
    return torch.abs(p99_a - p99_b).item()


METRIC_FUNCTIONS: dict[str, MetricFunction] = {
    "cosine": cosine_similarity,
    "centered_cosine": centered_cosine_similarity,
    "pearson": pearson_correlation,
    "mean_abs_diff": mean_absolute_difference,
    "normalized_l2": normalized_l2_distance,
    "cv_diff": coefficient_of_variation_difference,
    "p99_abs_diff": percentile_99_absolute_difference,
}


def calculate_pair(a: torch.Tensor, b: torch.Tensor, metric: str) -> float:
    try:
        metric_function = METRIC_FUNCTIONS[metric]
    except KeyError as error:
        raise ValueError(f"Unknown metric: {metric}") from error
    return metric_function(a, b)


def diagonal_value(metric: str) -> float:
    return 1.0 if metric in SIMILARITY_METRICS else 0.0


def color_limits(
    matrices: MatrixMap,
    parameters: Sequence[str],
    metric: str,
    vmin: float | None = None,
    vmax: float | None = None,
) -> tuple[float, float]:
    if metric in SIMILARITY_METRICS:
        return -1.0 if vmin is None else vmin, 1.0 if vmax is None else vmax

    resolved_vmin = 0.0 if vmin is None else vmin
    if vmax is not None:
        return resolved_vmin, vmax
    maximum = max(float(matrices[name].max().item()) for name in parameters)
    return resolved_vmin, maximum if maximum > 0 else EPSILON

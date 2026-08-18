"""Runtime device and tensor dtype resolution."""

from __future__ import annotations

import torch

DTYPE_NAMES = ("float32", "float16", "bfloat16")


def resolve_device(value: str) -> torch.device:
    """Resolve auto/cpu/cuda device values and validate CUDA availability."""

    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested, but no CUDA device is available.")
    return device


def resolve_dtype(value: str) -> torch.dtype:
    """Convert a CLI dtype name to a torch dtype."""

    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    try:
        return mapping[value]
    except KeyError as error:
        raise ValueError(f"Unsupported dtype: {value}") from error

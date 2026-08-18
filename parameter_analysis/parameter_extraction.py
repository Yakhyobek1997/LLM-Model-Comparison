"""Download and read only the checkpoint shards needed by the analysis."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from parameter_analysis.analysis_settings import (
    MODEL_IDS,
    MODEL_NAMES,
    MODEL_REVISIONS,
    AnalysisConfig,
)

ParameterMap = dict[str, torch.Tensor]
LayerParameterMap = dict[int, ParameterMap]
StoredParameters = dict[str, LayerParameterMap]

PARAMETER_SUFFIXES = {
    "input_layernorm": "input_layernorm.weight",
    "post_attention_layernorm": "post_attention_layernorm.weight",
    "k_proj": "self_attn.k_proj.weight",
    "v_proj": "self_attn.v_proj.weight",
}


@dataclass
class ParameterStore:
    """CPU snapshot containing only requested, optionally aligned tensors."""

    values: StoredParameters
    alignment: str

    def parameters_for(self, model_name: str, layer_index: int) -> ParameterMap:
        if model_name not in MODEL_NAMES:
            raise ValueError(f"Unknown model name: {model_name}")
        try:
            return self.values[model_name][layer_index]
        except KeyError as error:
            raise KeyError(
                f"Parameters for {model_name} layer {layer_index} were not extracted."
            ) from error


def prepare_parameter(tensor: torch.Tensor, alignment: str) -> torch.Tensor:
    """Return a compact float32 vector in the selected comparison basis."""

    flattened = tensor.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if alignment == "raw":
        return flattened.contiguous()
    if alignment == "sorted_quantile":
        return torch.sort(flattened).values.contiguous()
    raise ValueError(f"Unknown alignment method: {alignment}")


def _tensor_key(layer_index: int, parameter_name: str) -> str:
    return f"model.layers.{layer_index}.{PARAMETER_SUFFIXES[parameter_name]}"


def _checkpoint_index(
    model_id: str, model_revision: str
) -> tuple[Path, dict[str, str]]:
    index_path = Path(
        hf_hub_download(
            model_id,
            filename="model.safetensors.index.json",
            revision=model_revision,
        )
    )
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    return index_path, payload["weight_map"]


def _download_required_shards(
    model_id: str,
    model_revision: str,
    shard_names: set[str],
    logger: logging.Logger,
) -> dict[str, Path]:
    """Download the small subset of checkpoint shards in parallel."""

    logger.info(
        "Downloading/locating %d required shards for %s",
        len(shard_names),
        model_id,
    )
    paths: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=min(4, len(shard_names))) as executor:
        futures = {
            executor.submit(
                hf_hub_download,
                model_id,
                filename=shard,
                revision=model_revision,
            ): shard
            for shard in sorted(shard_names)
        }
        for future in as_completed(futures):
            shard = futures[future]
            paths[shard] = Path(future.result())
            logger.info("Ready shard %s", shard)
    return paths


def _load_selected_model_parameters(
    model_name: str,
    layer_indices: tuple[int, ...],
    parameter_names: tuple[str, ...],
    alignment: str,
    logger: logging.Logger,
) -> LayerParameterMap:
    model_id = MODEL_IDS[model_name]
    model_revision = MODEL_REVISIONS[model_name]
    started_at = perf_counter()
    _, weight_map = _checkpoint_index(model_id, model_revision)
    requested = {
        _tensor_key(layer_index, parameter_name): (layer_index, parameter_name)
        for layer_index in layer_indices
        for parameter_name in parameter_names
    }
    missing = sorted(set(requested) - set(weight_map))
    if missing:
        raise KeyError(f"Missing checkpoint tensors for {model_name}: {missing}")

    shard_names = {weight_map[key] for key in requested}
    shard_paths = _download_required_shards(
        model_id, model_revision, shard_names, logger
    )
    extracted: LayerParameterMap = {layer: {} for layer in layer_indices}
    keys_by_shard: dict[str, list[str]] = {shard: [] for shard in shard_names}
    for key in requested:
        keys_by_shard[weight_map[key]].append(key)

    for shard, keys in keys_by_shard.items():
        with safe_open(shard_paths[shard], framework="pt", device="cpu") as checkpoint:
            for key in keys:
                layer_index, parameter_name = requested[key]
                extracted[layer_index][parameter_name] = prepare_parameter(
                    checkpoint.get_tensor(key), alignment
                )

    logger.info(
        "Extracted %d tensors from %s with alignment=%s in %.2f seconds",
        len(requested),
        model_name,
        alignment,
        perf_counter() - started_at,
    )
    return extracted


def load_parameter_store(
    config: AnalysisConfig,
    logger: logging.Logger,
) -> ParameterStore:
    """Load only selected tensors instead of materializing complete 40--100B models."""

    required_layers = config.required_layers_by_model()
    stored: StoredParameters = {}
    logger.info(
        "Using selective safetensors loading; full model checkpoints are not loaded"
    )
    for model_name in MODEL_NAMES:
        stored[model_name] = _load_selected_model_parameters(
            model_name=model_name,
            layer_indices=required_layers[model_name],
            parameter_names=config.parameters,
            alignment=config.alignment,
            logger=logger,
        )
    return ParameterStore(stored, alignment=config.alignment)

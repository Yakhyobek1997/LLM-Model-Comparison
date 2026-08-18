"""Load one model at a time and retain only selected parameter tensors."""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import torch
from transformers import AutoModel, AutoModelForCausalLM

from model_analysis.config import MODEL_IDS, MODEL_NAMES, AnalysisConfig

ParameterMap = dict[str, torch.Tensor]
LayerParameterMap = dict[int, ParameterMap]
StoredParameters = dict[str, LayerParameterMap]


@dataclass
class ParameterStore:
    """Small CPU snapshot of only the parameters required by the analysis."""

    values: StoredParameters

    def parameters_for(self, model_name: str, layer_index: int) -> ParameterMap:
        if model_name not in MODEL_NAMES:
            raise ValueError(f"Unknown model name: {model_name}")
        try:
            return self.values[model_name][layer_index]
        except KeyError as error:
            raise KeyError(
                f"Parameters for {model_name} layer {layer_index} were not extracted."
            ) from error


def _model_layers(model: torch.nn.Module, model_name: str) -> Any:
    """Return the transformer layer collection for a supported model."""

    if model_name == "phi":
        return model.model.layers
    return model.layers


def _layer_parameters(layer: Any) -> ParameterMap:
    return {
        "input_layernorm": layer.input_layernorm.weight,
        "post_attention_layernorm": layer.post_attention_layernorm.weight,
        "k_proj": layer.self_attn.k_proj.weight,
        "v_proj": layer.self_attn.v_proj.weight,
    }


def _extract_parameters(
    model: torch.nn.Module,
    model_name: str,
    layer_indices: tuple[int, ...],
    parameter_names: tuple[str, ...],
) -> LayerParameterMap:
    layers = _model_layers(model, model_name)
    layer_count = len(layers)
    invalid_layers = [index for index in layer_indices if index >= layer_count]
    if invalid_layers:
        raise IndexError(
            f"{model_name} has {layer_count} layers; invalid indices: {invalid_layers}"
        )

    extracted: LayerParameterMap = {}
    for layer_index in layer_indices:
        available = _layer_parameters(layers[layer_index])
        extracted[layer_index] = {
            parameter_name: available[parameter_name].detach().cpu().clone()
            for parameter_name in parameter_names
        }
    return extracted


def _load_and_extract_model(
    model_name: str,
    model_factory: Any,
    layer_indices: tuple[int, ...],
    parameter_names: tuple[str, ...],
    logger: logging.Logger,
) -> LayerParameterMap:
    model_id = MODEL_IDS[model_name]
    logger.info(
        "Loading %s from %s to extract layers %s",
        model_name,
        model_id,
        layer_indices,
    )
    started_at = perf_counter()
    model = model_factory.from_pretrained(
        model_id,
        low_cpu_mem_usage=True,
        torch_dtype="auto",
        trust_remote_code=True,
    )
    model.eval()
    extracted = _extract_parameters(
        model,
        model_name,
        layer_indices,
        parameter_names,
    )
    logger.info(
        "Extracted %d layers from %s in %.2f seconds",
        len(extracted),
        model_name,
        perf_counter() - started_at,
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Released full %s model from memory", model_name)
    return extracted


def load_parameter_store(
    config: AnalysisConfig,
    logger: logging.Logger,
) -> ParameterStore:
    """Load models sequentially and keep only tensors needed for comparisons."""

    required_layers = config.required_layers_by_model()
    factories = {
        "solar": AutoModel,
        "glm": AutoModel,
        "phi": AutoModelForCausalLM,
    }
    stored: StoredParameters = {}
    logger.warning(
        "Models are large, but only one full model is retained in memory at a time."
    )
    for model_name in MODEL_NAMES:
        stored[model_name] = _load_and_extract_model(
            model_name=model_name,
            model_factory=factories[model_name],
            layer_indices=required_layers[model_name],
            parameter_names=config.parameters,
            logger=logger,
        )
    return ParameterStore(stored)

"""Study GPT-2 LayerNorm initialization effects with a reproducible CLI."""

from __future__ import annotations

import argparse
import gc
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from parameter_analysis.log_configuration import LOG_LEVELS, configure_logging
from parameter_analysis.report_generation import save_json
from parameter_analysis.runtime_options import resolve_device


@dataclass(frozen=True)
class StudyConfig:
    vocab_size: int = 256
    layers: int = 12
    heads: int = 8
    embedding_size: int = 512
    batch_size: int = 32
    sequence_length: int = 128
    steps: int = 300
    learning_rate: float = 1e-3
    log_every: int = 25

    def validate(self) -> None:
        integer_values = (
            self.vocab_size,
            self.layers,
            self.heads,
            self.embedding_size,
            self.batch_size,
            self.sequence_length,
            self.steps,
            self.log_every,
        )
        if any(value <= 0 for value in integer_values):
            raise ValueError("All integer study settings must be positive.")
        if self.embedding_size % self.heads != 0:
            raise ValueError("Embedding size must be divisible by the head count.")
        if self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the GPT-2 LayerNorm initialization control study."
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--embedding-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument(
        "--seeds",
        nargs=4,
        type=int,
        default=(10, 20, 30, 40),
        metavar=("ONES_A", "ONES_B", "RANDOM_A", "RANDOM_B"),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/layernorm_initialization_study"),
    )
    parser.add_argument(
        "--log-level",
        choices=LOG_LEVELS,
        default="INFO",
    )
    return parser


def make_rule_tokens(
    config: StudyConfig,
    step: int,
    stream_id: int,
    device: torch.device,
) -> torch.Tensor:
    start = (step + stream_id * 100) % config.vocab_size
    positions = torch.arange(
        config.sequence_length,
        device=device,
        dtype=torch.long,
    )
    sequence = (start + positions) % config.vocab_size
    return sequence.unsqueeze(0).expand(config.batch_size, -1).clone()


def reinitialize_layer_norms(
    model: torch.nn.Module,
    mode: str,
    seed: int,
    device: torch.device,
) -> None:
    generator = torch.Generator(device=device).manual_seed(seed)
    for module in model.modules():
        if not isinstance(module, torch.nn.LayerNorm):
            continue
        with torch.no_grad():
            if mode == "ones":
                module.weight.fill_(1.0)
            elif mode == "random":
                module.weight.normal_(0.0, 1.0, generator=generator)
            else:
                raise ValueError(f"Unknown LayerNorm initialization: {mode}")
            if module.bias is not None:
                module.bias.zero_()


def create_model(
    config: StudyConfig,
    seed: int,
    initialization: str,
    device: torch.device,
) -> torch.nn.Module:
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model_config = GPT2Config(
        vocab_size=config.vocab_size,
        n_layer=config.layers,
        n_head=config.heads,
        n_embd=config.embedding_size,
        n_positions=config.sequence_length,
        n_ctx=config.sequence_length,
        bos_token_id=0,
        eos_token_id=1,
    )
    model = GPT2LMHeadModel(model_config).to(device)
    reinitialize_layer_norms(model, initialization, seed, device)
    return model


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: StudyConfig,
    step: int,
    stream_id: int,
    device: torch.device,
) -> float:
    tokens = make_rule_tokens(config, step, stream_id, device)
    optimizer.zero_grad(set_to_none=True)
    model.train()
    logits = model(input_ids=tokens[:, :-1]).logits
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        tokens[:, 1:].reshape(-1),
    )
    loss.backward()
    optimizer.step()
    return float(loss.item())


@torch.no_grad()
def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    flat_a = a.detach().float().cpu().flatten()
    flat_b = b.detach().float().cpu().flatten()
    return float(F.cosine_similarity(flat_a, flat_b, dim=0).item())


@torch.no_grad()
def layer_norm_cosines(
    first_model: torch.nn.Module,
    second_model: torch.nn.Module,
) -> dict[str, list[float]]:
    layer_count = len(first_model.transformer.h)
    return {
        "ln_1": [
            cosine_similarity(
                first_model.transformer.h[index].ln_1.weight,
                second_model.transformer.h[index].ln_1.weight,
            )
            for index in range(layer_count)
        ],
        "ln_2": [
            cosine_similarity(
                first_model.transformer.h[index].ln_2.weight,
                second_model.transformer.h[index].ln_2.weight,
            )
            for index in range(layer_count)
        ],
    }


def run_group(
    config: StudyConfig,
    initialization: str,
    seeds: tuple[int, int],
    stream_ids: tuple[int, int],
    device: torch.device,
    logger: logging.Logger,
) -> dict[str, Any]:
    logger.info("Starting %s-initialized model pair", initialization)
    models = [
        create_model(config, seed, initialization, device) for seed in seeds
    ]
    optimizers = [
        torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        for model in models
    ]
    loss_history = [[], []]

    for step in range(config.steps):
        for index, (model, optimizer, stream_id) in enumerate(
            zip(models, optimizers, stream_ids)
        ):
            loss_history[index].append(
                train_step(
                    model,
                    optimizer,
                    config,
                    step,
                    stream_id,
                    device,
                )
            )
        if (step + 1) % config.log_every == 0 or step == 0:
            logger.info(
                "%s step %d/%d | loss_a=%.5f | loss_b=%.5f",
                initialization,
                step + 1,
                config.steps,
                loss_history[0][-1],
                loss_history[1][-1],
            )

    cosines = layer_norm_cosines(models[0], models[1])
    result = {
        "initialization": initialization,
        "seeds": list(seeds),
        "stream_ids": list(stream_ids),
        "loss_history": {
            "model_a": loss_history[0],
            "model_b": loss_history[1],
        },
        "layernorm_cosine_by_layer": cosines,
    }
    del optimizers
    del models
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    logger.info("Finished %s-initialized model pair", initialization)
    return result


def save_plots(results: dict[str, Any], output_dir: Path) -> None:
    groups = results["groups"]
    output_dir.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for group_name, color in (("ones", "#2563EB"), ("random", "#DC2626")):
        for model_name, line_style in (("model_a", "-"), ("model_b", "--")):
            axes[0].plot(
                groups[group_name]["loss_history"][model_name],
                label=f"{group_name} / {model_name}",
                color=color,
                linestyle=line_style,
            )
    axes[0].set_title("Training loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    for group_name, color in (("ones", "#2563EB"), ("random", "#DC2626")):
        for norm_name, marker in (("ln_1", "o"), ("ln_2", "s")):
            axes[1].plot(
                groups[group_name]["layernorm_cosine_by_layer"][norm_name],
                label=f"{group_name} / {norm_name}",
                color=color,
                marker=marker,
                linewidth=1.5,
            )
    axes[1].set_title("LayerNorm cosine similarity")
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Cosine similarity")
    axes[1].set_ylim(-1.05, 1.05)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    figure.suptitle("GPT-2 LayerNorm initialization control study")
    figure.savefig(
        output_dir / "layernorm_initialization_study.png",
        dpi=220,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def main() -> int:
    args = build_parser().parse_args()
    logger = configure_logging(
        args.log_level,
        args.output_dir.parent / "logs" / "layernorm_initialization_study.log",
    )
    try:
        config = StudyConfig(
            layers=args.layers,
            heads=args.heads,
            embedding_size=args.embedding_size,
            batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            steps=args.steps,
            learning_rate=args.learning_rate,
            log_every=args.log_every,
        )
        config.validate()
        device = resolve_device(args.device)
        seeds = tuple(args.seeds)
        logger.info("Experiment device=%s configuration=%s", device, config)

        groups = {
            "ones": run_group(
                config, "ones", seeds[:2], (1, 2), device, logger
            ),
            "random": run_group(
                config, "random", seeds[2:], (3, 4), device, logger
            ),
        }
        results = {
            "schema_version": 1,
            "study_name": "layernorm_initialization_control",
            "device": str(device),
            "configuration": asdict(config),
            "groups": groups,
        }
        save_json(
            results,
            args.output_dir / "layernorm_initialization_study.json",
        )
        save_plots(results, args.output_dir)
    except Exception:
        logger.exception("LayerNorm initialization study failed")
        return 1

    logger.info("LayerNorm initialization study completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

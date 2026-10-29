"""Evaluate a model on a data split; also the single entry point for the final TEST evaluation."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
from pathlib import Path
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from phase1.configs import Phase1Config, add_config_argument, load_config
from phase1.data_loader import build_evaluation_loader
from phase1.logging_utils import configure_logging
from phase1.metrics import ClassificationMetrics, compute_classification_metrics, format_metrics_summary
from phase1.model_zoo import ARCHITECTURE_REGISTRY, build_model
from phase1.runtime_utils import resolve_device
from phase1.int4_quant import (
    QUANTIZATION_MODE_WEIGHT_ONLY, apply_weight_quantization, estimate_stored_size_megabytes)
logger = logging.getLogger(__name__)


@torch.no_grad()
def collect_logits(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run the model over a loader in eval mode; return all logits and labels on the CPU."""
    model.eval()
    logit_batches = []
    label_batches = []
    for images, labels in data_loader:
        images = images.to(device, non_blocking=True)
        logit_batches.append(model(images).float().cpu())
        label_batches.append(labels)
    return torch.cat(logit_batches), torch.cat(label_batches)


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    number_of_classes: int,
    ece_bin_count: int,
) -> ClassificationMetrics:
    """Compute the full protocol metric set for one model on one loader."""
    logits, labels = collect_logits(model, data_loader, device)
    return compute_classification_metrics(logits, labels, number_of_classes, ece_bin_count)


def main() -> int:
    configure_logging()
    argument_parser = argparse.ArgumentParser(
        description="Evaluate a trained checkpoint on the TEST split (once per final model).")
    add_config_argument(argument_parser)
    argument_parser.add_argument("--architecture", required=True, choices=sorted(ARCHITECTURE_REGISTRY))
    argument_parser.add_argument("--checkpoint", required=True, type=Path)
    argument_parser.add_argument(
        "--allow-overwrite", action="store_true",
        help="Re-evaluate even if a test result already exists (use deliberately).")
    arguments = argument_parser.parse_args()

    config: Phase1Config = load_config(arguments.config)
    results_file = config.paths.results_directory / f"{arguments.checkpoint.stem}_test.json"
    if results_file.exists() and not arguments.allow_overwrite:
        logger.error("Test result already exists: %s. The protocol evaluates test once; "
                     "pass --allow-overwrite only if you really must repeat it.", results_file)
        return 1
    if not arguments.checkpoint.is_file():
        logger.error("Checkpoint not found: %s", arguments.checkpoint)
        return 1

    device = resolve_device(config.training.device)
    checkpoint = torch.load(arguments.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["architecture_name"] != arguments.architecture:
        logger.error("Checkpoint was trained as '%s' but --architecture is '%s'.",
                     checkpoint["architecture_name"], arguments.architecture)
        return 1

    quantization_mode = checkpoint["quantization_mode"]
    if (quantization_mode == QUANTIZATION_MODE_WEIGHT_ONLY
            and checkpoint["quantization_config"] != dataclasses.asdict(config.quantization)):
        logger.error("The quantization settings in the config differ from those used in training.")
        return 1

    model = build_model(arguments.architecture, config, load_pretrained_weights=False)
    if quantization_mode == QUANTIZATION_MODE_WEIGHT_ONLY:
        apply_weight_quantization(model, arguments.architecture, config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    test_loader = build_evaluation_loader(config, "test")
    test_metrics = evaluate_model(
        model, test_loader, device, config.dataset.number_of_classes,
        config.evaluation.ece_bin_count)
    logger.info("TEST | %s", format_metrics_summary(test_metrics, config.dataset.class_names))

    results_file.parent.mkdir(parents=True, exist_ok=True)
    with results_file.open("w", encoding="utf-8") as output_file:
        json.dump(
            {
                "architecture": arguments.architecture,
                "checkpoint": str(arguments.checkpoint),
                "split": "test",
                "number_of_samples": len(test_loader.dataset),
                "metrics": dataclasses.asdict(test_metrics),
                "quantization_mode": quantization_mode,
                "stored_size_megabytes": estimate_stored_size_megabytes(model),
            },
            output_file,
            indent=2,
        )
    logger.info("Saved test result to %s", results_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""Train one architecture in FP32 and keep the checkpoint with the best validation score.

The test split is never used here; evaluate.py evaluates it once per final model.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import signal
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List

import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torch import nn
from torch.optim import SGD, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from phase1.configs import Phase1Config, add_config_argument, load_config
from phase1.data_loader import build_data_loaders
from phase1.evaluate import evaluate_model
from phase1.logging_utils import configure_logging
from phase1.metrics import format_metrics_summary
from phase1.model_zoo import ARCHITECTURE_REGISTRY, build_model
from phase1.runtime_utils import resolve_device, set_global_seed
from phase1.int4_quant import (
    QUANTIZATION_MODE_NONE, QUANTIZATION_MODE_WEIGHT_ONLY,
    apply_weight_quantization, estimate_stored_size_megabytes)

logger = logging.getLogger(__name__)


def _atomic_torch_save(payload: object, destination: Path) -> None:
    """Write a checkpoint beside its destination, then atomically replace it."""
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.",
                                         suffix=".tmp", delete=False) as temporary_file:
            temporary_path = Path(temporary_file.name)
        torch.save(payload, temporary_path)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _atomic_json_save(payload: object, destination: Path) -> None:
    """Write history atomically so an interrupted write cannot truncate it."""
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                         prefix=f".{destination.name}.", suffix=".tmp",
                                         delete=False) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(payload, temporary_file, indent=2)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def build_optimizer(model: nn.Module, architecture_name: str, config: Phase1Config) -> Optimizer:
    """SGD with momentum and weight decay; the learning rate depends on the architecture."""
    learning_rates = config.training.learning_rate_by_architecture
    if architecture_name not in learning_rates:
        raise KeyError(f"training.learning_rate_by_architecture has no entry for '{architecture_name}'.")
    return SGD(
        model.parameters(),
        lr=learning_rates[architecture_name],
        momentum=config.training.momentum,
        weight_decay=config.training.weight_decay,
    )


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: Optimizer,
    loss_function: nn.Module,
    device: torch.device,
    log_every_n_batches: int,
    epoch_number: int,
) -> float:
    """Run one pass over the training loader; return the sample-weighted average loss."""
    model.train()
    loss_sum = 0.0
    sample_count = 0

    for batch_index, (images, labels) in enumerate(train_loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(images), labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite loss at epoch {epoch_number}, batch {batch_index}: training diverged. "
                "Try a lower learning rate.")
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * images.size(0)
        sample_count += images.size(0)
        if batch_index % log_every_n_batches == 0:
            logger.info("epoch %d | batch %d/%d | running loss %.4f",
                        epoch_number, batch_index, len(train_loader), loss_sum / sample_count)
    return loss_sum / sample_count


def run_sanity_check(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: Optimizer,
    loss_function: nn.Module,
    device: torch.device,
    steps: int,
    required_loss_ratio: float,
) -> bool:
    """Overfit one fixed batch; a healthy pipeline drives its loss far below the starting value."""
    model.train()
    images, labels = next(iter(train_loader))
    images, labels = images.to(device), labels.to(device)

    initial_loss = None
    final_loss = None
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(images), labels)
        loss.backward()
        optimizer.step()
        if step == 0:
            initial_loss = loss.item()
        final_loss = loss.item()

    loss_ratio = final_loss / initial_loss
    logger.info("Sanity check: loss %.4f -> %.4f over %d steps (ratio %.3f, required <= %.3f)",
                initial_loss, final_loss, steps, loss_ratio, required_loss_ratio)
    return loss_ratio <= required_loss_ratio


def main() -> int:
    configure_logging()
    argument_parser = argparse.ArgumentParser(description="Train one architecture in FP32.")
    add_config_argument(argument_parser)
    argument_parser.add_argument("--architecture", required=True, choices=sorted(ARCHITECTURE_REGISTRY))
    argument_parser.add_argument("--seed", type=int, default=None, help="Overrides experiment.random_seed.")
    argument_parser.add_argument(
        "--continue-from", type=Path, default=None,
        help="Continue weights from a saved checkpoint with a fresh optimizer state.")
    argument_parser.add_argument(
        "--resume", type=Path, default=None,
        help="Resume from a <run>_last.pt checkpoint: restores model, optimizer, scheduler and epoch.")
    argument_parser.add_argument("--sanity-check", action="store_true",
                                 help="Only overfit one batch to verify the pipeline, then exit.")
    argument_parser.add_argument(
        "--quantization", choices=[QUANTIZATION_MODE_NONE, QUANTIZATION_MODE_WEIGHT_ONLY],
        default=QUANTIZATION_MODE_NONE,
        help="'weight_only' trains from scratch under the fake-quantization wrapper.")
    arguments = argument_parser.parse_args()

    if arguments.resume is not None and arguments.continue_from is not None:
        raise ValueError("Use either --resume or --continue-from, not both.")

    config = load_config(arguments.config)
    seed = config.experiment.random_seed if arguments.seed is None else arguments.seed
    architecture_name = arguments.architecture
    device = resolve_device(config.training.device)
    set_global_seed(seed)  # Before model creation so the initial weights are reproducible.

    data_loaders = build_data_loaders(config, random_seed=seed)
    model = build_model(architecture_name, config)
    if arguments.quantization == QUANTIZATION_MODE_WEIGHT_ONLY:
        # Must happen before the optimizer is created so it sees the final modules.
        apply_weight_quantization(model, architecture_name, config)
    model = model.to(device)
    logger.info("Stored model size: %.3f MB", estimate_stored_size_megabytes(model))
    starting_epoch = 1
    continuation_label = ""
    initial_best_score = float("-inf")
    resume_best_checkpoint = None
    if arguments.continue_from is not None:
        if not arguments.continue_from.is_file():
            raise FileNotFoundError(f"Continuation checkpoint not found: {arguments.continue_from}")
        checkpoint = torch.load(arguments.continue_from, map_location="cpu", weights_only=True)
        if checkpoint.get("architecture_name") != architecture_name:
            raise ValueError("Continuation checkpoint architecture does not match --architecture.")
        if checkpoint.get("seed") != seed:
            raise ValueError("Continuation checkpoint seed does not match --seed.")
        model.load_state_dict(checkpoint["model_state_dict"])
        starting_epoch = int(checkpoint["epoch"]) + 1
        initial_best_score = float(
            checkpoint["validation_metrics"][config.training.selection_metric])
        continuation_label = f"_continued_from_epoch{checkpoint['epoch']}"
        logger.warning(
            "Continuing model weights from epoch %d with a fresh optimizer; optimizer state was not saved.",
            checkpoint["epoch"],
        )
    loss_function = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, architecture_name, config)
    if arguments.continue_from is not None:
        # The original optimizer momentum was not checkpointed, so resume cautiously.
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] *= 0.1
        logger.info("Continuation learning rate: %.6g", optimizer.param_groups[0]["lr"])

    pending_scheduler_state = None
    if arguments.resume is not None:
        if not arguments.resume.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {arguments.resume}")
        resume_checkpoint = torch.load(arguments.resume, map_location="cpu", weights_only=False)
        if resume_checkpoint.get("architecture_name") != architecture_name:
            raise ValueError("Resume checkpoint architecture does not match --architecture.")
        if resume_checkpoint.get("seed") != seed:
            raise ValueError("Resume checkpoint seed does not match --seed.")
        if resume_checkpoint.get("quantization_mode") != arguments.quantization:
            raise ValueError("Resume checkpoint quantization mode does not match --quantization.")
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        starting_epoch = int(resume_checkpoint["epoch"]) + 1
        initial_best_score = float(
            resume_checkpoint["validation_metrics"][config.training.selection_metric])
        continuation_label = f"_resumed_from_epoch{resume_checkpoint['epoch']}"
        pending_scheduler_state = resume_checkpoint["scheduler_state_dict"]
        source_best_file = arguments.resume.with_name(
            arguments.resume.name.removesuffix("_last.pt") + "_best.pt")
        if source_best_file.is_file():
            resume_best_checkpoint = torch.load(source_best_file, map_location="cpu", weights_only=True)
            initial_best_score = float(
                resume_best_checkpoint["validation_metrics"][config.training.selection_metric])
        logger.info("Resumed from epoch %d: model, optimizer and scheduler state restored.",
                    resume_checkpoint["epoch"])

    if arguments.sanity_check:
        passed = run_sanity_check(
            model, data_loaders.train, optimizer, loss_function, device,
            config.training.sanity_check_steps, config.training.sanity_check_required_loss_ratio)
        logger.info("Sanity check %s.", "PASSED" if passed else "FAILED")
        return 0 if passed else 1

    remaining_epochs = config.training.epochs - starting_epoch + 1
    if remaining_epochs <= 0:
        raise ValueError(
            f"Checkpoint is already at epoch {starting_epoch - 1}, which reaches configured "
            f"training.epochs={config.training.epochs}. Increase training.epochs to continue."
        )
    scheduler = CosineAnnealingLR(optimizer, T_max=remaining_epochs)
    if pending_scheduler_state is not None:
        scheduler.load_state_dict(pending_scheduler_state)

    precision_tag = (f"int{config.quantization.weight_bit_width}wo"
        if arguments.quantization == QUANTIZATION_MODE_WEIGHT_ONLY else "fp32")
    run_name = f"{architecture_name}_{precision_tag}_seed{seed}{continuation_label}"   
    checkpoint_directory = config.paths.checkpoint_directory
    checkpoint_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_file = checkpoint_directory / f"{run_name}_best.pt"
    history_file = checkpoint_directory / f"{run_name}_history.json"
    shutil.copy(arguments.config, checkpoint_directory / f"{run_name}_config.yaml")  # Reproducibility record

    if arguments.continue_from is not None:
        _atomic_torch_save(checkpoint, checkpoint_file)
    elif resume_best_checkpoint is not None:
        _atomic_torch_save(resume_best_checkpoint, checkpoint_file)

    selection_metric_name = config.training.selection_metric
    best_selection_score = initial_best_score
    training_history: List[Dict[str, object]] = []
    stop_requested = threading.Event()

    def request_graceful_stop(signum, _frame) -> None:
        if not stop_requested.is_set():
            logger.warning("Received %s; finishing the current epoch and saving a resumable checkpoint.",
                           signal.Signals(signum).name)
            stop_requested.set()

    signal.signal(signal.SIGINT, request_graceful_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, request_graceful_stop)

    for epoch_number in range(starting_epoch, config.training.epochs + 1):
        epoch_start_time = time.time()
        learning_rate = optimizer.param_groups[0]["lr"]

        average_train_loss = train_one_epoch(
            model, data_loaders.train, optimizer, loss_function, device,
            config.training.log_every_n_batches, epoch_number)
        scheduler.step()

        validation_metrics = evaluate_model(
            model, data_loaders.validation, device, config.dataset.number_of_classes,
            config.evaluation.ece_bin_count)
        selection_score = getattr(validation_metrics, selection_metric_name)

        is_best_epoch = selection_score > best_selection_score
        if is_best_epoch:
            best_selection_score = selection_score
            _atomic_torch_save(
                {
                    "model_state_dict": model.state_dict(),
                    "architecture_name": architecture_name,
                    "seed": seed,
                    "epoch": epoch_number,
                    "validation_metrics": dataclasses.asdict(validation_metrics),
                    "quantization_mode": arguments.quantization,
                    "quantization_config": dataclasses.asdict(config.quantization),
                },
                checkpoint_file)

        training_history.append({
            "epoch": epoch_number,
            "learning_rate": learning_rate,
            "train_loss": average_train_loss,
            "validation_metrics": dataclasses.asdict(validation_metrics),
            "is_best_epoch": is_best_epoch,
        })
        _atomic_json_save(training_history, history_file)

        _atomic_torch_save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "architecture_name": architecture_name,
                "seed": seed,
                "epoch": epoch_number,
                "validation_metrics": dataclasses.asdict(validation_metrics),
                "quantization_mode": arguments.quantization,
                "quantization_config": dataclasses.asdict(config.quantization),
            },
            checkpoint_directory / f"{run_name}_last.pt")

        logger.info("epoch %d/%d | %.0fs | lr %.5f | train loss %.4f | VAL %s%s",
                    epoch_number, config.training.epochs, time.time() - epoch_start_time,
                    learning_rate, average_train_loss,
                    format_metrics_summary(validation_metrics, config.dataset.class_names),
                    " | NEW BEST" if is_best_epoch else "")
        if stop_requested.is_set():
            logger.info("Stopped cleanly after epoch %d. Resume with --resume %s",
                        epoch_number, checkpoint_directory / f"{run_name}_last.pt")
            break

    logger.info("Finished. Best validation %s=%.4f. Checkpoint: %s",
                selection_metric_name, best_selection_score, checkpoint_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

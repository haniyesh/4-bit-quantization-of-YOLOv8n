"""Dataset and DataLoader construction for OCTMNIST at 224x224.

Training uses a class-balanced weighted sampler and light augmentation;
validation and test are never augmented and never resampled.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from phase1.configs import AugmentationConfig, Phase1Config, load_config, parse_config_path_argument
from phase1.logging_utils import configure_logging

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PixelStatistics:
    """Normalization constants computed from the training split."""
    mean: float
    std: float


@dataclass(frozen=True)
class DataLoaders:
    """The three loaders plus the training class counts (needed later, e.g. for reporting)."""
    train: DataLoader
    validation: DataLoader
    test: DataLoader
    train_class_counts: np.ndarray


def load_pixel_statistics(statistics_file: Path) -> PixelStatistics:
    """Read the normalization constants written by compute_stats.py."""
    if not statistics_file.is_file():
        raise FileNotFoundError(
            f"Pixel statistics not found at {statistics_file}. "
            "Run `python -m phase1.compute_stats` first."
        )
    with statistics_file.open("r", encoding="utf-8") as input_file:
        statistics = json.load(input_file)
    return PixelStatistics(mean=float(statistics["mean"]), std=float(statistics["std"]))


def build_augmentation_pipeline(augmentation_config: AugmentationConfig) -> transforms.Compose:
    """Training-time augmentation, applied on [0, 1] float tensors before normalization."""
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=augmentation_config.horizontal_flip_probability),
        transforms.RandomRotation(degrees=augmentation_config.rotation_degrees),
        # Only brightness and contrast apply to single-channel images (saturation/hue need RGB).
        transforms.ColorJitter(
            brightness=augmentation_config.brightness_jitter,
            contrast=augmentation_config.contrast_jitter,
        ),
    ])


class OCTMNISTDataset(Dataset):
    """One split of OCTMNIST. Returns a normalized (1, H, W) float tensor and an integer label."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        pixel_statistics: PixelStatistics,
        augmentation_pipeline: Optional[transforms.Compose] = None,
    ) -> None:
        if images.ndim != 3:
            raise ValueError(f"Expected images of shape (N, H, W), got {images.shape}.")
        if len(images) != labels.size:
            raise ValueError(f"{len(images)} images but {labels.size} labels.")

        self.images = images
        self.labels = labels.reshape(-1).astype(np.int64)  # (N, 1) -> (N,)
        self.pixel_statistics = pixel_statistics
        self.augmentation_pipeline = augmentation_pipeline

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, sample_index: int):
        # uint8 (H, W) -> float in [0, 1] with an explicit channel dimension (1, H, W).
        image_tensor = torch.from_numpy(self.images[sample_index]).float().div(255.0).unsqueeze(0)

        if self.augmentation_pipeline is not None:
            image_tensor = self.augmentation_pipeline(image_tensor)

        image_tensor = (image_tensor - self.pixel_statistics.mean) / self.pixel_statistics.std
        return image_tensor, int(self.labels[sample_index])


def _seed_worker(worker_id: int) -> None:
    """Seed NumPy and `random` inside each worker so augmentation is reproducible."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _load_split_arrays(config: Phase1Config, split_names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Load requested splits from read-only mmap caches when present.

    Reading arrays out of the compressed NPZ eagerly places every requested split in
    RAM. The adjacent NPY cache lets the OS page only the samples that each batch uses.
    """
    cache_directory = config.paths.dataset_file.resolve().parents[2] / "octmnist_224_cache"
    cache_paths = {name: cache_directory / f"{name}.npy" for name in split_names}
    if all(path.is_file() for path in cache_paths.values()):
        logger.info("Loading dataset splits as read-only memory maps from %s", cache_directory)
        return {name: np.load(path, mmap_mode="r") for name, path in cache_paths.items()}

    logger.warning(
        "Memory-mapped dataset cache is missing under %s; loading requested arrays from %s "
        "into RAM. Create the NPY cache to reduce memory use.",
        cache_directory, config.paths.dataset_file)
    with np.load(config.paths.dataset_file) as dataset_file:
        return {name: dataset_file[name] for name in split_names}


def build_data_loaders(config: Phase1Config, random_seed: Optional[int] = None) -> DataLoaders:
    """Create train/validation/test loaders. `random_seed` overrides the config seed (per-run seeds)."""
    seed = config.experiment.random_seed if random_seed is None else random_seed
    pixel_statistics = load_pixel_statistics(config.paths.dataset_statistics_file)

    arrays = _load_split_arrays(config, (
        "train_images", "train_labels", "val_images", "val_labels", "test_images", "test_labels"))
    train_dataset = OCTMNISTDataset(
        arrays["train_images"], arrays["train_labels"], pixel_statistics,
        augmentation_pipeline=build_augmentation_pipeline(config.augmentation))
    validation_dataset = OCTMNISTDataset(
        arrays["val_images"], arrays["val_labels"], pixel_statistics)
    test_dataset = OCTMNISTDataset(
        arrays["test_images"], arrays["test_labels"], pixel_statistics)

    # Each sample is weighted by 1 / (size of its class), so rare classes are drawn more often.
    train_class_counts = np.bincount(
        train_dataset.labels, minlength=config.dataset.number_of_classes)
    per_sample_weights = (1.0 / train_class_counts)[train_dataset.labels]
    balanced_sampler = WeightedRandomSampler(
        weights=torch.as_tensor(per_sample_weights, dtype=torch.double),
        num_samples=len(train_dataset),  # Keeps the epoch length equal to the train split size.
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )

    shared_options = dict(
        batch_size=config.loader.batch_size,
        num_workers=config.loader.number_of_workers,
        pin_memory=config.loader.pin_memory,
        worker_init_fn=_seed_worker,
    )
    if config.loader.number_of_workers > 0:
        # Limit queued batches so worker processes do not inflate RAM usage.
        shared_options["prefetch_factor"] = 1
    train_loader = DataLoader(
        train_dataset,
        sampler=balanced_sampler,
        drop_last=True,
        persistent_workers=config.loader.number_of_workers > 0,
        generator=torch.Generator().manual_seed(seed),  # Controls the workers' base seed.
        **shared_options,
    )
    validation_loader = DataLoader(validation_dataset, shuffle=False, **shared_options)
    test_loader = DataLoader(test_dataset, shuffle=False, **shared_options)

    logger.info("Built loaders (seed=%d, batch_size=%d, train class counts=%s)",
                seed, config.loader.batch_size, train_class_counts.tolist())
    return DataLoaders(train_loader, validation_loader, test_loader, train_class_counts)


def build_evaluation_loader(config: Phase1Config, split: str = "test") -> DataLoader:
    """Build an unaugmented, non-resampled loader for the validation or test split."""
    split_keys = {"validation": "val", "val": "val", "test": "test"}
    if split not in split_keys:
        raise ValueError("Evaluation split must be 'validation', 'val', or 'test'.")

    pixel_statistics = load_pixel_statistics(config.paths.dataset_statistics_file)
    image_key = f"{split_keys[split]}_images"
    label_key = f"{split_keys[split]}_labels"
    arrays = _load_split_arrays(config, (image_key, label_key))
    dataset = OCTMNISTDataset(arrays[image_key], arrays[label_key], pixel_statistics)

    loader_options = {}
    if config.loader.number_of_workers > 0:
        loader_options["prefetch_factor"] = 1
    return DataLoader(
        dataset,
        batch_size=config.loader.batch_size,
        shuffle=False,
        num_workers=config.loader.number_of_workers,
        pin_memory=config.loader.pin_memory,
        worker_init_fn=_seed_worker,
        **loader_options,
    )


def main() -> int:
    """Smoke test: batch shape, normalization sanity, and class balance of the sampler."""
    configure_logging()
    config = load_config(parse_config_path_argument("Smoke-test the Phase 1 data loaders."))
    data_loaders = build_data_loaders(config)

    first_images, first_labels = next(iter(data_loaders.train))
    logger.info("Batch images: shape=%s dtype=%s | labels: shape=%s",
                tuple(first_images.shape), first_images.dtype, tuple(first_labels.shape))
    logger.info("Normalized batch mean=%.3f std=%.3f (expected: near 0 and 1)",
                first_images.mean().item(), first_images.std().item())

    class_occurrence_counts = torch.zeros(config.dataset.number_of_classes)
    for batch_number, (_, batch_labels) in enumerate(data_loaders.train):
        class_occurrence_counts += torch.bincount(
            batch_labels, minlength=config.dataset.number_of_classes)
        if batch_number + 1 >= config.loader.smoke_test_batches:
            break
    class_fractions = class_occurrence_counts / class_occurrence_counts.sum()
    for class_name, fraction in zip(config.dataset.class_names, class_fractions):
        logger.info("Sampler fraction for %-7s: %.3f (ideal: %.3f)",
                    class_name, fraction, 1 / config.dataset.number_of_classes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations
import logging
from typing import List

import numpy as np

from phase1.configs import DatasetConfig, load_config, parse_config_path_argument
from phase1.logging_utils import configure_logging

logger = logging.getLogger(__name__)

def validate_split(
    split_name: str,
    images: np.ndarray,
    labels: np.ndarray,
    dataset_config: DatasetConfig,
) -> List[str]:
    """Return a list of human-readable problems found in one split (empty list = valid)."""
    problems: List[str] = []
    expected_count = dataset_config.expected_split_sizes[split_name]
    expected_shape = (expected_count, dataset_config.image_height, dataset_config.image_width)

    if images.shape != expected_shape:
        problems.append(f"{split_name}: image shape {images.shape}, expected {expected_shape}.")
    if images.dtype != np.uint8:
        problems.append(f"{split_name}: image dtype {images.dtype}, expected uint8.")
    if labels.size != expected_count:
        problems.append(f"{split_name}: {labels.size} labels, expected {expected_count}.")
        return problems  # Class counts below would be meaningless.

    flat_labels = labels.reshape(-1)
    if flat_labels.min() < 0 or flat_labels.max() >= dataset_config.number_of_classes:
        problems.append(f"{split_name}: labels fall outside [0, {dataset_config.number_of_classes - 1}].")
        return problems

    class_counts = np.bincount(flat_labels, minlength=dataset_config.number_of_classes)
    for class_name, class_count in zip(dataset_config.class_names, class_counts):
        logger.info("%-5s | %-7s | %7d images", split_name, class_name, class_count)

    if split_name == "test":
        for class_name, class_count in zip(dataset_config.class_names, class_counts):
            if class_count != dataset_config.expected_test_samples_per_class:
                problems.append(
                    f"test: class {class_name} has {class_count} samples, "
                    f"expected {dataset_config.expected_test_samples_per_class}."
                )
    if split_name == "train":
        imbalance_ratio = class_counts.max() / class_counts.min()
        logger.info("train | class imbalance ratio (max/min): %.2fx", imbalance_ratio)

    return problems


def main() -> int:
    configure_logging()
    config = load_config(parse_config_path_argument("Validate the downloaded OCTMNIST file."))

    all_problems: List[str] = []
    with np.load(config.paths.dataset_file) as dataset_file:
        for split_name in ("train", "val", "test"):
            all_problems += validate_split(
                split_name,
                dataset_file[f"{split_name}_images"],
                dataset_file[f"{split_name}_labels"],
                config.dataset,
            )

    if all_problems:
        for problem in all_problems:
            logger.error(problem)
        return 1
    logger.info("Dataset validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

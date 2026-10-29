"""Typed and validated configuration for Phase 1.

Every tunable parameter lives in a YAML file (see configs/phase1.yaml). This module
parses that file into immutable dataclasses and fails early, with a readable message,
when a key is missing, unknown, or has an invalid value.
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Tuple, Type, TypeVar

import yaml

# Default location of the configuration file, relative to the current working directory.
DEFAULT_CONFIG_PATH = Path("configs/phase1.yaml")

SectionType = TypeVar("SectionType")


class ConfigurationError(ValueError):
    """Raised when the configuration file has missing keys, unknown keys, or invalid values."""


@dataclass(frozen=True)
class ExperimentConfig:
    random_seed: int


@dataclass(frozen=True)
class PathsConfig:
    dataset_file: Path
    dataset_statistics_file: Path
    checkpoint_directory: Path
    results_directory: Path


@dataclass(frozen=True)
class DatasetConfig:
    class_names: Tuple[str, ...]
    image_height: int
    image_width: int
    expected_split_sizes: Mapping[str, int]
    expected_test_samples_per_class: int
    reference_pixel_mean: float
    reference_pixel_std: float
    reference_tolerance: float
    statistics_chunk_size: int

    @property
    def number_of_classes(self) -> int:
        return len(self.class_names)


@dataclass(frozen=True)
class AugmentationConfig:
    horizontal_flip_probability: float
    rotation_degrees: float
    brightness_jitter: float
    contrast_jitter: float


@dataclass(frozen=True)
class LoaderConfig:
    batch_size: int
    number_of_workers: int
    pin_memory: bool
    smoke_test_batches: int

@dataclass(frozen =True)
class ModelConfig:
    input_channels:int
    smoke_test_batch_size:int
    pretrained:Mapping[str,bool]


@dataclass(frozen=True)
class TrainingConfig:
    device: str
    epochs: int
    learning_rate_by_architecture: Mapping[str, float]
    momentum: float
    weight_decay: float
    sanity_check_steps: int
    sanity_check_required_loss_ratio: float
    log_every_n_batches: int
    selection_metric: str


@dataclass(frozen=True)
class EvaluationConfig:
    ece_bin_count: int


@dataclass(frozen=True)
class QuantizationConfig:
    weight_bit_width: int
    straight_through_leak_coefficient: float
    scale_epsilon: float


@dataclass(frozen=True)
class Phase1Config:
    experiment: ExperimentConfig
    paths: PathsConfig
    dataset: DatasetConfig
    augmentation: AugmentationConfig
    loader: LoaderConfig
    models:ModelConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    quantization: QuantizationConfig



def _build_section(
    section_class: Type[SectionType],
    raw_config: Mapping[str, Any],
    section_name: str,
) -> SectionType:
    """Build one dataclass from its YAML section, rejecting missing and unknown keys."""
    section_values = raw_config.get(section_name)
    if not isinstance(section_values, Mapping):
        raise ConfigurationError(f"Section '{section_name}' is missing or is not a mapping.")

    expected_keys = {dataclass_field.name for dataclass_field in dataclasses.fields(section_class)}
    provided_keys = set(section_values)
    missing_keys = expected_keys - provided_keys
    unknown_keys = provided_keys - expected_keys
    if missing_keys or unknown_keys:
        raise ConfigurationError(
            f"Section '{section_name}': missing keys {sorted(missing_keys)}, "
            f"unknown keys {sorted(unknown_keys)}."
        )
    return section_class(**section_values)


def _validate_config(config: Phase1Config) -> None:
    """Check value ranges and cross-field consistency; report every problem at once."""
    problems = []

    if config.loader.batch_size <= 0:
        problems.append("loader.batch_size must be positive.")
    if config.loader.number_of_workers < 0:
        problems.append("loader.number_of_workers must be >= 0.")
    if config.loader.smoke_test_batches <= 0:
        problems.append("loader.smoke_test_batches must be positive.")
    if config.training.epochs <= 0 or config.training.sanity_check_steps <= 0:
        problems.append("training.epochs and training.sanity_check_steps must be positive.")
    if config.training.log_every_n_batches <= 0:
        problems.append("training.log_every_n_batches must be positive.")
    if config.evaluation.ece_bin_count <= 0:
        problems.append("evaluation.ece_bin_count must be positive.")
    augmentation = config.augmentation
    if not 0.0 <= augmentation.horizontal_flip_probability <= 1.0:
        problems.append("augmentation.horizontal_flip_probability must be in [0, 1].")
    if augmentation.rotation_degrees < 0:
        problems.append("augmentation.rotation_degrees must be >= 0.")
    for jitter_name in ("brightness_jitter", "contrast_jitter"):
        if not 0.0 <= getattr(augmentation, jitter_name) <= 1.0:
            problems.append(f"augmentation.{jitter_name} must be in [0, 1].")

    dataset = config.dataset
    if not dataset.class_names or len(set(dataset.class_names)) != len(dataset.class_names):
        problems.append("dataset.class_names must be non-empty and contain unique names.")
    if set(dataset.expected_split_sizes) != {"train", "val", "test"}:
        problems.append("dataset.expected_split_sizes must have exactly the keys train, val, test.")
    if dataset.image_height <= 0 or dataset.image_width <= 0:
        problems.append("dataset.image_height and dataset.image_width must be positive.")
    if dataset.statistics_chunk_size <= 0:
        problems.append("dataset.statistics_chunk_size must be positive.")
    if dataset.reference_tolerance <= 0:
        problems.append("dataset.reference_tolerance must be positive.")
    models = config.models
    if models.input_channels <= 0:
        problems.append("models.input_channels must be positive.")
    if models.smoke_test_batch_size < 2:
        problems.append("models.smoke_test_batch_size must be >= 2 (BatchNorm needs more than one sample).")
    if not all(isinstance(flag, bool) for flag in models.pretrained.values()):
        problems.append("models.pretrained values must be true or false.")
    quantization = config.quantization
    if not 2 <= quantization.weight_bit_width <= 8:
        problems.append("quantization.weight_bit_width must be between 2 and 8.")
    if quantization.straight_through_leak_coefficient < 0:
        problems.append("quantization.straight_through_leak_coefficient must be >= 0.")
    if not isinstance(quantization.scale_epsilon, float) or quantization.scale_epsilon <= 0:
        problems.append("quantization.scale_epsilon must be a positive number (write 1.0e-8, not 1e-8).")
    if problems:
        raise ConfigurationError("Invalid configuration:\n  - " + "\n  - ".join(problems))

def load_config(config_path: str | Path) -> Phase1Config:
    """Load, resolve and validate the configuration file.

    Relative paths in the "paths" section are resolved against the project root,
    which is the parent directory of the folder containing the configuration file.
    """
    config_path = Path(config_path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file)
    if not isinstance(raw_config, Mapping):
        raise ConfigurationError("The configuration file must contain a YAML mapping.")

    known_sections = {"experiment", "paths", "dataset", "augmentation", "loader", "models",
                      "training", "evaluation", "quantization"}
    unknown_sections = set(raw_config) - known_sections
    if unknown_sections:
        raise ConfigurationError(f"Unknown top-level sections: {sorted(unknown_sections)}")

    project_root = config_path.parent.parent

    paths = _build_section(PathsConfig, raw_config, "paths")
    resolved_paths = PathsConfig(**{
        dataclass_field.name: project_root / getattr(paths, dataclass_field.name)
        for dataclass_field in dataclasses.fields(paths)
    })

    dataset = _build_section(DatasetConfig, raw_config, "dataset")
    dataset = dataclasses.replace(dataset, class_names=tuple(dataset.class_names))

    config = Phase1Config(
        experiment=_build_section(ExperimentConfig, raw_config, "experiment"),
        paths=resolved_paths,
        dataset=dataset,
        augmentation=_build_section(AugmentationConfig, raw_config, "augmentation"),
        loader=_build_section(LoaderConfig, raw_config, "loader"),
        models=_build_section(ModelConfig, raw_config, "models"),
        training=_build_section(TrainingConfig, raw_config, "training"),
        evaluation=_build_section(EvaluationConfig, raw_config, "evaluation"),
        quantization=_build_section(QuantizationConfig, raw_config, "quantization"),
    )
    _validate_config(config)
    return config


def parse_config_path_argument(description: str) -> Path:
    """Parse the shared `--config` command-line argument used by every Phase 1 script."""
    argument_parser = argparse.ArgumentParser(description=description)
    argument_parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the YAML configuration file (default: %(default)s).",
    )
    return argument_parser.parse_args().config


def add_config_argument(argument_parser: argparse.ArgumentParser) -> None:
    """Add the shared ``--config`` option to an existing command-line parser."""
    argument_parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the YAML configuration file (default: %(default)s).",
    )
@dataclass(frozen=True)
class QuantizationConfig:
    weight_bit_width: int
    straight_through_leak_coefficient: float
    scale_epsilon: float

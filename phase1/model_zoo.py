from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping

import torch
import torchvision
from torch import nn

from phase1.configs import Phase1Config, load_config, parse_config_path_argument
from phase1.logging_utils import configure_logging

logger = logging.getLogger(__name__)

@dataclass(frozen =True)
class ArchitectureInfo:
    """Structural facts about one architecture (these are code facts, not tunable parameters)."""
    name: str
    role: str                    # "student" or "teacher"
    constructor_name: str        # Function name inside torchvision.models
    first_convolution_path: str  # Module path of the first convolution (excluded from INT4 later)
    head_path: str               # Module path of the final classification layer
ARCHITECTURE_REGISTRY: Mapping[str, ArchitectureInfo] = {
    "resnet18": ArchitectureInfo(
        name="resnet18", role="student", constructor_name="resnet18",
        first_convolution_path="conv1", head_path="fc"),
    
    "resnet50": ArchitectureInfo(
        name="resnet50", role="teacher", constructor_name="resnet50",
        first_convolution_path="conv1", head_path="fc"),
    "vit_b_16": ArchitectureInfo(
        name="vit_b_16", role="teacher", constructor_name="vit_b_16",
        first_convolution_path="conv_proj", head_path="heads.head"),
}
def replace_submodule(model: nn.Module, module_path: str, new_module: nn.Module) -> None:
    """Replace the submodule at a dotted path (e.g. 'features.0.0') with `new_module`."""
    parent_path, _, child_name = module_path.rpartition(".")
    parent_module = model.get_submodule(parent_path) if parent_path else model
    parent_module.add_module(child_name, new_module)


def _build_input_adapted_convolution(
    original_convolution: nn.Conv2d,
    input_channels: int,
    keep_pretrained_weights: bool,
) -> nn.Conv2d:
    """Copy a convolution but change its number of input channels (RGB -> grayscale)."""
    adapted_convolution = nn.Conv2d(
        in_channels=input_channels,
        out_channels=original_convolution.out_channels,
        kernel_size=original_convolution.kernel_size,
        stride=original_convolution.stride,
        padding=original_convolution.padding,
        dilation=original_convolution.dilation,
        groups=original_convolution.groups,
        bias=original_convolution.bias is not None,
    )
    if keep_pretrained_weights:
        with torch.no_grad():
            # Summing the three RGB filters gives the response a pretrained filter would
            # produce for a grayscale image replicated on three channels.
            adapted_convolution.weight.copy_(original_convolution.weight.sum(dim=1, keepdim=True))
            if original_convolution.bias is not None:
                adapted_convolution.bias.copy_(original_convolution.bias)
    return adapted_convolution
def build_model(
    architecture_name: str,
    config: Phase1Config,
    load_pretrained_weights: bool | None = None,
) -> nn.Module:
    """Build one architecture with a single-channel input and a head sized to the class count."""
    if architecture_name not in ARCHITECTURE_REGISTRY:
        raise KeyError(
            f"Unknown architecture '{architecture_name}'. Available: {sorted(ARCHITECTURE_REGISTRY)}")
    if architecture_name not in config.models.pretrained:
        raise KeyError(f"models.pretrained has no entry for '{architecture_name}' in the configuration.")

    specification = ARCHITECTURE_REGISTRY[architecture_name]
    use_pretrained_weights = (
        config.models.pretrained[architecture_name]
        if load_pretrained_weights is None else load_pretrained_weights
    )
    if use_pretrained_weights and config.models.input_channels != 1:
        raise ValueError("Pretrained weight adaptation is only implemented for input_channels == 1.")

    torchvision_constructor = getattr(torchvision.models, specification.constructor_name)
    model = torchvision_constructor(weights="DEFAULT" if use_pretrained_weights else None)

    original_first_convolution = model.get_submodule(specification.first_convolution_path)
    if not isinstance(original_first_convolution, nn.Conv2d):
        raise TypeError(f"{architecture_name}: '{specification.first_convolution_path}' is not a Conv2d.")
    replace_submodule(
        model,
        specification.first_convolution_path,
        _build_input_adapted_convolution(
            original_first_convolution, config.models.input_channels, use_pretrained_weights),
    )

    original_head = model.get_submodule(specification.head_path)
    if not isinstance(original_head, nn.Linear):
        raise TypeError(f"{architecture_name}: '{specification.head_path}' is not a Linear layer.")
    replace_submodule(
        model,
        specification.head_path,
        nn.Linear(original_head.in_features, config.dataset.number_of_classes),
    )

    logger.info("Built %s (role=%s, pretrained=%s)",
                architecture_name, specification.role, use_pretrained_weights)
    return model
def count_parameters(model: nn.Module) -> int:
    """Total number of parameters (all are trainable in Phase 1)."""
    return sum(parameter.numel() for parameter in model.parameters())


def main() -> int:
    """Smoke test: every architecture builds, produces the right output shape, and trains (gradients flow)."""
    configure_logging()
    config = load_config(parse_config_path_argument("Smoke-test every architecture in the model zoo."))

    random_images = torch.randn(
        config.models.smoke_test_batch_size, config.models.input_channels,
        config.dataset.image_height, config.dataset.image_width)
    expected_output_shape = (config.models.smoke_test_batch_size, config.dataset.number_of_classes)

    failure_count = 0
    for architecture_name, specification in ARCHITECTURE_REGISTRY.items():
        model = build_model(architecture_name, config)
        model.train()

        logits = model(random_images)
        if tuple(logits.shape) != expected_output_shape:
            logger.error("%s: output shape %s, expected %s",
                         architecture_name, tuple(logits.shape), expected_output_shape)
            failure_count += 1
            continue

        # Backward pass: confirms gradients reach the very first layer.
        logits.sum().backward()
        first_convolution = model.get_submodule(specification.first_convolution_path)
        gradient_reaches_input = (
            first_convolution.weight.grad is not None
            and first_convolution.weight.grad.abs().sum().item() > 0)
        if not gradient_reaches_input:
            logger.error("%s: no gradient reached the first convolution.", architecture_name)
            failure_count += 1
            continue

        convolution_layer_count = sum(isinstance(module, nn.Conv2d) for module in model.modules())
        logger.info("%-20s role=%-7s parameters=%11d first_conv_in_channels=%d conv_layers=%d",
                    architecture_name, specification.role, count_parameters(model),
                    first_convolution.in_channels, convolution_layer_count)

    return 1 if failure_count else 0


if __name__ == "__main__":
    raise SystemExit(main())

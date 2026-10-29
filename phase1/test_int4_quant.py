"""Unit tests for weight-only fake quantization. Run with `python -m pytest phase1/test_int4_quant.py -v`."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path

import pytest
import torch
from torch import nn

from phase1.configs import load_config
from phase1.int4_quant import (
    FakeQuantizedConv2d, apply_weight_quantization, estimate_stored_size_megabytes,
    fake_quantize_weight, quantization_level_range)
from phase1.model_zoo import build_model


@pytest.fixture(scope="module")
def config():
    return load_config(Path(__file__).resolve().parents[1] / "configs" / "phase1.yaml")


def _random_weight(requires_grad: bool = False) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(16, 8, 3, 3, requires_grad=requires_grad)


def _per_channel_scale(weight: torch.Tensor, highest_level: int) -> torch.Tensor:
    return weight.detach().abs().amax(dim=(1, 2, 3), keepdim=True) / highest_level


def _weight_gradient(weight_values, upstream_gradient, quantization_config) -> torch.Tensor:
    weight = weight_values.clone().requires_grad_(True)
    fake_quantize_weight(weight, quantization_config).backward(upstream_gradient)
    return weight.grad


def test_each_channel_uses_at_most_two_to_the_bits_levels(config):
    quantized = fake_quantize_weight(_random_weight(), config.quantization)
    maximum_levels = 2 ** config.quantization.weight_bit_width
    for channel_weights in quantized:
        assert torch.unique(channel_weights).numel() <= maximum_levels


def test_quantized_values_lie_on_the_integer_grid(config):
    weight = _random_weight()
    lowest_level, highest_level = quantization_level_range(config.quantization.weight_bit_width)
    integer_levels = fake_quantize_weight(weight, config.quantization) / _per_channel_scale(weight, highest_level)
    assert torch.allclose(integer_levels, integer_levels.round(), atol=1e-4)
    # Division by the per-channel FP32 scale can place endpoints a few ulps outside the range.
    assert integer_levels.min() >= lowest_level - 1e-4
    assert integer_levels.max() <= highest_level + 1e-4


def test_rounding_error_is_at_most_half_a_quantization_step(config):
    weight = _random_weight()
    _, highest_level = quantization_level_range(config.quantization.weight_bit_width)
    scale = _per_channel_scale(weight, highest_level)
    quantization_error = (fake_quantize_weight(weight, config.quantization) - weight).abs()
    assert torch.all(quantization_error <= scale / 2 + 1e-6)


def test_gradient_is_straight_through_when_leak_is_zero(config):
    quantization_config = dataclasses.replace(config.quantization, straight_through_leak_coefficient=0.0)
    weight = _random_weight()
    upstream_gradient = torch.randn_like(weight)
    _, highest_level = quantization_level_range(quantization_config.weight_bit_width)
    # Float rounding can push a channel's largest weight a hair past the top level, where clamp
    # blocks the gradient; compare only the elements that are not clipped.
    # Exclude the endpoint, where FP32 rounding may make clamp treat a nominally in-range
    # maximum as clipped by a few ulps.
    unclipped = (weight / _per_channel_scale(weight, highest_level)).abs() < highest_level - 1e-5

    gradient = _weight_gradient(weight, upstream_gradient, quantization_config)
    assert torch.allclose(gradient[unclipped], upstream_gradient[unclipped], rtol=1e-4, atol=1e-6)


def test_leak_term_matches_the_protocol_formula(config):
    weight = _random_weight()
    upstream_gradient = torch.randn_like(weight)
    leak = 0.05
    without_leak = dataclasses.replace(config.quantization, straight_through_leak_coefficient=0.0)
    with_leak = dataclasses.replace(config.quantization, straight_through_leak_coefficient=leak)
    _, highest_level = quantization_level_range(config.quantization.weight_bit_width)

    scale = _per_channel_scale(weight, highest_level)
    scaled_weight = weight / scale
    unclipped = scaled_weight.abs() <= highest_level
    expected_difference = leak * (scaled_weight - scaled_weight.round()) / scale

    actual_difference = (_weight_gradient(weight, upstream_gradient, with_leak)
                         - _weight_gradient(weight, upstream_gradient, without_leak))
    assert torch.allclose(
        actual_difference[unclipped], expected_difference[unclipped], rtol=1e-3, atol=1e-5)


def test_all_zero_channel_produces_no_nan(config):
    weight = _random_weight()
    weight[0] = 0.0
    quantized = fake_quantize_weight(weight, config.quantization)
    assert torch.isfinite(quantized).all()
    assert torch.all(quantized[0] == 0)


def test_all_convolutions_except_the_first_are_wrapped(config):
    model = build_model("resnet18", config)
    report = apply_weight_quantization(model, "resnet18", config)

    assert report.skipped_layer_names == ("conv1",)
    assert len(report.quantized_layer_names) == 19   # ResNet-18 has 20 convolutions in total
    assert type(model.conv1) is nn.Conv2d
    assert sum(isinstance(module, FakeQuantizedConv2d) for module in model.modules()) == 19


def test_wrapped_model_equals_model_with_prequantized_weights(config):
    torch.manual_seed(0)
    reference_model = build_model("resnet18", config).eval()
    wrapped_model = copy.deepcopy(reference_model)
    apply_weight_quantization(wrapped_model, "resnet18", config)

    prequantized_model = copy.deepcopy(reference_model)
    with torch.no_grad():
        for name, module in prequantized_model.named_modules():
            if isinstance(module, nn.Conv2d) and name != "conv1":
                module.weight.copy_(fake_quantize_weight(module.weight, config.quantization))

    input_images = torch.randn(2, config.models.input_channels,
                               config.dataset.image_height, config.dataset.image_width)
    with torch.no_grad():
        assert torch.allclose(wrapped_model(input_images), prequantized_model(input_images), atol=1e-5)


def test_int4_stored_size_is_about_eight_times_smaller_than_fp32(config):
    int4_config = dataclasses.replace(
        config, quantization=dataclasses.replace(config.quantization, weight_bit_width=4))
    model = build_model("resnet18", config)
    fp32_size = estimate_stored_size_megabytes(model)
    apply_weight_quantization(model, "resnet18", int4_config)
    int4_size = estimate_stored_size_megabytes(model)
    assert 7.0 < fp32_size / int4_size < 8.5


def test_model_without_convolutions_to_quantize_is_rejected(config):
    model = build_model("vit_b_16", config, load_pretrained_weights=False)
    with pytest.raises(ValueError):
        apply_weight_quantization(model, "vit_b_16", config)

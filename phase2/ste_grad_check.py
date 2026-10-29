"""Run on any machine with torch: checks which tensors get gradient through the quantizer."""
import torch

torch.manual_seed(0)


def engine_v15(weights, grid_shift, bits=4):          # copied verbatim from the engine
    qmax = 2 ** (bits - 1) - 1
    scale = (weights.abs().amax(dim=(1, 2, 3), keepdim=True) / qmax).clamp_min(1e-8)
    scaled = weights / scale + grid_shift
    rounded_with_ste = torch.round(scaled) + (scaled - torch.round(scaled)).detach()
    return (rounded_with_ste - grid_shift) * scale


def correct_ste(weights, grid_shift, bits=4):          # standard STE, same forward value
    qmax = 2 ** (bits - 1) - 1
    scale = (weights.abs().amax(dim=(1, 2, 3), keepdim=True) / qmax).clamp_min(1e-8)
    scaled = (weights / scale + grid_shift).clamp(-qmax - 1, qmax)
    rounded_with_ste = scaled + (torch.round(scaled) - scaled).detach()
    return (rounded_with_ste - grid_shift) * scale


for name, fn in [("engine v15", engine_v15), ("correct STE", correct_ste)]:
    w = torch.randn(4, 3, 3, 3, requires_grad=True)
    mu = torch.zeros(4, 1, 1, 1, requires_grad=True)
    out = fn(w, mu)
    (out * torch.randn_like(out)).sum().backward()     # arbitrary downstream loss
    per_channel_nonzero = (w.grad.abs() > 0).flatten(1).sum(1).tolist()
    print(f"{name:12s} | weights with nonzero grad per channel (of 27): {per_channel_nonzero}"
          f" | mu grad: {mu.grad.flatten().abs().max().item():.4f}")
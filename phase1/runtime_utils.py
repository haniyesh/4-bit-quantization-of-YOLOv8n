"""Small helpers for reproducible training and device selection."""

from __future__ import annotations

import random
from typing import Union

import numpy as np
import torch


def resolve_device(requested: Union[str, torch.device] = "auto") -> torch.device:
    """Resolve ``auto`` to CUDA when available, otherwise use the requested device."""
    if isinstance(requested, torch.device):
        device = requested
    elif requested == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but CUDA is not available.")
    return device


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

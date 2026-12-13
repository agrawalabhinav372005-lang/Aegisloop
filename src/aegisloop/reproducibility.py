"""Seed the random number generators used by CPU experiments."""

import random

import numpy as np
import torch

from aegisloop.config import validate_seed


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Reset Python, NumPy's global RNG, and PyTorch, and set determinism mode."""
    validate_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)

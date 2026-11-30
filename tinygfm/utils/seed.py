"""Deterministic seeding for reproducible experiments."""

import random
from typing import Optional

import numpy as np


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Fix random, numpy and torch seeds for full reproducibility.

    Args:
        seed: Integer seed value.
        deterministic: If True, set torch to deterministic mode (may slow training).
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass  # torch optional at import time; tests without GPU still pass


def get_seed_from_run(base_seed: int, run_index: int) -> int:
    """Derive a unique seed for each run in a multi-seed sweep.

    Uses a simple multiplicative hash so seeds are spread across the integer range.

    Args:
        base_seed: The experiment base seed.
        run_index: Zero-based run index (0, 1, 2, …).

    Returns:
        Deterministic integer seed for this run.
    """
    return (base_seed * 6364136223846793005 + run_index) & 0xFFFFFFFF

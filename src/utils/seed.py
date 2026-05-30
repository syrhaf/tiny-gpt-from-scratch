"""Reproducibility helpers."""

import random

import torch


def set_seed(seed: int) -> None:
    """Set random seeds used by Python and PyTorch."""

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


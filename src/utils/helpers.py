"""
General utility functions for DPO training.

Provides seed setting, logging setup, parameter counting,
and other common operations.
"""

import logging
import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility across all libraries.

    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
) -> None:
    """Configure logging with a consistent format.

    Args:
        level: Logging level (e.g., ``logging.INFO``).
        log_file: Optional file path to write logs.
    """
    fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler()]

    if log_file:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(level=level, format=fmt, handlers=handlers, force=True)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count model parameters.

    Args:
        model: PyTorch model.

    Returns:
        Dictionary with ``total``, ``trainable``, and ``frozen`` counts.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable

    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
    }


def format_params(count: int) -> str:
    """Format a parameter count into a human-readable string.

    Args:
        count: Number of parameters.

    Returns:
        Formatted string (e.g., "7.0B", "125.0M", "768.0K").
    """
    if count >= 1e9:
        return f"{count / 1e9:.1f}B"
    if count >= 1e6:
        return f"{count / 1e6:.1f}M"
    if count >= 1e3:
        return f"{count / 1e3:.1f}K"
    return str(count)

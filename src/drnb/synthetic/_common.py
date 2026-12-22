"""Shared contracts for synthetic data."""

import numpy as np
import pandas as pd

type Sample = tuple[np.ndarray, pd.DataFrame]


def check_counts(**counts: int) -> None:
    for name, value in counts.items():
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")


def check_scales(**scales: float) -> None:
    for name, value in scales.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")


def shuffled(rng: np.random.Generator, x: np.ndarray, **columns: np.ndarray) -> Sample:
    """Apply the same AnchorMap permutation to samples and their ground truth."""
    order = rng.permutation(len(x))
    return x.astype(np.float32, copy=False)[order], pd.DataFrame(
        {name: values[order] for name, values in columns.items()}
    )

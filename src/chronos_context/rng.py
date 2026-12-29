"""The one place where randomness is created."""

from __future__ import annotations

import numpy as np
import torch


def rng(seed: int, *stream: int) -> np.random.Generator:
    """A NumPy generator for ``seed``; extra integers select independent streams of the same seed."""
    return np.random.default_rng([seed, *stream])


def torch_rng(seed: int) -> torch.Generator:
    """A CPU torch generator for ``seed``."""
    return torch.Generator().manual_seed(seed)

"""Model-free reference: how often does a short fact survive position-based eviction?"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import numpy.typing as npt

from chronos_context import mbb
from chronos_context.rng import rng

RATIOS: Final = (0.15, 0.25, 0.35, 0.5, 0.75, 1.0)
LENGTH: Final = 1024
FACT: Final = 8
SINKS: Final = 4


def kept(policy: str, budget: int, gen: np.random.Generator) -> npt.NDArray[np.bool_]:
    """Which of ``LENGTH`` positions a policy still holds after reading everything."""
    out = np.zeros(LENGTH, dtype=np.bool_)
    if policy == "random":
        out[gen.choice(LENGTH, size=budget, replace=False)] = True
    else:
        sinks = min(SINKS, budget) if policy == "sinks" else 0
        out[:sinks] = True
        out[LENGTH - (budget - sinks) :] = True
    return out


def survival(policy: str, ratio: float, n: int, seed: int) -> npt.NDArray[np.float64]:
    """Fraction of a fact's tokens that survive, for ``n`` uniformly placed facts."""
    scores = np.empty(n)
    for i in range(n):
        gen = rng(seed, i)
        at = int(gen.integers(0, LENGTH - FACT + 1))
        scores[i] = kept(policy, round(ratio * LENGTH), gen)[at : at + FACT].mean()
    return scores


def bench(n: int, seed: int, command: str) -> dict[str, Any]:
    """MBB document of the three position-based policies."""
    names = {"recent": "recent_window", "sinks": "baseline:sinks_and_recent", "random": "baseline:random"}
    runs = [
        {
            "method": name,
            "points": [mbb.point(round(100 * r), survival(policy, r, n, seed), seed) for r in RATIOS],
        }
        for policy, name in names.items()
    ]
    return mbb.document("fact_survival", "surviving_fraction", runs, seed, command)

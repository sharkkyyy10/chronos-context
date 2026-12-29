"""The benchmark: every method on every task at every cache size."""

from __future__ import annotations

import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import torch

from chronos_context import mbb
from chronos_context.eval import Outcome, budget_for, run
from chronos_context.model import Model
from chronos_context.policy import METHODS
from chronos_context.rng import rng
from chronos_context.tasks import INSTRUCTIONS, KINDS, TASKS, examples
from chronos_context.train import load

RATIOS: Final = (0.15, 0.25, 0.35, 0.5, 0.75, 1.0)
CHUNK: Final = 25
SOLVED: Final = 0.9  # a kind of instruction counts as learned if the full cache reaches this
FULL_CACHE: Final = "merge_naive"  # at ratio 1 nothing is ever removed, so any method gives the same run

LABELS: Final = {
    "ours": "ours",
    "merge_protect": "ablation:no_restore",
    "merge_restore": "ablation:no_protection",
    "merge_window": "ablation:window_only",
    "merge_naive": "baseline:merge_naive",
    "merge_cam_style": "baseline:merge_cam_style",
    "evict_h2o": "baseline:evict_h2o",
    "evict_protect": "baseline:evict_protect",
    "streaming": "baseline:streaming",
}


@dataclass(frozen=True)
class Size:
    """How much to run."""

    methods: tuple[str, ...]
    ratios: tuple[float, ...]
    tasks: tuple[str, ...]
    n: int
    length: int


QUICK: Final = Size(("ours", "merge_naive", "evict_h2o", "streaming"), (0.35, 1.0), TASKS, 50, 512)
FULL: Final = Size(tuple(METHODS), RATIOS, (*TASKS, INSTRUCTIONS), 200, 1024)


@dataclass(frozen=True)
class Job:
    """One chunk of examples for one method, task and ratio."""

    checkpoint: str
    task: str
    method: str
    ratio: float
    first: int
    count: int
    length: int
    seed: int


@lru_cache(1)
def _model(path: str) -> Model:
    torch.set_num_threads(1)
    return load(Path(path))


@lru_cache(16)
def _examples(task: str, n: int, length: int, seed: int) -> list[Any]:
    return examples(task, n, length, seed)


def work(job: Job) -> tuple[Outcome, list[list[str]]]:
    """Run one job; also returns the kind of every turn."""
    batch = _examples(job.task, job.first + job.count, job.length, job.seed)[job.first :]
    outcome = run(_model(job.checkpoint), batch, METHODS[job.method], job.ratio, job.seed + job.first)
    return outcome, [[t.probe for t in e.turns] for e in batch]


def workers() -> int:
    """One process per physical core, assuming two threads each on larger machines."""
    cores = os.cpu_count() or 1
    return cores if cores <= 4 else cores // 2


@dataclass
class Cell:
    """All examples of one method, task and ratio."""

    correct: npt.NDArray[np.bool_]
    kinds: list[list[str]]
    peak: int
    final: float
    stored: float
    stored_raw: float
    restores: float
    restored: float


Grid = dict[tuple[str, float, str], Cell]


def measure(size: Size, checkpoint: Path, seed: int) -> Grid:
    """Run the whole grid in parallel. Results do not depend on the number of processes."""
    keys = [
        (m, r, t)
        for t in size.tasks
        for m in size.methods
        for r in size.ratios
        if r < 1 or m == FULL_CACHE or (FULL_CACHE not in size.methods and m == size.methods[0])
    ]
    jobs = [
        Job(str(checkpoint), t, m, r, at, min(CHUNK, size.n - at), size.length, seed)
        for m, r, t in keys
        for at in range(0, size.n, CHUNK)
    ]
    with ProcessPoolExecutor(workers(), mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(work, jobs))
    grid: Grid = {}
    per = len(range(0, size.n, CHUNK))
    for i, key in enumerate(keys):
        parts = results[i * per : (i + 1) * per]
        outcomes = [o for o, _ in parts]
        cell = Cell(
            np.concatenate([o.correct for o in outcomes]),
            [k for _, kinds in parts for k in kinds],
            max(o.peak for o in outcomes),
            max(int(np.max(o.final)) for o in outcomes) / size.length,
            sum(o.stored_bytes for o in outcomes) / size.n,
            sum(o.stored_raw_bytes for o in outcomes) / size.n,
            sum(o.restores for o in outcomes) / size.n,
            sum(o.restored for o in outcomes) / size.n,
        )
        if key[1] < 1:
            grid[key] = cell
        else:
            grid.update({(m, key[1], key[2]): cell for m in size.methods})
    return grid


def score(grid: Grid, method: str, ratio: float, tasks: tuple[str, ...] = TASKS) -> npt.NDArray[np.float64]:
    """Accuracy per example index, averaged over ``tasks``."""
    return np.mean([grid[method, ratio, t].correct.mean(1) for t in tasks], axis=0)


def difference(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64], seed: int) -> dict[str, float]:
    """Mean paired difference a - b with a bootstrap 95% interval."""
    mean, low, high = mbb.interval(a - b, seed)
    return {"mean": round(mean, 4), "ci_low": round(low, 4), "ci_high": round(high, 4)}


def document(grid: Grid, size: Size, seed: int, command: str) -> dict[str, Any]:
    """The MBB document: accuracy averaged over the four tasks."""
    runs = [
        {
            "method": LABELS[m],
            "points": [mbb.point(round(100 * r, 1), score(grid, m, r), seed) for r in sorted(size.ratios)],
        }
        for m in size.methods
    ]
    return mbb.document("four_synthetic_long_context_tasks", "exact_answer_accuracy", runs, seed, command)


def details(grid: Grid, size: Size, seed: int, command: str, minutes: float) -> dict[str, Any]:
    """Per-task results, paired comparisons and what the compression cost."""
    rows = []
    for (method, ratio, task), cell in grid.items():
        p = mbb.point(round(100 * ratio, 1), cell.correct.mean(1).astype(np.float64), seed)
        rows.append(
            {
                "method": LABELS[method],
                "task": task,
                **p,
                "slots_allowed": budget_for(ratio, size.length) or size.length,
                "slots_peak": cell.peak,
                "slots_final_percent": round(100 * cell.final, 2),
                "side_store_bytes": round(cell.stored),
                "side_store_raw_bytes": round(cell.stored_raw),
                "restores": round(cell.restores, 2),
                "restored_tokens": round(cell.restored, 2),
            }
        )
    versus = [
        {
            "budget": round(100 * r, 1),
            "against": LABELS[m],
            "task": task,
            **difference(
                score(grid, "ours", r, tasks),
                score(grid, m, r, tasks),
                seed,
            ),
        }
        for r in size.ratios
        if r < 1
        for m in size.methods
        if m != "ours"
        for task, tasks in (("all", TASKS), *((t, (t,)) for t in TASKS))
    ]
    return {
        "generated_by": command,
        "minutes": round(minutes, 1),
        "examples_per_task": size.n,
        "prompt_tokens": size.length,
        "full_cache_bytes": size.length * 4 * 2 * 192 * 2,
        "rows": rows,
        "ours_minus": versus,
    }


def instructions(grid: Grid, size: Size, seed: int, command: str) -> dict[str, Any]:
    """Success per kind of instruction, and the spread between the best and the worst learned kind.

    A kind that the model does not obey even with a full cache says nothing about compression, so the spread
    leaves it out.

    The interval of the spread resamples prompts. A spread is never negative, so noise alone gives a small
    positive value; the full-cache row shows how large that is.
    """
    rows = []
    whole = grid[size.methods[0], 1.0, INSTRUCTIONS]
    flat = np.array(whole.kinds)
    learned = np.array([whole.correct[flat == k].mean() >= SOLVED for k in KINDS])
    for method in size.methods:
        for ratio in sorted(size.ratios):
            cell = grid[method, ratio, INSTRUCTIONS]
            kinds = np.array([[KINDS.index(k) for k in row] for row in cell.kinds])
            hit = np.zeros((len(kinds), len(KINDS)))
            asked = np.zeros((len(kinds), len(KINDS)))
            index = np.arange(len(kinds))[:, None]
            hit[index, kinds] = cell.correct
            asked[index, kinds] = 1
            rate = hit.sum(0) / asked.sum(0)
            gen = rng(seed)
            draws = gen.integers(0, len(kinds), (mbb.RESAMPLES, len(kinds)))
            again = hit[draws].sum(1) / np.maximum(asked[draws].sum(1), 1)
            low, high = np.percentile(np.ptp(again[:, learned], axis=1), [2.5, 97.5])
            spread = float(np.ptp(rate[learned]))
            rows.append(
                {
                    "method": LABELS[method],
                    "budget": round(100 * ratio, 1),
                    "success": {k: round(float(v), 4) for k, v in zip(KINDS, rate, strict=True)},
                    "asked": {k: int(v) for k, v in zip(KINDS, asked.sum(0), strict=True)},
                    "mean": round(float(cell.correct.mean()), 4),
                    "spread": round(spread, 4),
                    "spread_ci_low": round(min(float(low), spread), 4),
                    "spread_ci_high": round(max(float(high), spread), 4),
                }
            )
    return {
        "generated_by": command,
        "prompts": size.n,
        "prompt_tokens": size.length,
        "learned": [k for k, good in zip(KINDS, learned, strict=True) if good],
        "rows": rows,
    }


def bench(
    size: Size, checkpoint: Path, seed: int, command: str
) -> tuple[dict[str, Any], dict[str, Any], Grid]:
    """Measure and summarise."""
    began = time.perf_counter()
    grid = measure(size, checkpoint, seed)
    minutes = (time.perf_counter() - began) / 60
    return document(grid, size, seed, command), details(grid, size, seed, command, minutes), grid

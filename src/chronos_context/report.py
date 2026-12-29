"""Markdown tables for the README, rendered from the result files so that text and data cannot drift apart."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

NAMES = {
    "ours": "**ours**: merge, protect, restore",
    "baseline:evict_protect": "evict, same protection",
    "baseline:evict_h2o": "evict by attention (H2O)",
    "baseline:merge_naive": "merge naively",
    "baseline:merge_cam_style": "merge values, CaM style",
    "baseline:streaming": "first and newest tokens (StreamingLLM)",
}
ABLATIONS = {
    "ours": "yes | yes",
    "ablation:no_restore": "yes | no",
    "ablation:no_protection": "no | yes",
    "baseline:merge_naive": "no | no",
}
TASKS = {
    "needle": "needle",
    "multi_needle": "one of three needles",
    "count_negation": "count with negation",
    "copy_span": "copy 16 words",
}
INSTRUCTIONS = {
    "word": "say a word",
    "name": "sign a name",
    "number": "give a number",
    "choice": "pick the allowed colour",
}


def _table(header: list[str], rows: list[list[str]], text_columns: int = 1) -> str:
    align = ["---"] * text_columns + ["---:"] * (len(header) - text_columns)
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, align, *rows])


def _percent(value: float) -> str:
    return f"{100 * value:.1f}"


def _points(results: Path) -> dict[tuple[str, float], dict[str, Any]]:
    doc = json.loads((results / "mbb.json").read_text(encoding="utf-8"))
    return {(run["method"], p["budget"]): p for run in doc["runs"] for p in run["points"]}


def _details(results: Path) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads((results / "tasks.json").read_text(encoding="utf-8"))
    return doc


def accuracy(results: Path) -> str:
    """Prompts answered exactly (%), per method and cache size."""
    points = _points(results)
    budgets = sorted({budget for _, budget in points})
    rows = [
        [name, *(_percent(points[method, b]["quality"]) for b in budgets)] for method, name in NAMES.items()
    ]
    return _table(["cache slots", *(f"{b:.0f}%" for b in budgets)], rows)


def by_task(results: Path) -> str:
    """Prompts answered exactly (%), per task, at a quarter and at half of the slots."""
    score = {(r["method"], r["task"], r["budget"]): r["quality"] for r in _details(results)["rows"]}
    rows = [
        [
            name,
            *(f"{_percent(score[method, task, 25])} / {_percent(score[method, task, 50])}" for task in TASKS),
        ]
        for method, name in NAMES.items()
    ]
    return _table(["25% / 50% of the slots", *TASKS.values()], rows)


def ablations(results: Path) -> str:
    """The method with and without its two parts."""
    points = _points(results)
    budgets = sorted({budget for _, budget in points})[:-1]
    rows = [
        [label, *(_percent(points[method, b]["quality"]) for b in budgets)]
        for method, label in ABLATIONS.items()
    ]
    return _table(["protection", "restore", *(f"{b:.0f}%" for b in budgets)], rows, text_columns=2)


def duels(results: Path) -> str:
    """Tasks and cache sizes in which ours is ahead, level or behind, by paired 95% intervals."""
    differences = _details(results)["ours_minus"]
    rows = []
    for method, name in {**NAMES, "ablation:no_restore": "ours without restore"}.items():
        cells = [d for d in differences if d["against"] == method and d["task"] != "all"]
        ahead = sum(d["ci_low"] > 0 for d in cells)
        behind = sum(d["ci_high"] < 0 for d in cells)
        if method != "ours":
            rows.append([name, str(ahead), str(len(cells) - ahead - behind), str(behind)])
    return _table(["ours against", "ahead", "level", "behind"], rows)


def _instructions(results: Path) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads((results / "instructions.json").read_text(encoding="utf-8"))
    return doc


def obeyed(results: Path) -> str:
    """Instructions obeyed (%) per kind, at the smallest cache and with a full one."""
    doc = _instructions(results)
    success = {(r["method"], r["budget"]): r["success"] for r in doc["rows"]}
    kinds = list(doc["rows"][0]["success"])
    rows = [
        [name, *(_percent(success[method, 15][kind]) for kind in kinds)] for method, name in NAMES.items()
    ]
    rows.append(["full cache", *(_percent(success["ours", 100][kind]) for kind in kinds)])
    return _table(["15% of the slots", *(INSTRUCTIONS[kind] for kind in kinds)], rows)


def spread(results: Path) -> str:
    """Points between the best and the worst learned kind of instruction."""
    rows_ = _instructions(results)["rows"]
    value = {(r["method"], r["budget"]): r["spread"] for r in rows_}
    budgets = sorted({r["budget"] for r in rows_})
    names = {
        **NAMES,
        "ablation:no_restore": "ours without restore",
        "ablation:no_protection": "ours without protection",
    }
    rows = [[name, *(_percent(value[method, b]) for b in budgets)] for method, name in names.items()]
    return _table(["cache slots", *(f"{b:.0f}%" for b in budgets)], rows)


TABLES: dict[str, Callable[[Path], str]] = {
    "accuracy": accuracy,
    "by-task": by_task,
    "ablations": ablations,
    "duels": duels,
    "obeyed": obeyed,
    "spread": spread,
}


def fill(text: str, results: Path) -> str:
    """Replace what stands between each pair of table markers with the current table."""

    def current(match: re.Match[str]) -> str:
        return f"{match[1]}\n{TABLES[match[2]](results)}\n{match[3]}"

    return re.sub(r"(<!-- table:([a-z-]+) -->)\n.*?(<!-- /table -->)", current, text, flags=re.DOTALL)

import json
from pathlib import Path

import numpy as np
import pytest

from chronos_context.bench import SOLVED
from chronos_context.tasks import KINDS

DOC = json.loads(Path("results/instructions.json").read_text(encoding="utf-8"))


def test_the_site_shows_the_committed_study() -> None:
    assert (
        Path("site/public/data/instructions.json").read_bytes()
        == Path("results/instructions.json").read_bytes()
    )


def test_the_learned_kinds_are_those_solved_with_a_full_cache() -> None:
    whole = next(r for r in DOC["rows"] if r["method"] == "ours" and r["budget"] == 100)
    assert DOC["learned"] == [k for k in KINDS if whole["success"][k] >= SOLVED]


@pytest.mark.parametrize("row", DOC["rows"], ids=lambda r: f"{r['method']}-{r['budget']}")
def test_every_row_is_consistent(row: dict) -> None:
    assert sum(row["asked"].values()) == 3 * DOC["prompts"]
    learned = [row["success"][k] for k in DOC["learned"]]
    assert row["spread"] == pytest.approx(np.ptp(learned), abs=2e-4)
    assert row["spread_ci_low"] <= row["spread"] <= row["spread_ci_high"]
    mean = sum(row["success"][k] * n for k, n in row["asked"].items()) / sum(row["asked"].values())
    assert row["mean"] == pytest.approx(mean, abs=2e-4)


def test_methods_agree_when_nothing_has_to_go() -> None:
    whole = [r["success"] for r in DOC["rows"] if r["budget"] == 100]
    assert len(whole) == 9
    assert all(success == whole[0] for success in whole)

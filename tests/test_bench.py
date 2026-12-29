import json
from pathlib import Path

import numpy as np
import pytest
import torch

from chronos_context.bench import Size, document, instructions, measure, score
from chronos_context.eval import STRIDE, budget_for, run
from chronos_context.policy import METHODS
from chronos_context.tasks import ALL_TASKS, INSTRUCTIONS, KINDS, TASKS, examples
from chronos_context.train import load

CHECKPOINT = Path("checkpoints/tiny.pt")
MODEL = load(CHECKPOINT)
RESULTS = Path("results")


@pytest.mark.parametrize("name", list(METHODS))
def test_the_budget_is_met_and_never_exceeded(name: str) -> None:
    for ratio in (0.15, 0.35, 0.75):
        batch = examples("multi_needle", 3, 1024, 7)
        outcome = run(MODEL, batch, METHODS[name], ratio)
        budget = budget_for(ratio, 1024)
        assert budget is not None
        assert outcome.peak <= budget
        assert np.abs(outcome.final / 1024 - ratio).max() <= 0.02


def test_two_runs_are_identical() -> None:
    batch = examples("copy_span", 4, 512, 3)
    for name in ("ours", "merge_cam_style"):
        a, b = (run(MODEL, batch, METHODS[name], 0.35, seed=5) for _ in range(2))
        assert np.array_equal(a.correct, b.correct)
        assert (a.stored_bytes, a.restored, a.peak) == (b.stored_bytes, b.restored, b.peak)


def test_a_full_cache_gives_the_answers_of_the_plain_model() -> None:
    batch = examples("multi_needle", 6, 512, 2)
    outcome = run(MODEL, batch, METHODS["ours"], 1.0)
    for i, example in enumerate(batch):
        ids = list(example.context) + list(example.turns[0].question)
        for wanted in example.turns[0].answer:
            with torch.no_grad():
                guess = int(MODEL(torch.tensor([ids]))[0, -1].argmax())
            if guess != wanted:
                break
            ids.append(guess)
        assert outcome.correct[i, 0] == (len(ids) == 512 + 4)


def test_the_grid_does_not_depend_on_method_order() -> None:
    a = measure(Size(("ours", "streaming"), (0.35, 1.0), TASKS, 4, 256), CHECKPOINT, 1)
    b = measure(Size(("streaming", "ours"), (0.35, 1.0), TASKS, 4, 256), CHECKPOINT, 1)
    for ratio in (0.35, 1.0):
        assert np.array_equal(score(a, "ours", ratio), score(b, "ours", ratio))
    doc = document(a, Size(("ours", "streaming"), (0.35, 1.0), TASKS, 4, 256), 1, "test")
    assert [r["method"] for r in doc["runs"]] == ["ours", "baseline:streaming"]


def test_instruction_metrics_follow_their_definition() -> None:
    size = Size(("ours",), (1.0,), (INSTRUCTIONS,), 6, 256)
    grid = measure(size, CHECKPOINT, 1)
    result = instructions(grid, size, 1, "test")
    row = result["rows"][0]
    cell = grid["ours", 1.0, INSTRUCTIONS]
    for kind in KINDS:
        hits = [
            bool(cell.correct[i, j]) for i, ks in enumerate(cell.kinds) for j, k in enumerate(ks) if k == kind
        ]
        assert row["asked"][kind] == len(hits)
        assert row["success"][kind] == pytest.approx(np.mean(hits), abs=1e-4)
        assert (kind in result["learned"]) == (np.mean(hits) >= 0.9)
    kept = [row["success"][k] for k in result["learned"]]
    assert row["spread"] == pytest.approx(max(kept) - min(kept), abs=1e-4)
    assert row["spread_ci_low"] <= row["spread"] <= row["spread_ci_high"]


def test_committed_results_agree_with_each_other() -> None:
    mbb = json.loads((RESULTS / "mbb.json").read_text())
    tasks = json.loads((RESULTS / "tasks.json").read_text())
    methods = {r["method"] for r in mbb["runs"]}
    assert "baseline:merge_cam_style" in methods
    for run_ in mbb["runs"]:
        for p in run_["points"]:
            cells = [
                r["quality"]
                for r in tasks["rows"]
                if r["method"] == run_["method"] and r["budget"] == p["budget"] and r["task"] in TASKS
            ]
            assert len(cells) == len(TASKS)
            assert p["quality"] == pytest.approx(np.mean(cells), abs=1e-5)
    for row in tasks["rows"]:
        assert row["task"] in ALL_TASKS
        if row["budget"] < 100:
            assert row["slots_peak"] <= row["slots_allowed"]
            assert abs(row["slots_final_percent"] - row["budget"]) <= 2
    assert STRIDE == 32

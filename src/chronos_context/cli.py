"""Command line interface."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import typer

from chronos_context import __version__, mbb
from chronos_context import bench as benchmark
from chronos_context import demo as demonstration
from chronos_context import report as tables
from chronos_context import train as training
from chronos_context.eval import run
from chronos_context.policy import METHODS
from chronos_context.tasks import ALL_TASKS, examples

app = typer.Typer(no_args_is_help=True, add_completion=False)
CHECKPOINT = Path("checkpoints/tiny.pt")


def _write(doc: dict[str, Any], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


@app.command()
def train(
    out: Path = typer.Option(CHECKPOINT, help="Where to write the weights."),
    steps: int = typer.Option(training.Plan.steps, help="Training steps (default: as committed)."),
    seed: int = typer.Option(training.Plan.seed, help="Seed of weights and data."),
) -> None:
    """Train the testbed model from scratch on the CPU and describe it in a JSON file beside the weights."""
    plan = training.Plan(steps=steps, seed=seed)
    began = time.perf_counter()
    model = training.train(plan, log=lambda line: typer.echo(line))
    seconds = time.perf_counter() - began
    sha256 = training.save(model, out, plan)
    scores = training.accuracy(training.load(out), n=200, length=1024, seed=4321)
    training.record(out, plan, sha256, scores, seconds)
    typer.echo(f"wrote {out} ({sha256[:16]}) after {seconds / 60:.1f} min; accuracy {scores}")


@app.command("eval")
def evaluate(
    ckpt: Path = typer.Option(CHECKPOINT, help="Checkpoint to test."),
    method: str = typer.Option("ours", help=f"One of: {', '.join(METHODS)}."),
    ratio: float = typer.Option(0.35, min=0.1, max=1.0, help="Cache slots per prompt token."),
    task: str = typer.Option("needle", help=f"One of: {', '.join(ALL_TASKS)}."),
    n: int = typer.Option(50, min=1, help="Number of prompts."),
    length: int = typer.Option(1024, min=256, max=2048, help="Tokens per prompt."),
    seed: int = typer.Option(1, help="Seed of the prompts."),
) -> None:
    """Score one method on one task at one cache size."""
    if method not in METHODS:
        raise typer.BadParameter(f"unknown method {method!r}; choose one of {', '.join(METHODS)}")
    if task not in ALL_TASKS:
        raise typer.BadParameter(f"unknown task {task!r}; choose one of {', '.join(ALL_TASKS)}")
    model = training.load(ckpt)
    batch = examples(task, n, length, seed)
    outcomes = [run(model, batch[at : at + 25], METHODS[method], ratio, seed + at) for at in range(0, n, 25)]
    correct = np.concatenate([o.correct for o in outcomes]).mean(1)
    mean, low, high = mbb.interval(correct.astype(np.float64), seed)
    typer.echo(
        f"{method} on {task}, {100 * ratio:.0f}% of the slots: {mean:.3f} ({low:.3f} to {high:.3f}), "
        f"{n} prompts; peak {max(o.peak for o in outcomes)} slots, "
        f"{sum(o.restored for o in outcomes) / n:.1f} tokens restored per prompt"
    )


@app.command()
def bench(
    out: Path = typer.Option(..., help="Where to write the MBB document."),
    quick: bool = typer.Option(False, "--quick", help="Small run for the quality gate."),
    full: bool = typer.Option(False, "--full", help="The run behind the committed results."),
    ckpt: Path = typer.Option(CHECKPOINT, help="Checkpoint to test."),
    seed: int = typer.Option(1234, help="Seed of prompts and intervals."),
) -> None:
    """Run the benchmark. A full run also writes tasks.json and instructions.json beside the MBB document."""
    if quick == full:
        raise typer.BadParameter("choose exactly one of --quick and --full")
    size = benchmark.QUICK if quick else benchmark.FULL
    command = f"chronos-context bench {'--quick' if quick else '--full'} --out results/mbb.json"
    doc, details, grid = benchmark.bench(size, ckpt, seed, command)
    mbb.write(doc, out)
    if full:
        _write(details, out.with_name("tasks.json"))
        _write(benchmark.instructions(grid, size, seed, command), out.with_name("instructions.json"))
        site = Path("site/public/data")
        if site.is_dir() and out.parent.name == "results":
            for name in (out.name, "tasks.json", "instructions.json"):
                shutil.copyfile(out.with_name(name), site / name)
    typer.echo(f"wrote {out} after {details['minutes']} min")


@app.command()
def demo(
    out: Path = typer.Option(Path("site/public/data/merge-demo.json"), help="Where to write the recording."),
    ckpt: Path = typer.Option(CHECKPOINT, help="Checkpoint to run."),
    task: str = typer.Option("copy_span", help="Task of the example."),
    length: int = typer.Option(320, help="Tokens in the prompt."),
    ratio: float = typer.Option(0.35, help="Cache slots per prompt token."),
    seed: int = typer.Option(5, help="Seed of the candidates."),
) -> None:
    """Record one run for the interactive figure."""
    command = "chronos-context demo --out site/public/data/merge-demo.json"
    _write(demonstration.export(training.load(ckpt), task, length, ratio, seed, command), out)
    typer.echo(f"wrote {out}")


@app.command()
def report(
    page: Path = typer.Option(Path("README.md"), help="Markdown file with table markers."),
    results: Path = typer.Option(Path("results"), help="Folder with the result files."),
) -> None:
    """Refresh the tables of the README from the result files."""
    page.write_text(tables.fill(page.read_text(encoding="utf-8"), results), encoding="utf-8")
    typer.echo(f"updated {page}")

"""Command line interface."""

from __future__ import annotations

import time
from pathlib import Path

import typer

from chronos_context import __version__, mbb
from chronos_context import bench as bench_module
from chronos_context import train as training

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


@app.command()
def train(
    out: Path = typer.Option(Path("checkpoints/tiny.pt"), help="Where to write the weights."),
    steps: int = typer.Option(
        training.Plan.steps, help="Training steps; the committed model used the default."
    ),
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


@app.command()
def bench(
    out: Path = typer.Option(..., help="Where to write the MBB document."),
    quick: bool = typer.Option(False, "--quick", help="Small run for the quality gate."),
    full: bool = typer.Option(False, "--full", help="The run behind the committed results."),
    seed: int = typer.Option(1234, help="Seed of examples and intervals."),
) -> None:
    """Run the benchmark and write an MBB document."""
    if quick == full:
        raise typer.BadParameter("choose exactly one of --quick and --full")
    mode = "--quick" if quick else "--full"
    command = f"chronos-context bench {mode} --out results/mbb.json"
    mbb.write(bench_module.bench(50 if quick else 2000, seed, command), out)
    typer.echo(f"wrote {out}")

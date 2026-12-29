"""Training of the testbed model, and the checkpoint format."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from chronos_context import vocab
from chronos_context.model import Config, Model
from chronos_context.rng import rng
from chronos_context.tasks import ALL_TASKS, GENERATORS, INSTRUCTIONS, Example, examples

IGNORE: Final = -100
# Counting is learned last, so the other tasks make way for it once they are solved.
EARLY: Final = (*ALL_TASKS, "count_negation", "drill")
LATE: Final = (*ALL_TASKS, *["count_negation"] * 3)
SHORTEST: Final = {
    "needle": 48,
    "multi_needle": 64,
    "count_negation": 144,
    "copy_span": 48,
    "multi_instruction": 64,
    "drill": 64,
}


@dataclass(frozen=True)
class Plan:
    """The training schedule. Contexts grow from ``short`` to ``long`` over the first ``ramp`` steps."""

    seed: int = 11
    steps: int = 1800
    tokens: int = 8192
    short: int = 64
    long: int = 2048
    ramp: float = 0.7
    lr: float = 2e-3
    warmup: int = 100
    drills: int = 300
    std: float = 0.02
    threads: int = 8


def sequence(example: Example) -> tuple[list[int], list[int]]:
    """Input ids and next-token targets; only answer tokens carry a target."""
    ids, answer = list(example.context), [False] * len(example.context)
    for turn in example.turns:
        ids += [*turn.question, *turn.answer]
        answer += [False] * len(turn.question) + [True] * len(turn.answer)
    targets = [t if a else IGNORE for t, a in zip(ids[1:], answer[1:], strict=True)]
    return ids[:-1], targets


def drill(gen: np.random.Generator, length: int) -> tuple[list[int], list[int]]:
    """A random block, repeated. Predicting the second copy is what makes copying circuits form early."""
    block = gen.integers(vocab.STOP + 1, vocab.SIZE, size=min(length // 2, 128)).tolist()
    ids = [vocab.BOS, *block, *block]
    return ids[:-1], [IGNORE] * len(block) + ids[len(block) + 1 :]


def _example(gen: np.random.Generator, kind: str, length: int) -> tuple[list[int], list[int]]:
    return sequence(GENERATORS[kind](gen, max(length, SHORTEST[kind]), 3))


def shares(plan: Plan, step: int) -> tuple[str, ...]:
    """The kinds of rows in the batch of ``step``, one equal share each."""
    if step < plan.drills:
        return ("drill",)
    return EARLY if step < plan.steps // 2 else LATE


def batch(plan: Plan, step: int) -> tuple[Tensor, Tensor]:
    """The training batch of ``step``: all tasks in equal parts, one context length."""
    gen = rng(plan.seed, 1, step)
    progress = min(1.0, step / (plan.ramp * plan.steps))
    top = plan.short * (plan.long / plan.short) ** progress
    length = (
        int(math.exp(gen.uniform(math.log(plan.short), math.log(top)))) if top > plan.short else plan.short
    )
    kinds = shares(plan, step)
    rows = max(len(kinds), plan.tokens // length)
    pairs = []
    for i in range(rows):
        kind = kinds[i % len(kinds)]
        pairs.append(drill(gen, length) if kind == "drill" else _example(gen, kind, length))
    width = max(len(ids) for ids, _ in pairs)
    x = np.zeros((rows, width), dtype=np.int64)
    y = np.full((rows, width), IGNORE, dtype=np.int64)
    for row, (ids, targets) in enumerate(pairs):
        x[row, : len(ids)] = ids
        y[row, : len(targets)] = targets
    return torch.from_numpy(x), torch.from_numpy(y)


def _batches(plan: Plan, ahead: int = 4) -> Iterator[tuple[Tensor, Tensor]]:
    """Batches in order, prepared by a background thread."""
    with ThreadPoolExecutor(1) as pool:
        queue = [pool.submit(batch, plan, s) for s in range(min(ahead, plan.steps))]
        for step in range(plan.steps):
            yield queue.pop(0).result()
            if step + ahead < plan.steps:
                queue.append(pool.submit(batch, plan, step + ahead))


def rate(plan: Plan, step: int) -> float:
    """Linear warm-up, then a cosine down to a twentieth of the peak."""
    if step < plan.warmup:
        return plan.lr * (step + 1) / plan.warmup
    t = (step - plan.warmup) / max(1, plan.steps - plan.warmup)
    return plan.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t)))


def train(
    plan: Plan, config: Config | None = None, log: Callable[[str], None] = print, device: str = "cpu"
) -> Model:
    """Train from scratch. The same plan on the same machine gives the same weights."""
    torch.manual_seed(plan.seed)
    torch.set_num_threads(plan.threads)
    model = Model(config)
    for name, p in model.named_parameters():
        if p.ndim == 2:
            torch.nn.init.normal_(
                p, std=plan.std / (math.sqrt(8) if name.endswith(("out.weight", "down.weight")) else 1)
            )
    model.to(device)
    decay = [p for p in model.parameters() if p.ndim == 2]
    plain = [p for p in model.parameters() if p.ndim != 2]
    groups = [{"params": decay, "weight_decay": 0.01}, {"params": plain, "weight_decay": 0.0}]
    optimiser = torch.optim.AdamW(groups, lr=plan.lr, betas=(0.9, 0.98), fused=True)
    began = time.perf_counter()
    for step, (x, y) in enumerate(_batches(plan)):
        for group in optimiser.param_groups:
            group["lr"] = rate(plan, step)
        x, y = x.to(device), y.to(device)
        keep = y != IGNORE
        logits = model.logits(model.hidden(x)[keep])
        parts = len(shares(plan, step))
        kind = (torch.arange(len(x), device=device) % parts)[:, None].expand_as(y)[keep]
        each = F.cross_entropy(logits, y[keep], reduction="none")
        count = torch.bincount(kind, minlength=parts)
        loss = (each / count[kind]).sum() / parts
        optimiser.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        if step % 100 == 0 or step == plan.steps - 1:
            hit = (logits.argmax(-1) == y[keep]).float()
            scores = " ".join(f"{hit[kind == i].mean().item():.2f}" for i in range(parts))
            log(
                f"step {step:5d}  length {x.shape[1]:4d}  loss {loss.item():.3f}  "
                f"token accuracy {scores}  {time.perf_counter() - began:.0f} s"
            )
    return model.cpu().eval()


def save(model: Model, path: Path, plan: Plan) -> str:
    """Write half-precision weights and return their hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.half() for k, v in model.state_dict().items()}
    torch.save({"config": asdict(model.config), "plan": asdict(plan), "state": state}, path)
    return digest(path)


def load(path: Path) -> Model:
    """Read a checkpoint into a full-precision model."""
    raw = torch.load(path, map_location="cpu", weights_only=True)
    model = Model(Config(**raw["config"]))
    model.load_state_dict({k: v.float() for k, v in raw["state"].items()})
    return model.eval()


def digest(path: Path) -> str:
    """SHA-256 over the names, shapes and values of the weights; independent of the archive layout."""
    raw = torch.load(path, map_location="cpu", weights_only=True)
    h = hashlib.sha256()
    for name in sorted(raw["state"]):
        value: Tensor = raw["state"][name]
        h.update(f"{name}{tuple(value.shape)}".encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def accuracy(model: Model, n: int, length: int, seed: int) -> dict[str, float]:
    """Share of answers that the uncompressed model gets fully right, per task, scored in one causal pass.

    With greedy decoding an answer is right exactly when every one of its tokens is the top prediction given
    the right tokens before it, so no decoding loop is needed.
    """
    out = {}
    for task in ALL_TASKS:
        right: list[bool] = []
        prompts = examples(task, n, length, seed)
        for first in range(0, n, 16):
            pairs = [sequence(e) for e in prompts[first : first + 16]]
            x, y = torch.tensor([p[0] for p in pairs]), torch.tensor([p[1] for p in pairs])
            hit = (model(x).argmax(-1) == y) | (y == IGNORE)
            if task == INSTRUCTIONS:
                right += hit[y != IGNORE].tolist()
            else:
                right += hit.all(1).tolist()
        out[task] = float(np.mean(right))
    return out


def record(path: Path, plan: Plan, sha256: str, scores: dict[str, float], seconds: float) -> None:
    """Describe a checkpoint in a JSON file beside it."""
    note = {
        "sha256": sha256,
        "plan": asdict(plan),
        "accuracy": {k: round(v, 4) for k, v in scores.items()},
        "accuracy_prompt_tokens": 1024,
        "accuracy_examples": 200,
        "train_seconds": round(seconds),
        "torch": torch.__version__,
        "platform": f"{sys.platform}-{platform.machine()}",
        "generated_by": "chronos-context train",
    }
    path.with_suffix(".json").write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")

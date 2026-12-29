"""Records one example for the interactive figure: which tokens share a slot after every reading step."""

from __future__ import annotations

from typing import Any, Final

import torch

from chronos_context import vocab
from chronos_context.eval import STRIDE, Session, budget_for
from chronos_context.kv import LayerCache
from chronos_context.model import Model
from chronos_context.policy import METHODS
from chronos_context.protect import CLASSES, tag
from chronos_context.tasks import Example, examples

GONE: Final = -1


def groups(cache: LayerCache) -> list[int]:
    """For every token read so far, the first token of the slot that holds it, or -1 if it was evicted."""
    owner = cache.owner[0, : cache.seen].tolist()
    first: dict[int, int] = {}
    for token, slot in enumerate(owner):
        if slot != GONE:
            first.setdefault(slot, token)
    return [first.get(slot, GONE) for slot in owner]


def _changes(before: list[int], after: list[int]) -> list[list[int]]:
    """[token, group] for every token that is new or changed its group."""
    return [[t, g] for t, g in enumerate(after) if t >= len(before) or before[t] != g]


def trace(model: Model, example: Example, method: str, ratio: float) -> dict[str, Any]:
    """Run one example and record the merge map of every layer after every step."""
    turn = example.turns[0]
    length = example.prompt_length
    session = Session(model, METHODS[method], 1, length + len(turn.answer), budget_for(ratio, length))
    state: list[list[int]] = [[] for _ in session.layers]
    frames: list[dict[str, Any]] = []
    answer: list[int] = []

    def read(ids: list[int], phase: str) -> int:
        restored = session.keeper.restored
        logits = session.read(torch.tensor([ids]))
        layers = []
        for i, cache in enumerate(session.layers):
            now = groups(cache)
            layers.append({"live": int(cache.live[0]), "changes": _changes(state[i], now)})
            state[i] = now
        frames.append(
            {
                "phase": phase,
                "read": session.position,
                "restored": session.keeper.restored - restored,
                "layers": layers,
            }
        )
        return int(logits[0].argmax())

    context = list(example.context)
    for at in range(0, len(context), STRIDE):
        guess = read(context[at : at + STRIDE], "context")
    for token in turn.question:
        guess = read([token], "question")
    for k in range(len(turn.answer)):
        answer.append(guess)
        if k < len(turn.answer) - 1:
            guess = read([guess], "answer")
    ids = [*context, *turn.question, *answer]
    return {
        "method": method,
        "task": example.task,
        "budget_percent": round(100 * ratio),
        "slots": budget_for(ratio, length),
        "prompt_tokens": length,
        "tokens": [vocab.TOKENS[t] for t in ids],
        "classes": list(CLASSES),
        "tags": tag(torch.tensor([ids]))[0].tolist(),
        "expected": [vocab.TOKENS[t] for t in turn.answer],
        "answer": [vocab.TOKENS[t] for t in answer],
        "correct": answer == list(turn.answer),
        "frames": frames,
    }


def export(model: Model, task: str, length: int, ratio: float, seed: int, command: str) -> dict[str, Any]:
    """The first example, in seed order, that ours answers correctly after restoring at least one token.

    The choice is made for illustration, and the figure says so.
    """
    for i, example in enumerate(examples(task, 200, length, seed)):
        result = trace(model, example, "ours", ratio)
        if result["correct"] and any(f["restored"] for f in result["frames"]):
            return {"generated_by": command, "example": i, "seed": seed, **result}
    raise RuntimeError("no example restored a token and was answered correctly")

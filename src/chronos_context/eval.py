"""Streaming evaluation: read a prompt within a slot budget, then answer greedily."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from chronos_context import vocab
from chronos_context.kv import LayerCache
from chronos_context.model import Block, Model
from chronos_context.policy import Keeper, Method
from chronos_context.protect import tag
from chronos_context.tasks import Example

STRIDE = 32
SLACK = 8  # room is made for at least this many slots at a time, so single steps stay cheap


@dataclass
class Outcome:
    """What one batch did."""

    correct: npt.NDArray[np.bool_]  # (examples, turns): the whole answer is right
    peak: int  # the most live slots in any layer and row at any time
    final: npt.NDArray[np.int64]  # live slots per layer and row when the first question has been read
    stored_bytes: int
    stored_raw_bytes: int
    restores: int
    restored: int


class Session:
    """A model reading a batch of sequences through a budgeted cache."""

    def __init__(
        self, model: Model, method: Method, rows: int, length: int, budget: int | None, seed: int = 0
    ):
        c = model.config
        self.model = model
        self.layers = [LayerCache(rows, c.heads, c.head_dim, length) for _ in range(c.layers)]
        self.keeper = Keeper(method, self.layers, budget, seed)
        self.previous = torch.full((rows,), vocab.STOP)
        self.asked = torch.zeros(rows, dtype=torch.bool)
        self.position = 0
        self.peak = 0

    @torch.inference_mode()
    def read(self, ids: Tensor) -> Tensor:
        """Feed (batch, T) tokens; returns the logits after the last one."""
        new = ids.shape[1]
        locks = self.keeper.method.locks(tag(ids, self.previous, self.asked))
        self.previous = ids[:, -1]
        self.asked = self.asked | (ids == vocab.ASK).any(1)
        cos = self.model.cos[self.position : self.position + new]
        sin = self.model.sin[self.position : self.position + new]
        self.position += new
        x = self.model.embed(ids)
        for i, block in enumerate(self.model.blocks):
            assert isinstance(block, Block)
            q, k, v = block.project(x, cos, sin)
            self.keeper.make_room(i, new, max(0, SLACK - new))
            self.layers[i].append(k, v, locks)
            attended, weights = self.layers[i].attend(q)
            self.peak = max(self.peak, int(self.layers[i].live.max()))
            x = block.finish(x, attended)
            if new == 1:
                self.keeper.watch(i, q, weights)
                self.peak = max(self.peak, int(self.layers[i].live.max()))
        return self.model.logits(self.model.norm(x[:, -1]))


def budget_for(ratio: float, length: int) -> int | None:
    """Slots allowed for a prompt of ``length`` tokens; None means that nothing is ever removed."""
    return None if ratio >= 1 else round(ratio * length)


def run(model: Model, batch: list[Example], method: Method, ratio: float, seed: int = 0) -> Outcome:
    """Answer a batch of equally long examples."""
    prompt = batch[0].prompt_length
    answers = sum(len(t.answer) for t in batch[0].turns)
    session = Session(model, method, len(batch), prompt + answers, budget_for(ratio, prompt), seed)
    context = torch.tensor([e.context for e in batch])
    for chunk in torch.split(context, STRIDE, dim=1):
        session.read(chunk)
    correct = np.ones((len(batch), len(batch[0].turns)), dtype=np.bool_)
    final = np.zeros(0, dtype=np.int64)
    for t in range(len(batch[0].turns)):
        question = torch.tensor([e.turns[t].question for e in batch])
        answer = np.array([e.turns[t].answer for e in batch])
        for token in question.T:
            logits = session.read(token[:, None])
        if t == 0:
            final = torch.stack([c.live for c in session.layers]).numpy()
        for k in range(answer.shape[1]):
            guess = logits.argmax(-1)
            correct[:, t] &= guess.numpy() == answer[:, k]
            if t < len(batch[0].turns) - 1 or k < answer.shape[1] - 1:
                logits = session.read(guess[:, None])
    stores = [s for s in session.keeper.stores if s is not None]
    return Outcome(
        correct,
        session.peak,
        final,
        sum(s.stored_bytes for s in stores),
        sum(s.raw_bytes for s in stores),
        session.keeper.restores,
        session.keeper.restored,
    )

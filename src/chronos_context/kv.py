"""A key-value cache whose slots can stand for several tokens."""

from __future__ import annotations

import math

import torch
from torch import Tensor

GONE = -1


class LayerCache:
    """Slots of one layer for a batch of sequences.

    Slot ``s`` of row ``b`` stands for ``mass[b, s]`` original tokens (0 marks an empty slot). ``owner[b,
    t]`` is the merge map: the slot that now holds token ``t``, or -1 if the token was evicted. Slots stay
    ordered by their newest token.
    """

    def __init__(self, rows: int, heads: int, head_dim: int, length: int) -> None:
        self.keys = torch.zeros(rows, heads, 0, head_dim)
        self.values = torch.zeros(rows, heads, 0, head_dim)
        self.mass = torch.zeros(rows, 0)
        self.newest = torch.zeros(rows, 0, dtype=torch.long)
        self.locked = torch.zeros(rows, 0, dtype=torch.bool)
        self.pinned = torch.zeros(rows, 0, dtype=torch.long)
        self.streak = torch.zeros(rows, 0, dtype=torch.long)
        self.score = torch.zeros(rows, 0)
        self.reads = torch.zeros(rows, 0)
        self.owner = torch.full((rows, length), GONE)
        self.seen = 0

    @property
    def live(self) -> Tensor:
        """Occupied slots per row."""
        return (self.mass > 0).sum(1)

    def append(self, keys: Tensor, values: Tensor, locked: Tensor) -> None:
        """Add one slot per new token; ``locked`` (batch, T) marks tokens that must never be merged."""
        rows, _, new, _ = keys.shape
        old = self.mass.shape[1]
        positions = torch.arange(self.seen, self.seen + new).expand(rows, new)
        zeros = torch.zeros(rows, new)
        self.keys = torch.cat((self.keys, keys), 2)
        self.values = torch.cat((self.values, values), 2)
        self.mass = torch.cat((self.mass, torch.ones(rows, new)), 1)
        self.newest = torch.cat((self.newest, positions), 1)
        self.locked = torch.cat((self.locked, locked), 1)
        self.pinned = torch.cat((self.pinned, zeros.long()), 1)
        self.streak = torch.cat((self.streak, zeros.long()), 1)
        self.score = torch.cat((self.score, zeros), 1)
        self.reads = torch.cat((self.reads, zeros), 1)
        self.owner[:, self.seen : self.seen + new] = torch.arange(old, old + new)
        self.seen += new

    def attend(self, queries: Tensor) -> tuple[Tensor, Tensor]:
        """Proportional attention for the newest tokens; returns the output and weights (batch, heads, T,
        slots).

        A slot's logit gains the logarithm of its mass, so a slot of n identical tokens gets exactly the
        weight those n tokens would have received together.
        """
        new = queries.shape[2]
        logits = queries @ self.keys.transpose(2, 3) / math.sqrt(queries.shape[3])
        logits = logits + self.mass.log()[:, None, None]
        if new > 1:
            later = torch.ones(new, new, dtype=torch.bool).triu(1)
            logits[..., -new:] = logits[..., -new:].masked_fill(later, -math.inf)
        weights = logits.softmax(-1)
        self.score += weights.sum((1, 2))
        self.reads += new
        return weights @ self.values, weights

    def reorder(self) -> None:
        """Drop empty slots and sort the rest by their newest token."""
        occupied = self.mass > 0
        width = int(occupied.sum(1).max())
        rank = self.newest.masked_fill(~occupied, torch.iinfo(torch.long).max)
        order = rank.argsort(dim=1, stable=True)
        back = torch.empty_like(order).scatter_(1, order, torch.arange(order.shape[1]).expand_as(order))
        held = self.owner >= 0
        self.owner = torch.where(held, back.gather(1, self.owner.clamp(min=0)), self.owner)
        order = order[:, :width]
        wide = order[:, None, :, None].expand(-1, self.keys.shape[1], -1, self.keys.shape[3])
        self.keys = self.keys.gather(2, wide)
        self.values = self.values.gather(2, wide)
        for name in ("mass", "newest", "locked", "pinned", "streak", "score", "reads"):
            setattr(self, name, getattr(self, name).gather(1, order))

    def evict(self, gone: Tensor) -> None:
        """Forget the slots marked in ``gone`` (batch, slots)."""
        self.mass = self.mass.masked_fill(gone, 0.0)
        lost = (self.owner >= 0) & gone.gather(1, self.owner.clamp(min=0))
        self.owner = self.owner.masked_fill(lost, GONE)

    def merge(self, rows: Tensor, source: Tensor, target: Tensor) -> None:
        """Merge slot ``source[i]`` into ``target[i]`` of row ``rows[i]``. Sources may share a target."""
        weight = self.mass[rows, source]
        flat = target + rows * self.mass.shape[1]
        merged = torch.unique(flat)
        r, t = merged // self.mass.shape[1], merged % self.mass.shape[1]
        before = self.mass[r, t]
        self.mass.index_put_((rows, target), weight, accumulate=True)
        after = self.mass[r, t]
        for name in ("keys", "values"):
            data = getattr(self, name).transpose(1, 2)  # (batch, slots, heads, head_dim), a view
            summed = torch.zeros_like(data[r, t]).index_add_(
                0, torch.searchsorted(merged, flat), data[rows, source] * weight[:, None, None]
            )
            data[r, t] = (data[r, t] * before[:, None, None] + summed) / after[:, None, None]
        self.score.index_put_((rows, target), self.score[rows, source], accumulate=True)
        newest = self.newest.flatten().scatter_reduce(0, flat, self.newest[rows, source], "amax")
        self.newest = newest.view_as(self.newest)
        self.mass[rows, source] = 0.0
        self.streak[rows, target] = 0
        moved = torch.arange(self.mass.shape[1]).expand_as(self.mass).clone()
        moved[rows, source] = target
        self.owner = torch.where(self.owner >= 0, moved.gather(1, self.owner.clamp(min=0)), self.owner)

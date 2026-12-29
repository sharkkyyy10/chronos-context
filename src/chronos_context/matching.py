"""Bipartite soft matching over cache slots."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from chronos_context.kv import LayerCache
from chronos_context.store import SideStore


def pairs(keys: Tensor, eligible: Tensor) -> tuple[Tensor, Tensor]:
    """Best partner of every slot in set A.

    Eligible slots are dealt alternately into sets A and B. Returns, per slot, the cosine similarity to
    its most similar slot of B (minus infinity outside A) and that slot's index.
    """
    turn = eligible.cumsum(1) % 2
    a, b = eligible & (turn == 1), eligible & (turn == 0)
    best = torch.full(eligible.shape, -torch.inf)
    partner = torch.zeros(eligible.shape, dtype=torch.long)
    if not bool(b.any()):
        return best, partner
    at_a, at_b = _positions(a), _positions(b)
    mean = F.normalize(keys.mean(1), dim=-1)
    left = mean.gather(1, at_a[..., None].expand(-1, -1, mean.shape[2]))
    right = mean.gather(1, at_b[..., None].expand(-1, -1, mean.shape[2]))
    similar = left @ right.transpose(1, 2)
    similar = similar.masked_fill(~b.gather(1, at_b)[:, None], -torch.inf)
    value, index = similar.max(-1)
    best.scatter_(1, at_a, value)
    partner.scatter_(1, at_a, at_b.gather(1, index))
    return best.masked_fill(~a, -torch.inf), partner


def _positions(mask: Tensor) -> Tensor:
    """Column numbers of the marked entries of every row, in order, padded with unmarked ones."""
    width = int(mask.sum(1).max())
    return mask.int().argsort(dim=1, descending=True, stable=True)[:, :width]


def merge_most_similar(
    cache: LayerCache, eligible: Tensor, excess: Tensor, tau: float, store: SideStore | None
) -> Tensor:
    """Merge until each row has lost ``excess`` slots. Returns the excess that could not be removed.

    Only pairs at least ``tau`` similar merge. When a row runs out of such pairs before it fits its
    budget, its threshold drops by 0.1, because the budget is a hard limit.
    """
    excess = excess.clone()
    limit = torch.full((len(excess),), tau)
    while bool((excess > 0).any()):
        best, partner = pairs(cache.keys, eligible)
        possible = torch.isfinite(best).any(1) & (excess > 0)
        if not bool(possible.any()):
            break
        # Where even the best pair misses the threshold, lower it in steps of 0.1 until that pair passes.
        top = best.max(1).values
        steps = ((limit - top) / 0.1).ceil().clamp(min=0)
        limit = torch.where(possible, torch.minimum(limit - 0.1 * steps, limit), limit)
        order = best.argsort(dim=1, descending=True, stable=True)
        rank = torch.empty_like(order).scatter_(1, order, torch.arange(order.shape[1]).expand_as(order))
        passed = (best >= limit[:, None]) | (rank == 0)  # rank 0 guards against rounding
        chosen = passed & torch.isfinite(best) & (rank < excess[:, None])
        merged = chosen.sum(1)
        rows, source = chosen.nonzero(as_tuple=True)
        target = partner[rows, source]
        if store is not None:
            keep_originals(cache, store, rows, source, target)
        cache.merge(rows, source, target)
        eligible = eligible & ~chosen
        excess -= merged
    return excess


def keep_originals(cache: LayerCache, store: SideStore, rows: Tensor, source: Tensor, target: Tensor) -> None:
    """Write every single token that is about to lose its own slot to the side store."""
    touched = torch.zeros_like(cache.locked)
    touched[rows, source] = True
    touched[rows, target] = True
    r, s = (touched & (cache.mass == 1)).nonzero(as_tuple=True)
    if len(r):
        store.put(r, cache.newest[r, s], cache.keys[r, :, s], cache.values[r, :, s])

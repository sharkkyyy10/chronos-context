"""What each method does when the cache is full, and when a merged slot is split again."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

import torch
from torch import Tensor

from chronos_context import protect
from chronos_context.kv import LayerCache
from chronos_context.matching import merge_most_similar
from chronos_context.rng import torch_rng
from chronos_context.store import SideStore

SINKS: Final = 4
ALL_CLASSES: Final = frozenset(range(1, len(protect.CLASSES)))


@dataclass(frozen=True)
class Method:
    """One way of keeping the cache within its budget."""

    name: str
    shrink: str  # "merge", "evict_score", "evict_oldest" or "cam"
    window: int = protect.WINDOW
    classes: frozenset[int] = field(default_factory=frozenset)
    restore: bool = False
    tau: float = 0.9
    rho: float = 0.2
    patience: int = 2
    pin: int = 8
    span: int = 32  # the most tokens one restore may bring back

    def locks(self, tags: Tensor) -> Tensor:
        """Which tokens of these classes must stay whole."""
        out = torch.zeros_like(tags, dtype=torch.bool)
        for kind in self.classes:
            out |= tags == kind
        return out


METHODS: Final[dict[str, Method]] = {
    m.name: m
    for m in (
        Method("ours", "merge", classes=ALL_CLASSES, restore=True),
        Method("merge_protect", "merge", classes=ALL_CLASSES),
        Method("merge_restore", "merge", window=0, restore=True),
        Method("merge_naive", "merge", window=0),
        Method("merge_window", "merge"),
        Method("merge_cam_style", "cam"),
        Method("evict_h2o", "evict_score"),
        Method("evict_protect", "evict_score", classes=ALL_CLASSES),
        Method("streaming", "evict_oldest"),
    )
}


def _lowest(cache: LayerCache, order: Tensor, eligible: Tensor, excess: Tensor) -> Tensor:
    """Mark, per row, the ``excess`` eligible slots with the lowest ``order``."""
    ranked = order.masked_fill(~eligible, torch.inf).argsort(dim=1, stable=True)
    rank = torch.empty_like(ranked).scatter_(1, ranked, torch.arange(ranked.shape[1]).expand_as(ranked))
    return eligible & (rank < excess[:, None])


class Keeper:
    """Applies a method to every layer of one batch."""

    def __init__(self, method: Method, layers: list[LayerCache], budget: int | None, seed: int = 0) -> None:
        self.method = method
        self.layers = layers
        self.budget = budget
        self.restored = 0
        self.restores = 0
        self.overflow = 0
        self._gen = torch_rng(seed)
        self.stores: list[SideStore | None] = [
            SideStore(c.owner.shape[0], c.owner.shape[1], c.keys.shape[1], c.keys.shape[3])
            if method.restore
            else None
            for c in layers
        ]

    def make_room(self, layer: int, incoming: int, slack: int = 0) -> None:
        """Shrink one layer so that ``incoming`` new tokens fit the budget, and ``slack`` slots stay free."""
        cache = self.layers[layer]
        if self.budget is None or cache.mass.shape[1] == 0:
            return
        excess = (cache.live - (self.budget - incoming - slack)).clamp(min=0)
        if not bool((excess > 0).any()):
            return
        short = self._shrink(layer, excess, incoming)
        if bool((short > 0).any()):  # the budget outranks the grace period of restored tokens
            cache.pinned[short > 0] = 0
            short = self._shrink(layer, short, incoming)
        self.overflow = max(self.overflow, int(short.max()))
        cache.reorder()

    def _shrink(self, layer: int, excess: Tensor, incoming: int = 0) -> Tensor:
        cache, method = self.layers[layer], self.method
        alive = cache.mass > 0
        recent = cache.newest >= cache.seen + incoming - method.window  # the incoming tokens count as recent
        eligible = alive & ~cache.locked & ~recent & (cache.pinned == 0)
        if method.shrink == "merge":
            return merge_most_similar(cache, eligible, excess, method.tau, self.stores[layer])
        if method.shrink == "evict_oldest":
            order = cache.newest.float()
            eligible = alive & (cache.newest >= SINKS)
        else:
            order = cache.score
        gone = _lowest(cache, order, eligible, excess)
        if method.shrink == "cam":
            self._spread_values(cache, gone)
        cache.evict(gone)
        return excess - gone.sum(1)

    def _spread_values(self, cache: LayerCache, gone: Tensor, reach: int = 32) -> None:
        """CaM: an evicted value is added, in equal parts, to the next ``reach`` survivors with a
        probability given by its mean attention relative to theirs. Keys stay as they are.
        """
        rows, slots = gone.nonzero(as_tuple=True)
        if len(rows) == 0:
            return
        kept = (cache.mass > 0) & ~gone
        rank = kept.cumsum(1)  # survivors up to and including each slot; slots are ordered by age
        first = rank[rows, slots][:, None]
        heirs = kept[rows] & (rank[rows] > first) & (rank[rows] <= first + reach)
        count = heirs.sum(1)
        mean = cache.score / cache.reads.clamp(min=1)
        around = (mean[rows] * heirs).sum(1) / count.clamp(min=1)
        chance = (mean[rows, slots] / around.clamp(min=1e-12)).clamp(max=1.0)
        taken = (torch.rand(len(rows), generator=self._gen) < chance) & (count > 0)
        g, heir = (heirs & taken[:, None]).nonzero(as_tuple=True)
        share = cache.values[rows, :, slots] / count.clamp(min=1)[:, None, None]
        cache.values.transpose(1, 2).index_put_((rows[g], heir), share[g], accumulate=True)

    def watch(self, layer: int, queries: Tensor, weights: Tensor) -> None:
        """After a single-token step: split merged slots that drew more than ``rho`` of a head's attention
        in ``patience`` steps in a row. The next step sees the originals.
        """
        store = self.stores[layer]
        if store is None or self.budget is None:
            return
        cache = self.layers[layer]
        cache.pinned = (cache.pinned - 1).clamp(min=0)
        drawn = weights[:, :, -1].amax(1)
        hot = (cache.mass > 1) & (drawn > self.method.rho)
        cache.streak = torch.where(hot, cache.streak + 1, 0)
        ready = cache.streak >= self.method.patience
        if not bool(ready.any()):
            return
        slots = drawn.masked_fill(~ready, -1.0).argmax(1)
        wanted = torch.where(ready.any(1), cache.mass.gather(1, slots[:, None])[:, 0].long(), 0)
        wanted = wanted.clamp(max=self.method.span)
        rows = (wanted > 0).nonzero()[:, 0]
        # The restored tokens pay for their slots before they get them; the hot slot itself must survive that.
        held = cache.pinned[rows, slots[rows]].clone()
        cache.pinned[rows, slots[rows]] = 1
        excess = (cache.live + wanted - self.budget).clamp(min=0)
        short = self._shrink(layer, torch.where(wanted > 0, excess, 0))
        cache.pinned[rows, slots[rows]] = held
        for b in rows.tolist():
            self.split(layer, b, int(slots[b]), queries[b, :, -1], int(wanted[b] - short[b]))
        cache.reorder()

    def split(
        self, layer: int, b: int, slot: int, query: Tensor | None = None, most: int | None = None
    ) -> int:
        """Bring originals of one merged slot back as slots of their own. Returns how many.

        If the slot stands for more than ``most`` tokens, the ones that best match ``query`` (heads,
        head_dim) return and the slot becomes the exact average of the others.
        """
        cache, store = self.layers[layer], self.stores[layer]
        assert store is not None
        members = (cache.owner[b] == slot).nonzero()[:, 0]
        most = len(members) if most is None else most
        if most <= 0:
            return 0
        keys, values = store.get(b, members)
        if most < len(members) and query is not None:
            match = (keys * query).sum(-1).amax(1)
            back = torch.zeros(len(members), dtype=torch.bool)
            back[match.topk(most).indices] = True
        else:
            back = torch.ones(len(members), dtype=torch.bool)
        stay = ~back
        width = cache.mass.shape[1]
        n = int(back.sum())
        if width - int(cache.live[b]) < n:
            self._widen(cache, n)
        free = (cache.mass[b] == 0).nonzero()[:, 0]
        if bool(stay.any()):
            cache.keys[b, :, slot] = keys[stay].mean(0)
            cache.values[b, :, slot] = values[stay].mean(0)
            cache.score[b, slot] *= float(stay.sum()) / len(members)
            cache.mass[b, slot] = stay.sum()
            cache.newest[b, slot] = members[stay].max()
            cache.streak[b, slot] = 0
        else:
            cache.mass[b, slot] = 0
            free = free[:n]
        free = free[:n]
        cache.keys[b, :, free] = keys[back].transpose(0, 1)
        cache.values[b, :, free] = values[back].transpose(0, 1)
        cache.mass[b, free] = 1.0
        cache.newest[b, free] = members[back]
        cache.locked[b, free] = False
        cache.pinned[b, free] = self.method.pin
        cache.streak[b, free] = 0
        cache.score[b, free] = float(cache.score[b, slot]) / len(members)
        cache.reads[b, free] = float(cache.reads[b, slot])
        cache.owner[b, members[back]] = free
        self.restored += n
        self.restores += 1
        return n

    @staticmethod
    def _widen(cache: LayerCache, by: int) -> None:
        """Add ``by`` empty slots to every row."""
        for name in ("keys", "values"):
            data = getattr(cache, name)
            setattr(cache, name, torch.cat((data, data.new_zeros(*data.shape[:2], by, data.shape[3])), 2))
        for name in ("mass", "newest", "locked", "pinned", "streak", "score", "reads"):
            data = getattr(cache, name)
            setattr(cache, name, torch.cat((data, data.new_zeros(len(data), by)), 1))

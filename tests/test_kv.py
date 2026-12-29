import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from chronos_context.kv import LayerCache

HEADS, DIM = 3, 8


def filled(tokens: int, seed: int = 0, rows: int = 2) -> LayerCache:
    """A cache of random entries."""
    gen = torch.Generator().manual_seed(seed)
    cache = LayerCache(rows, HEADS, DIM, tokens + 8)
    shape = (rows, HEADS, tokens, DIM)
    cache.append(
        torch.randn(shape, generator=gen), torch.randn(shape, generator=gen), torch.zeros(rows, tokens).bool()
    )
    return cache


def look(cache: LayerCache, seed: int = 9) -> torch.Tensor:
    """What a fixed query reads from the cache."""
    gen = torch.Generator().manual_seed(seed)
    return cache.attend(torch.randn(cache.keys.shape[0], HEADS, 1, DIM, generator=gen))[0]


@settings(max_examples=40, deadline=None)
@given(st.integers(2, 12), st.integers(0, 1000), st.data())
def test_merging_identical_tokens_does_not_change_attention(
    tokens: int, seed: int, data: st.DataObject
) -> None:
    copies = data.draw(st.lists(st.integers(0, tokens - 1), min_size=2, max_size=tokens, unique=True))
    cache = filled(tokens, seed)
    first, rest = copies[0], copies[1:]
    for other in rest:
        cache.keys[:, :, other] = cache.keys[:, :, first]
        cache.values[:, :, other] = cache.values[:, :, first]
    before = look(cache)
    rows = torch.arange(2).repeat_interleave(len(rest))
    cache.merge(rows, torch.tensor(rest * 2), torch.full((2 * len(rest),), first))
    assert cache.mass[0, first] == len(copies)
    assert torch.allclose(look(cache), before, atol=1e-5)
    cache.reorder()
    assert torch.allclose(look(cache), before, atol=1e-5)
    assert cache.live.tolist() == [tokens - len(rest)] * 2


def test_a_merge_averages_by_mass_even_with_shared_targets() -> None:
    cache = filled(5)
    keys = cache.keys.clone()
    rows = torch.zeros(2, dtype=torch.long)
    cache.merge(rows, torch.tensor([0, 1]), torch.tensor([2, 2]))
    cache.merge(rows[:1], torch.tensor([2]), torch.tensor([3]))
    assert cache.mass.tolist() == [[0, 0, 0, 4, 1], [1, 1, 1, 1, 1]]
    assert torch.allclose(cache.keys[0, :, 3], keys[0, :, :4].mean(1), atol=1e-6)
    assert torch.equal(cache.keys[1], keys[1])
    assert cache.owner[0, :5].tolist() == [3, 3, 3, 3, 4]


@settings(max_examples=40, deadline=None)
@given(st.integers(4, 20), st.integers(0, 1000), st.integers(1, 6))
def test_the_merge_map_always_accounts_for_every_token(tokens: int, seed: int, rounds: int) -> None:
    cache = filled(tokens, seed)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(rounds):
        alive = (cache.mass[0] > 0).nonzero()[:, 0]
        if len(alive) < 2:
            break
        a, b = alive[torch.randperm(len(alive), generator=gen)[:2]]
        cache.merge(torch.tensor([0]), a[None], b[None])
        cache.reorder()
    counts = torch.zeros_like(cache.mass[0])
    counts.index_add_(0, cache.owner[0, :tokens], torch.ones(tokens))
    assert torch.equal(counts, cache.mass[0])
    assert (cache.newest[0, cache.owner[0, :tokens]] >= torch.arange(tokens)).all()


def test_eviction_forgets_exactly_the_marked_slots() -> None:
    cache = filled(6)
    gone = torch.zeros(2, 6, dtype=torch.bool)
    gone[:, [1, 4]] = True
    cache.evict(gone)
    cache.reorder()
    assert cache.live.tolist() == [4, 4]
    assert cache.owner[0, :6].tolist() == [0, -1, 1, 2, -1, 3]

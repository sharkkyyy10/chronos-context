import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from chronos_context.kv import LayerCache
from chronos_context.policy import METHODS, Keeper


def _compressed(seed: int, tokens: int, budget: int) -> tuple[Keeper, LayerCache, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    keys, values = torch.randn(2, 2, 3, tokens, 8, generator=gen)
    cache = LayerCache(2, 3, 8, tokens)
    keeper = Keeper(METHODS["merge_restore"], [cache], budget)
    for at in range(0, tokens, 10):
        piece = slice(at, min(at + 10, tokens))
        n = piece.stop - piece.start
        keeper.make_room(0, n)
        cache.append(keys[:, :, piece], values[:, :, piece], torch.zeros(2, n).bool())
    return keeper, cache, keys, values


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 10_000), st.integers(30, 90), st.integers(11, 29))
def test_restoring_every_slot_gives_back_the_original_cache(seed: int, tokens: int, budget: int) -> None:
    keeper, cache, keys, values = _compressed(seed, tokens, budget)
    assert int(cache.live.max()) <= budget
    for b in range(2):
        while bool((cache.mass[b] > 1).any()):
            keeper.split(0, b, int(cache.mass[b].argmax()))
    cache.reorder()
    assert (cache.mass == 1).all()
    assert torch.equal(cache.newest[0], torch.arange(tokens))
    assert torch.equal(cache.owner[0], torch.arange(tokens))
    assert torch.allclose(cache.keys, keys, atol=2e-3)
    assert torch.allclose(cache.values, values, atol=2e-3)


def test_a_partial_restore_keeps_the_average_of_the_rest() -> None:
    keeper, cache, keys, _ = _compressed(1, 60, 20)
    slot = int(cache.mass[0].argmax())
    members = (cache.owner[0] == slot).nonzero()[:, 0]
    query = keys[0, :, members[0]] * 10
    assert keeper.split(0, 0, slot, query, 1) == 1
    stay = (cache.owner[0] == slot).nonzero()[:, 0]
    assert len(stay) == len(members) - 1 == int(cache.mass[0, slot])
    assert torch.allclose(cache.keys[0, :, slot], keys[0][:, stay].mean(1), atol=2e-3)
    back = next(int(m) for m in members if m not in stay)
    assert cache.pinned[0, cache.owner[0, back]] == keeper.method.pin
    assert int(cache.mass.sum(1)[0]) == 60


def test_two_hot_steps_trigger_a_restore_within_the_budget() -> None:
    keeper, cache, _, _ = _compressed(2, 80, 24)
    slot = int(cache.mass[0].argmax())
    uid = int((cache.owner[0] == slot).nonzero()[0, 0])
    for step in range(2):
        assert keeper.restores == 0, step
        weights = torch.zeros(2, 3, 1, cache.mass.shape[1])
        weights[0, 1, 0, int(cache.owner[0, uid])] = 0.9
        keeper.watch(0, torch.randn(2, 3, 1, 8), weights)
    assert keeper.restores == 1
    assert keeper.restored >= 1
    assert int(cache.live.max()) <= 24
    assert cache.mass.sum(1).tolist() == [80, 80]

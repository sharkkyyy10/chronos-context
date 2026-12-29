import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from chronos_context import vocab
from chronos_context.kv import LayerCache
from chronos_context.policy import ALL_CLASSES, METHODS, SINKS, Keeper
from chronos_context.protect import WINDOW, tag


def _keeper(name: str, tokens: int = 100, budget: int = 90) -> tuple[Keeper, LayerCache]:
    gen = torch.Generator().manual_seed(4)
    cache = LayerCache(2, 2, 4, tokens + 10)
    keys, values = torch.randn(2, 2, 2, tokens, 4, generator=gen)
    cache.append(keys, values, torch.zeros(2, tokens).bool())
    cache.score = torch.rand(2, tokens, generator=gen) + 0.5
    cache.reads += tokens
    return Keeper(METHODS[name], [cache], budget), cache


def test_h2o_evicts_the_least_attended_old_tokens() -> None:
    keeper, cache = _keeper("evict_h2o")
    old = cache.score[0, : 100 - 64].clone()
    keeper.make_room(0, 0)
    lost = (cache.owner[0, :100] < 0).nonzero()[:, 0]
    assert sorted(lost.tolist()) == sorted(old.argsort()[:10].tolist())


def test_streaming_keeps_the_sinks_and_the_newest() -> None:
    keeper, cache = _keeper("streaming")
    keeper.make_room(0, 0)
    assert cache.newest[0].tolist() == [*range(SINKS), *range(SINKS + 10, 100)]


def test_cam_moves_values_of_attended_tokens_to_the_next_survivors() -> None:
    keeper, cache = _keeper("merge_cam_style", budget=99)
    cache.score[:] = 1.0
    cache.score[:, 5] = 0.9999  # evicted, and almost certain to be passed on
    before = cache.values.clone()
    keys = cache.keys.clone()
    keeper.make_room(0, 0)
    assert (cache.owner[:, 5] == -1).all()
    share = before[:, :, 5, None] / 32
    assert torch.allclose(cache.values[:, :, 5:37], before[:, :, 6:38] + share, atol=1e-6)
    assert torch.equal(cache.values[:, :, 37:], before[:, :, 38:])
    assert torch.equal(cache.values[:, :, :5], before[:, :, :5])
    assert torch.equal(cache.keys[:, :, 5:], keys[:, :, 6:])
    assert (cache.mass == 1).all()


def test_no_method_touches_a_cache_that_fits() -> None:
    for name in METHODS:
        keeper, cache = _keeper(name, budget=100)
        before = cache.keys.clone()
        keeper.make_room(0, 0)
        assert torch.equal(cache.keys, before)


@settings(max_examples=40, deadline=None)
@given(
    st.integers(0, 10_000),
    st.integers(90, 200),
    st.floats(0.1, 0.9),
    st.sampled_from(["ours", "merge_protect"]),
)
def test_protected_tokens_are_never_merged(seed: int, tokens: int, ratio: float, name: str) -> None:
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab.SIZE, (2, tokens), generator=gen)
    ids[ids == vocab.ASK] = vocab.STOP
    tags = tag(ids)
    cache = LayerCache(2, 2, 8, tokens)
    keeper = Keeper(METHODS[name], [cache], round(ratio * tokens))
    for at in range(0, tokens, 16):
        piece = ids[:, at : at + 16]
        n = piece.shape[1]
        keeper.make_room(0, n)
        keys, values = torch.randn(2, 2, 2, n, 8, generator=gen)
        cache.append(keys, values, keeper.method.locks(tags[:, at : at + n]))
    exact = torch.zeros_like(tags, dtype=torch.bool)
    for kind in ALL_CLASSES:
        exact |= tags == kind
    exact[:, max(0, tokens - WINDOW) :] = True  # the recent window before the last piece arrived
    owner = cache.owner[:, :tokens]
    assert (owner >= 0).all()
    assert (cache.mass.gather(1, owner)[exact] == 1).all()

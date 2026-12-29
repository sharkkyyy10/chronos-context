import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from chronos_context.kv import LayerCache
from chronos_context.matching import merge_most_similar, pairs


def _cache(tokens: int, seed: int) -> LayerCache:
    gen = torch.Generator().manual_seed(seed)
    cache = LayerCache(2, 2, 6, tokens)
    keys, values = torch.randn(2, 2, 2, tokens, 6, generator=gen)
    cache.append(keys, values, torch.zeros(2, tokens).bool())
    return cache


@settings(max_examples=40, deadline=None)
@given(st.integers(2, 30), st.integers(0, 1000))
def test_pairs_finds_the_best_partner_of_the_other_set(tokens: int, seed: int) -> None:
    cache = _cache(tokens, seed)
    gen = torch.Generator().manual_seed(seed)
    eligible = torch.rand(2, tokens, generator=gen) < 0.7
    best, partner = pairs(cache.keys, eligible)
    mean = cache.keys.mean(1)
    for b in range(2):
        dealt = eligible[b].nonzero()[:, 0].tolist()
        a_set, b_set = dealt[0::2], dealt[1::2]
        for slot in range(tokens):
            if slot not in a_set or not b_set:
                assert best[b, slot] == -torch.inf
                continue
            similar = torch.cosine_similarity(mean[b, slot][None], mean[b, b_set], dim=-1)
            assert torch.isclose(best[b, slot], similar.max(), atol=1e-5)
            assert torch.isclose(similar[b_set.index(int(partner[b, slot]))], similar.max(), atol=1e-5)


@settings(max_examples=40, deadline=None)
@given(st.integers(3, 40), st.integers(0, 1000), st.data())
def test_exactly_the_excess_is_removed_and_other_slots_stay_whole(
    tokens: int, seed: int, data: st.DataObject
) -> None:
    cache = _cache(tokens, seed)
    gen = torch.Generator().manual_seed(seed)
    eligible = torch.rand(2, tokens, generator=gen) < 0.7
    excess = torch.tensor([data.draw(st.integers(0, tokens)) for _ in range(2)])
    keys = cache.keys.clone()
    left = merge_most_similar(cache, eligible, excess, 0.9, None)
    most = (eligible.sum(1) - 1).clamp(min=0)
    assert torch.equal(left, excess - torch.minimum(excess, most))
    assert torch.equal(cache.live, tokens - torch.minimum(excess, most))
    assert (cache.mass[~eligible] == 1).all()
    assert torch.equal(cache.keys.transpose(1, 2)[~eligible], keys.transpose(1, 2)[~eligible])
    assert (cache.mass.sum(1) == tokens).all()


def test_the_most_similar_pair_goes_first() -> None:
    cache = _cache(8, 0)
    cache.keys[:, :, 5] = cache.keys[:, :, 2]
    merge_most_similar(cache, torch.ones(2, 8).bool(), torch.tensor([1, 1]), 0.9, None)
    assert cache.owner[0, 2] == cache.owner[0, 5]
    assert int(cache.mass.max()) == 2

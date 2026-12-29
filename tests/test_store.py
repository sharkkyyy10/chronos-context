import torch

from chronos_context.store import SideStore


def test_the_store_writes_each_token_once_and_returns_half_precision() -> None:
    store = SideStore(1, 10, 2, 4)
    data = torch.randn(3, 2, 4)
    rows, where = torch.zeros(3, dtype=torch.long), torch.tensor([5, 1, 7])
    store.put(rows, where, data, -data)
    size = store.stored_bytes
    store.put(rows, where, data + 1, data)
    assert store.stored_bytes == size
    assert store.raw_bytes == 3 * 2 * 2 * 4 * 2
    keys, values = store.get(0, torch.tensor([7, 5]))
    assert torch.equal(keys, data[[2, 0]].half().float())
    assert torch.equal(values, -keys)

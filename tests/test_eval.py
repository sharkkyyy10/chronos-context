import pytest
import torch

from chronos_context.eval import Session
from chronos_context.model import Config, Model
from chronos_context.policy import METHODS


@pytest.mark.parametrize("pieces", [[64], [1] * 64, [20, 1, 30, 13]])
def test_an_unlimited_cache_equals_the_full_causal_pass(pieces: list[int]) -> None:
    torch.manual_seed(3)
    model = Model(Config(layers=2, dim=32, heads=4)).eval()
    ids = torch.randint(3, 512, (3, 64))
    session = Session(model, METHODS["merge_naive"], 3, 64, None)
    for piece in ids.split(pieces, dim=1):
        logits = session.read(piece)
    with torch.no_grad():
        assert torch.allclose(logits, model(ids)[:, -1], atol=1e-4)

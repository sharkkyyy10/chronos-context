import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from chronos_context import vocab
from chronos_context.protect import CLASSES, tag


def _tags(text: str) -> list[str]:
    return [CLASSES[int(k)] for k in tag(torch.tensor([vocab.encode(text)]))[0]]


def test_each_class_is_recognised() -> None:
    assert _tags("The fox is not red .") == ["plain", "plain", "plain", "negation", "plain", "plain"]
    assert _tags("Later apple Rosa keep 7 .")[2:5] == ["name", "plain", "number"]
    assert _tags("Then apple Mar 2002 baby .")[2:4] == ["date", "date"]
    assert _tags("fox . ?Q code of Rosa is") == ["plain", "plain", *["question"] * 5]


def test_names_are_only_seen_inside_a_sentence() -> None:
    assert _tags("Rosa ask . Rosa ask Rosa") == ["plain", "plain", "plain", "plain", "plain", "name"]


@settings(max_examples=40, deadline=None)
@given(st.lists(st.integers(0, vocab.SIZE - 1), min_size=2, max_size=60), st.data())
def test_tagging_in_pieces_equals_tagging_at_once(ids: list[int], data: st.DataObject) -> None:
    whole = torch.tensor([ids])
    cut = data.draw(st.integers(1, len(ids) - 1))
    left, right = whole[:, :cut], whole[:, cut:]
    pieces = torch.cat((tag(left), tag(right, left[:, -1], (left == vocab.ASK).any(1))), 1)
    assert torch.equal(pieces, tag(whole))

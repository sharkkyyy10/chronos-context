"""Which tokens carry exact meaning and must never be merged.

The tagger looks at token strings and the token before, never at the task, so distractor numbers and names
in the filler are protected exactly like the ones a question will ask for.
"""

from __future__ import annotations

from typing import Final

import torch
from torch import Tensor

from chronos_context import vocab

CLASSES: Final = ("plain", "number", "name", "negation", "date", "question")
PLAIN, NUMBER, NAME, NEGATION, DATE, QUESTION = range(len(CLASSES))
WINDOW: Final = 64


def _table() -> Tensor:
    kinds = []
    for token in vocab.TOKENS:
        if token in vocab.MONTHS or token in vocab.YEARS:
            kinds.append(DATE)
        elif token.isdigit():
            kinds.append(NUMBER)
        elif token in vocab.NEGATIONS:
            kinds.append(NEGATION)
        elif token.isalpha() and token[0].isupper():
            kinds.append(NAME)  # only when not at the start of a sentence, see tag()
        else:
            kinds.append(PLAIN)
    return torch.tensor(kinds)


_KIND: Final = _table()


def tag(ids: Tensor, previous: Tensor | None = None, asked: Tensor | None = None) -> Tensor:
    """Class of every token in ``ids`` (batch, T).

    ``previous`` is the token before each row and ``asked`` says whether a question has already started,
    so that a sequence can be tagged piece by piece.
    """
    batch = ids.shape[0]
    if previous is None:
        previous = torch.full((batch,), vocab.STOP)
    if asked is None:
        asked = torch.zeros(batch, dtype=torch.bool)
    before = torch.cat((previous[:, None], ids[:, :-1]), dim=1)
    kind = _KIND[ids]
    opening = (before == vocab.STOP) | (before == vocab.BOS)
    kind = kind.masked_fill((kind == NAME) & opening, PLAIN)
    question = ((ids == vocab.ASK).cumsum(1) > 0) | asked[:, None]
    return kind.masked_fill(question, QUESTION)

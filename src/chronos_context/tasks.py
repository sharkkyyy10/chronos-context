"""Seeded generators for the synthetic long-context tasks.

Every example is a context of ``length - len(question)`` tokens followed by a question. The context mixes the
facts a task needs with filler sentences that contain numbers, names, dates and negations of their own.
Protecting those classes is therefore never the same as protecting the answer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np

from chronos_context import vocab
from chronos_context.rng import rng
from chronos_context.vocab import INDEX, STOP, encode

TASKS: Final = ("needle", "multi_needle", "count_negation", "copy_span")
INSTRUCTIONS: Final = "multi_instruction"
ALL_TASKS: Final = (*TASKS, INSTRUCTIONS)
SPAN: Final = 16
CODE: Final = 4
MOST: Final = 4
KINDS: Final = ("word", "name", "number", "choice")

_IDS: Final = {
    "names": np.array(encode(" ".join(vocab.NAMES))),
    "items": np.array(encode(" ".join(vocab.ITEMS))),
    "colours": np.array(encode(" ".join(vocab.COLOURS))),
    "digits": np.array(encode(" ".join(vocab.DIGITS))),
    "months": np.array(encode(" ".join(vocab.MONTHS))),
    "years": np.array(encode(" ".join(vocab.YEARS))),
    "negations": np.array(encode(" ".join(vocab.NEGATIONS))),
    "filler": np.array(encode(" ".join(vocab.FILLER))),
    "starters": np.array(encode("The A Then Later Once Here Soon")),
}
NOT: Final = INDEX["not"]


@dataclass(frozen=True)
class Turn:
    """One question and its answer; ``probe`` names what is asked (used by the instruction metrics)."""

    question: tuple[int, ...]
    answer: tuple[int, ...]
    probe: str = ""


@dataclass(frozen=True)
class Example:
    """A context and the turns asked about it. Evaluation examples have one turn, or three instructions."""

    task: str
    context: tuple[int, ...]
    turns: tuple[Turn, ...]

    @property
    def prompt_length(self) -> int:
        """Tokens of the context and every question, without the answers."""
        return len(self.context) + sum(len(t.question) for t in self.turns)


def _pick(gen: np.random.Generator, kind: str, n: int) -> list[int]:
    return [int(i) for i in gen.choice(_IDS[kind], size=n, replace=False)]


def _filler(gen: np.random.Generator, target: int, names: np.ndarray | None = None) -> list[list[int]]:
    """Filler sentences with exactly ``target`` tokens in total. ``names`` limits the names they mention."""
    if target <= 0:
        return []
    pool = _IDS["names"] if names is None else names
    out: list[list[int]] = []
    left = target
    words = gen.choice(_IDS["filler"], size=target + 16)
    lengths = gen.integers(8, 15, size=target // 8 + 2)
    extras = gen.random(size=target // 8 + 2)
    at = 0
    for size, extra in zip(lengths.tolist(), extras.tolist(), strict=True):
        n = min(size, left)
        if left - n < 4:
            n = left
        sentence = [int(w) for w in words[at : at + n]]
        at += n
        sentence[-1] = STOP
        if n >= 8:
            sentence[0] = int(gen.choice(_IDS["starters"]))
            slot = int(gen.integers(2, n - 3))
            if extra < 0.12:
                sentence[slot] = int(gen.choice(pool))
            elif extra < 0.24:
                sentence[slot] = int(gen.choice(_IDS["digits"]))
            elif extra < 0.30:
                sentence[slot] = int(gen.choice(_IDS["months"]))
                sentence[slot + 1] = int(gen.choice(_IDS["years"]))
            elif extra < 0.36:
                sentence[slot] = int(gen.choice(_IDS["negations"]))
        out.append(sentence)
        left -= n
        if left <= 0:
            break
    return out


def _scatter(gen: np.random.Generator, facts: list[list[int]], filler: list[list[int]]) -> list[int]:
    """Insert ``facts`` between filler sentences at uniformly random places, in random order."""
    places = np.sort(gen.integers(0, len(filler) + 1, size=len(facts)))
    order = gen.permutation(len(facts))
    out: list[int] = [vocab.BOS]
    k = 0
    for i in range(len(filler) + 1):
        while k < len(facts) and places[k] == i:
            out.extend(facts[int(order[k])])
            k += 1
        if i < len(filler):
            out.extend(filler[i])
    return out


def _needles(gen: np.random.Generator, length: int, turns: int, facts: int, task: str) -> Example:
    names = _pick(gen, "names", facts)
    codes = [[int(d) for d in gen.choice(_IDS["digits"], size=CODE)] for _ in names]
    sentences = [[*encode("The code of"), n, *c, STOP] for n, c in zip(names, codes, strict=True)]
    others = np.setdiff1d(_IDS["names"], names)
    asked = [
        Turn((vocab.ASK, *encode("code of"), names[i]), tuple(codes[i]))
        for i in gen.permutation(facts)[:turns].tolist()
    ]
    room = length - 1 - sum(map(len, sentences)) - sum(len(t.question) for t in asked)
    return Example(task, tuple(_scatter(gen, sentences, _filler(gen, room, others))), tuple(asked))


def needle(gen: np.random.Generator, length: int, turns: int = 1) -> Example:
    """One four-digit code buried in filler."""
    del turns
    return _needles(gen, length, 1, 1, "needle")


def multi_needle(gen: np.random.Generator, length: int, turns: int = 1) -> Example:
    """Three codes, a question about one of them."""
    return _needles(gen, length, min(turns, 3), 3, "multi_needle")


def count_negation(gen: np.random.Generator, length: int, turns: int = 1) -> Example:
    """A long list of items; how many are stated not to have a given colour?"""
    colours = _pick(gen, "colours", 3)
    counts = gen.integers(0, MOST + 1, size=3)
    sentences: list[list[int]] = []
    head, middle = encode("The"), encode("is")
    for colour, count in zip(colours, counts.tolist(), strict=True):
        sentences += [[*head, 0, *middle, NOT, colour, STOP] for _ in range(count)]
        sentences += [[*head, 0, *middle, colour, STOP] for _ in range(int(gen.integers(0, 4)))]
    for sentence in sentences:
        sentence[1] = int(gen.choice(_IDS["items"]))
    asked = [
        Turn((vocab.ASK, *encode("count not"), colours[i]), (INDEX[str(counts[i])],))
        for i in gen.permutation(3)[:turns].tolist()
    ]
    room = length - 1 - sum(map(len, sentences)) - sum(len(t.question) for t in asked)
    if room < 0:
        raise ValueError(f"length {length} is too short for a list of {len(sentences)} items")
    return Example("count_negation", tuple(_scatter(gen, sentences, _filler(gen, room))), tuple(asked))


def copy_span(gen: np.random.Generator, length: int, turns: int = 1) -> Example:
    """Reproduce a quoted 16-word span from earlier in the context."""
    del turns
    span = _pick(gen, "filler", SPAN)
    opening, closing = INDEX["“"], INDEX["”"]
    turn = Turn((vocab.ASK, *encode("copy"), opening), tuple(span))
    room = length - 1 - (SPAN + 3) - len(turn.question)
    context = _scatter(gen, [[opening, *span, closing, STOP]], _filler(gen, room))
    return Example("copy_span", tuple(context), (turn,))


def _rule(gen: np.random.Generator, ordinal: str, kind: str) -> tuple[list[int], int]:
    """An instruction sentence and the single token that obeys it."""
    if kind == "choice":
        first, second = _pick(gen, "colours", 2)
        banned, wanted = (first, second) if gen.random() < 0.5 else (second, first)
        body = [*encode("pick"), first, *encode("or"), second, NOT, banned]
        return [*encode(f"Rule {ordinal}"), *body, STOP], wanted
    verb, pool = {"word": ("say", "filler"), "name": ("sign", "names"), "number": ("give", "digits")}[kind]
    wanted = int(gen.choice(_IDS[pool]))
    return [*encode(f"Rule {ordinal} {verb}"), wanted, STOP], wanted


def multi_instruction(gen: np.random.Generator, length: int, turns: int = 3) -> Example:
    """Three of four kinds of instruction at the top of the context, each checked on its own."""
    del turns
    kinds = [KINDS[i] for i in gen.permutation(len(KINDS))[:3].tolist()]
    rules = [_rule(gen, o, k) for o, k in zip(vocab.ORDINALS, kinds, strict=True)]
    asked = [
        Turn((vocab.ASK, *encode(f"obey {o}"), vocab.EQUALS), (answer,), kind)
        for o, kind, (_, answer) in zip(vocab.ORDINALS, kinds, rules, strict=True)
    ]
    head = [t for sentence, _ in rules for t in sentence]
    room = length - 1 - len(head) - sum(len(t.question) for t in asked)
    body = [t for sentence in _filler(gen, room) for t in sentence]
    return Example(INSTRUCTIONS, (vocab.BOS, *head, *body), tuple(asked))


GENERATORS: Final[dict[str, Callable[[np.random.Generator, int, int], Example]]] = {
    "needle": needle,
    "multi_needle": multi_needle,
    "count_negation": count_negation,
    "copy_span": copy_span,
    INSTRUCTIONS: multi_instruction,
}


def examples(task: str, n: int, length: int, seed: int) -> list[Example]:
    """``n`` evaluation examples with prompts of ``length`` tokens; example i depends only on its index."""
    stream = ALL_TASKS.index(task)
    turns = 3 if task == INSTRUCTIONS else 1
    return [GENERATORS[task](rng(seed, stream, length, i), length, turns) for i in range(n)]

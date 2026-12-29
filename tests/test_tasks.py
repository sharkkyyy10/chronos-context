"""The answers are checked by small solvers that read the text again, independently of the generators."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from chronos_context import vocab
from chronos_context.tasks import ALL_TASKS, INSTRUCTIONS, SPAN, Example, examples


def _words(ids: tuple[int, ...]) -> list[str]:
    return vocab.decode(list(ids)).split()


def _after(text: list[str], *pattern: str) -> int:
    n = len(pattern)
    places = [i + n for i in range(len(text) - n + 1) if tuple(text[i : i + n]) == pattern]
    assert len(places) == 1, f"{pattern} occurs {len(places)} times"
    return places[0]


def solve(example: Example) -> list[list[str]]:
    text = _words(example.context)
    out = []
    for turn in example.turns:
        question = _words(turn.question)
        if example.task in ("needle", "multi_needle"):
            at = _after(text, "code", "of", question[3])
            out.append(text[at : at + 4])
        elif example.task == "count_negation":
            colour = question[3]
            hits = [i for i, w in enumerate(text) if w == colour and text[i - 1] == "not"]
            out.append([str(len(hits))])
        elif example.task == "copy_span":
            out.append(text[text.index("“") + 1 : text.index("”")])
        else:
            at = _after(text, "Rule", question[2])
            rule = text[at : text.index(".", at)]
            if rule[0] == "pick":
                out.append([w for w in (rule[1], rule[3]) if w != rule[5]])
            else:
                out.append([rule[1]])
    return out


@settings(max_examples=60, deadline=None)
@given(st.sampled_from(ALL_TASKS), st.integers(256, 2048), st.integers(0, 10_000))
def test_prompts_have_the_requested_length_and_solvable_answers(task: str, length: int, seed: int) -> None:
    for example in examples(task, 2, length, seed):
        assert example.prompt_length == length
        assert solve(example) == [_words(t.answer) for t in example.turns]


@pytest.mark.parametrize("task", ALL_TASKS)
def test_examples_are_deterministic_and_do_not_depend_on_their_number(task: str) -> None:
    assert examples(task, 5, 512, 3)[:2] == examples(task, 2, 512, 3)
    assert examples(task, 2, 512, 3) != examples(task, 2, 512, 4)


def test_shapes_match_within_a_task() -> None:
    for task in ALL_TASKS:
        shapes = {
            tuple((len(t.question), len(t.answer)) for t in e.turns) for e in examples(task, 20, 512, 1)
        }
        assert len(shapes) == 1
    assert len(examples("copy_span", 1, 256, 0)[0].turns[0].answer) == SPAN
    assert len(examples(INSTRUCTIONS, 1, 256, 0)[0].turns) == 3


def test_filler_contains_protected_classes_of_its_own() -> None:
    text = [w for e in examples("copy_span", 20, 1024, 0) for w in _words(e.context)]
    for group in (vocab.DIGITS, vocab.NAMES, vocab.NEGATIONS, vocab.YEARS):
        assert sum(w in group for w in text) > 20


def test_every_instruction_kind_occurs() -> None:
    kinds = {t.probe for e in examples(INSTRUCTIONS, 40, 256, 0) for t in e.turns}
    assert kinds == {"word", "name", "number", "choice"}


def test_too_short_contexts_are_refused() -> None:
    with pytest.raises(ValueError, match="too short"):
        examples("count_negation", 50, 40, 0)

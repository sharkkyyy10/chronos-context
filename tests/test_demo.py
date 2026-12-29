import json
from pathlib import Path

DEMO = json.loads(Path("site/public/data/merge-demo.json").read_text(encoding="utf-8"))


def _replay(layer: int) -> list[list[int]]:
    state: list[int] = []
    out = []
    for frame in DEMO["frames"]:
        state = state + [-2] * (frame["read"] - len(state))
        for token, group in frame["layers"][layer]["changes"]:
            state[token] = group
        out.append(list(state))
    return out


def test_every_frame_accounts_for_every_token() -> None:
    for layer in range(4):
        for frame, state in zip(DEMO["frames"], _replay(layer), strict=True):
            assert -2 not in state
            assert -1 not in state  # merging never loses a token
            assert len(set(state)) == frame["layers"][layer]["live"] <= DEMO["slots"]
            assert all(state[group] == group for group in state)


def test_protected_tokens_never_share_a_slot() -> None:
    for layer in range(4):
        for state in _replay(layer):
            for token, group in enumerate(state):
                if DEMO["tags"][token] > 0:
                    assert state.count(group) == 1


def test_the_demo_shows_a_merge_and_a_restore() -> None:
    assert DEMO["correct"]
    assert DEMO["answer"] == DEMO["expected"]
    assert sum(f["restored"] for f in DEMO["frames"]) > 0

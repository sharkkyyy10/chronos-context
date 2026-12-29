import json
import subprocess
import sys
from pathlib import Path

import torch

from chronos_context.model import Config, Model
from chronos_context.tasks import examples
from chronos_context.train import IGNORE, Plan, accuracy, batch, digest, load, save, sequence, train

CHECKPOINT = Path("checkpoints/tiny.pt")
SMALL = Config(layers=1, dim=24, heads=2)
SHORT = Plan(steps=4, tokens=2048, short=64, long=128, drills=1, warmup=2, threads=2)


def test_only_answers_carry_a_target() -> None:
    example = examples("needle", 1, 200, 0)[0]
    ids, targets = sequence(example)
    assert len(ids) == len(targets) == 200 + 4 - 1
    assert [t for t in targets if t != IGNORE] == list(example.turns[0].answer)
    assert targets[-4:] == list(example.turns[0].answer)


def test_the_model_is_causal() -> None:
    torch.manual_seed(0)
    model = Model(SMALL).eval()
    a = torch.randint(0, 512, (1, 40))
    b = a.clone()
    b[0, 30:] = 7
    with torch.no_grad():
        assert torch.allclose(model(a)[:, :30], model(b)[:, :30], atol=1e-6)


def test_training_is_deterministic(tmp_path: Path) -> None:
    hashes = [save(train(SHORT, SMALL, log=lambda _: None), tmp_path / f"{i}.pt", SHORT) for i in range(2)]
    assert hashes[0] == hashes[1]
    assert torch.equal(batch(SHORT, 3)[0], batch(SHORT, 3)[0])


def test_a_checkpoint_survives_a_round_trip(tmp_path: Path) -> None:
    model = Model(SMALL)
    expected = save(model, tmp_path / "a.pt", SHORT)
    again = load(tmp_path / "a.pt")
    assert save(again, tmp_path / "b.pt", SHORT) == expected == digest(tmp_path / "a.pt")


def test_the_committed_checkpoint_is_small_and_matches_its_record() -> None:
    assert CHECKPOINT.stat().st_size < 8_000_000
    done = subprocess.run([sys.executable, "scripts/check_ckpt.py"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_a_changed_checkpoint_is_rejected(tmp_path: Path) -> None:
    model = load(CHECKPOINT)
    with torch.no_grad():
        model.embed.weight[0, 0] += 1
    path = tmp_path / "tiny.pt"
    save(model, path, Plan())
    path.with_suffix(".json").write_text(CHECKPOINT.with_suffix(".json").read_text())
    done = subprocess.run(
        [sys.executable, "scripts/check_ckpt.py", str(path)], capture_output=True, text=True
    )
    assert done.returncode == 1
    assert "hash" in done.stderr


def test_the_committed_checkpoint_solves_the_tasks() -> None:
    record = json.loads(CHECKPOINT.with_suffix(".json").read_text())
    measured = accuracy(load(CHECKPOINT), n=24, length=512, seed=5)
    assert min(measured[t] for t in ("needle", "multi_needle", "copy_span")) >= 0.75, measured
    assert measured["count_negation"] >= 0.4, measured  # guessing gives 0.14
    assert set(measured) == set(record["accuracy"])

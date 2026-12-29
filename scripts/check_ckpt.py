#!/usr/bin/env python3
"""Verify that a checkpoint is the one its record describes. Usage: check_ckpt.py [checkpoint]"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

from chronos_context.train import Plan, digest


def main() -> int:
    path = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "checkpoints" / "tiny.pt"
    )
    record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    found = digest(path)
    if found != record["sha256"]:
        print(f"{path}: weight hash {found} differs from the recorded {record['sha256']}", file=sys.stderr)
        return 1
    if record["plan"] != asdict(Plan()):
        print(f"{path}: the training plan in the code is not the one behind this checkpoint", file=sys.stderr)
        return 1
    print(f"{path}: OK ({found[:16]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

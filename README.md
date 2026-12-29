# ChronosContext

> Merge what's redundant, keep what matters, undo when needed.

A transformer remembers a text as one key-value pair per token. This project studies what to do when that memory is full: merge similar entries or evict them.

**Status:** the testbed is ready: five synthetic long-context tasks and a small transformer trained on them. The committed benchmark still only measures how often a short fact survives position-based eviction. The plan is in [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md).

## Development

```bash
bash scripts/setup.sh                       # once
.venv/bin/python scripts/check_ckpt.py      # verify the committed model
.venv/bin/chronos-context train             # train it again: 18 minutes on eight cores
bash scripts/check.sh                       # the quality gate
```

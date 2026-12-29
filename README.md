# ChronosContext

> Merge what's redundant, keep what matters, undo when needed.

A transformer remembers a text as one key-value pair per token. This project studies what to do when that memory is full: merge similar entries or evict them.

**Status:** bootstrap. The committed benchmark only measures how often a short fact survives position-based eviction; no model is involved yet. The plan is in [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md).

## Development

```bash
bash scripts/setup.sh   # once
bash scripts/check.sh   # the quality gate
```

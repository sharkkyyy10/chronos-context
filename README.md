# ChronosContext

> Merge what's redundant, keep what matters, undo when needed.

A transformer remembers a text as one key-value pair per token. This project studies what to do when that memory is full: merge similar entries or evict them.

**Status:** the benchmark is complete ([results/mbb.json](results/mbb.json), [results/tasks.json](results/tasks.json)); so is the interactive figure (`site/`); the write-up follows. The plan is in [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md).

The unit of `mbb.json` is `percent_kv`: live cache slots as a percentage of the prompt's tokens. This differs from the token and byte budgets of the sibling projects.

## Development

```bash
bash scripts/setup.sh                                             # once
.venv/bin/chronos-context eval --method ours --ratio 0.35         # one method on one task
.venv/bin/chronos-context bench --full --out results/mbb.json     # everything: 34 minutes on eight cores
(cd site && npm run dev)                                          # the page, on a local port
bash scripts/check.sh                                             # the quality gate
```

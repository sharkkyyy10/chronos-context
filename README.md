# ChronosContext

> Merge what's redundant, keep what matters, undo when needed.

A transformer remembers a text as one key-value pair per token. This project studies what to do when that memory is full: merge similar entries or evict them.

**Status:** the benchmark is complete ([results/mbb.json](results/mbb.json), [results/tasks.json](results/tasks.json)); so is the interactive figure (`site/`); the write-up follows. The plan is in [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md).

The unit of `mbb.json` is `percent_kv`: live cache slots as a percentage of the prompt's tokens. This differs from the token and byte budgets of the sibling projects.

## Results

Share of prompts answered exactly (%), averaged over four tasks. 200 prompts per task, 1,024 tokens per prompt.

<!-- table:accuracy -->
| cache slots | 15% | 25% | 35% | 50% | 75% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ours**: merge, protect, restore | 61.5 | 70.1 | 72.4 | 74.9 | 82.1 | 94.0 |
| evict, same protection | 60.2 | 66.2 | 70.5 | 77.1 | 85.0 | 94.0 |
| evict by attention (H2O) | 22.0 | 38.4 | 52.9 | 65.1 | 80.0 | 94.0 |
| merge naively | 28.1 | 38.1 | 43.8 | 54.8 | 75.0 | 94.0 |
| merge values, CaM style | 7.8 | 16.9 | 31.0 | 47.0 | 72.5 | 94.0 |
| first and newest tokens (StreamingLLM) | 17.0 | 26.1 | 33.4 | 46.2 | 70.9 | 94.0 |
<!-- /table -->

The same, per task:

<!-- table:by-task -->
| 25% / 50% of the slots | needle | one of three needles | count with negation | copy 16 words |
| --- | ---: | ---: | ---: | ---: |
| **ours**: merge, protect, restore | 100.0 / 100.0 | 96.5 / 97.0 | 79.0 / 84.5 | 5.0 / 18.0 |
| evict, same protection | 100.0 / 100.0 | 96.5 / 97.5 | 59.5 / 76.0 | 9.0 / 35.0 |
| evict by attention (H2O) | 38.0 / 76.5 | 42.5 / 68.5 | 61.5 / 75.5 | 11.5 / 40.0 |
| merge naively | 45.0 / 65.0 | 28.5 / 59.0 | 78.0 / 82.0 | 1.0 / 13.0 |
| merge values, CaM style | 23.0 / 58.0 | 14.5 / 49.0 | 20.5 / 41.5 | 9.5 / 39.5 |
| first and newest tokens (StreamingLLM) | 25.5 / 49.5 | 25.5 / 45.5 | 29.5 / 43.0 | 24.0 / 47.0 |
<!-- /table -->

Four tasks at five cache sizes make 20 comparisons per rival. A difference counts when its paired 95% bootstrap interval excludes zero:

<!-- table:duels -->
| ours against | ahead | level | behind |
| --- | ---: | ---: | ---: |
| evict, same protection | 3 | 13 | 4 |
| evict by attention (H2O) | 13 | 3 | 4 |
| merge naively | 15 | 4 | 1 |
| merge values, CaM style | 15 | 2 | 3 |
| first and newest tokens (StreamingLLM) | 15 | 0 | 5 |
| ours without restore | 3 | 16 | 1 |
<!-- /table -->

- **Protection decides, not merging.** Against eviction with the same protected tokens, ours is mostly level: better at counting, worse at copying.
- **Without protection, evicting is mostly the better choice.** H2O-style eviction scores higher than naive merging from 35% of the slots upwards, but lower at 15%. It scores higher than CaM-style merging at every size.
- **Copying is our weak spot.** An averaged slot no longer holds exact words. Keeping only the newest tokens copies better than ours does.

### Ablations

Share of prompts answered exactly (%), averaged over the four tasks:

<!-- table:ablations -->
| protection | restore | 15% | 25% | 35% | 50% | 75% |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| yes | yes | 61.5 | 70.1 | 72.4 | 74.9 | 82.1 |
| yes | no | 65.6 | 70.0 | 71.1 | 73.2 | 81.8 |
| no | yes | 32.1 | 44.6 | 50.2 | 58.9 | 75.1 |
| no | no | 28.1 | 38.1 | 43.8 | 54.8 | 75.0 |
<!-- /table -->

Restore helps a little at 35% and 50% of the slots. At 15% it hurts, because the returning tokens crowd out the others.

## What we could not reproduce

- **Merging beating eviction.** CaM reports that merging keeps more quality than evicting. Our CaM-style baseline loses to H2O-style eviction at every cache size. It is our own version of the idea, on one small model and tasks that need exact words, so this says little about the original.
- **A clear gain from undoing merges.** We expected restore to help most when the cache is smallest. The opposite happened.
- **Results on large models.** We did not run a pretrained model. Nothing here confirms or refutes the published numbers on Llama-class models.
- **Speed.** We count cache slots. The papers also report throughput; we did not measure it.

## Prior art

Novelty status: we found no defensible new technique here; this is a reproduction and benchmark study.

- **Merging the cache:** [CaM](https://proceedings.mlr.press/v235/zhang24n.html), [KVMerger](https://arxiv.org/abs/2407.08454), [WeightedKV](https://arxiv.org/abs/2503.01330), [ZSMerge](https://arxiv.org/abs/2503.10714), [D2O](https://arxiv.org/abs/2406.13035).
- **Evicting from it:** [H2O](https://arxiv.org/abs/2306.14048), [StreamingLLM](https://arxiv.org/abs/2309.17453).
- **Reversible compression at the API level:** LiteLLM's [`compress()`](https://docs.litellm.ai/docs/completion/prompt_compression) returns stubs and a retrieval tool; [ChatCLI](https://github.com/diillson/chatcli) has a reversible compression layer.

The matching and the mass term come from [Token Merging](https://arxiv.org/abs/2210.09461) for vision transformers. [KeepKV](https://arxiv.org/abs/2504.09936) also aims at merging without lasting loss.

What we add is the comparison: merging and evicting under the same protected classes, with a model small enough to rerun on a laptop. Protection and restore are ablations here, not inventions.

## Development

```bash
bash scripts/setup.sh                                             # once
.venv/bin/chronos-context eval --method ours --ratio 0.35         # one method on one task
.venv/bin/chronos-context bench --full --out results/mbb.json     # everything: 34 minutes on eight cores
(cd site && npm run dev)                                          # the page, on a local port
.venv/bin/chronos-context report                                  # refresh the tables above
bash scripts/check.sh                                             # the quality gate
```

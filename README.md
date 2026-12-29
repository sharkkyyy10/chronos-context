# ChronosContext

> Merge what's redundant, keep what matters, undo when needed.

A transformer remembers a text as one key-value pair per token. This project studies what to do when that memory is full: merge similar entries, or evict them. It runs on a CPU, with a small model whose weights are in this repository.

**Live:** https://chronos-context.shantpaulchanditala.workers.dev

![A cache after reading 320 tokens: merged tokens appear as numbered bubbles, protected tokens carry a lock](docs/figure.png)

## What it is, and what it is not

It is a reproduction and benchmark study. Every method gets the same hard limit on cache slots, and one evicting method also gets the same protected tokens as ours. Three findings:

1. **Locking exact tokens matters more than the choice between merging and evicting.** With 15% of the slots, locking numbers, names, dates, negations and the question raises our score from 32% to 62% of the prompts.
2. **With the same tokens locked, merging is not better overall.** It counts better, probably because a merged slot remembers how many tokens it stands for. It copies worse, because an averaged slot no longer holds exact words.
3. **Undoing merges on demand gains little.** It adds 1.6 points with half of the slots and costs 4.1 points with 15%.

It is not a drop-in speed-up for a language model. We did not test a pretrained one.

## Quickstart

You need Python 3.11 or newer, Node.js 22 or newer, and bash.

```bash
git clone https://github.com/sharkkyyy10/chronos-context
cd chronos-context
bash scripts/setup.sh
.venv/bin/chronos-context eval --method ours --ratio 0.35 --task needle
.venv/bin/chronos-context eval --method evict_h2o --ratio 0.35 --task needle
```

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

### Selective amnesia

Do instructions at the start of a prompt fade together as the cache shrinks? Each of 200 prompts opens with three instructions, followed by a long text. Instructions obeyed (%), with 15% of the slots:

<!-- table:obeyed -->
| 15% of the slots | say a word | sign a name | give a number | pick the allowed colour |
| --- | ---: | ---: | ---: | ---: |
| **ours**: merge, protect, restore | 49.0 | 100.0 | 100.0 | 35.3 |
| evict, same protection | 94.8 | 100.0 | 100.0 | 49.7 |
| evict by attention (H2O) | 100.0 | 100.0 | 100.0 | 60.8 |
| merge naively | 92.9 | 92.1 | 96.7 | 50.3 |
| merge values, CaM style | 100.0 | 100.0 | 100.0 | 58.8 |
| first and newest tokens (StreamingLLM) | 0.0 | 0.0 | 0.0 | 0.0 |
| full cache | 100.0 | 100.0 | 100.0 | 57.5 |
<!-- /table -->

Points between the best and the worst kind (0 is even). The model never learned to pick the allowed colour: it is right about as often as a coin flip even with a full cache, so that kind is left out here.

<!-- table:spread -->
| cache slots | 15% | 25% | 35% | 50% | 75% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ours**: merge, protect, restore | 51.0 | 4.5 | 1.3 | 0.0 | 0.0 | 0.0 |
| evict, same protection | 5.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| evict by attention (H2O) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| merge naively | 4.7 | 4.5 | 0.0 | 0.7 | 0.0 | 0.0 |
| merge values, CaM style | 0.0 | 0.0 | 0.0 | 0.7 | 0.0 | 0.0 |
| first and newest tokens (StreamingLLM) | 0.0 | 0.7 | 0.7 | 2.2 | 1.4 | 0.0 |
| ours without restore | 17.4 | 3.2 | 1.9 | 0.0 | 0.0 | 0.0 |
| ours without protection | 6.2 | 2.2 | 0.7 | 0.0 | 0.0 | 0.0 |
<!-- /table -->

- **The published effect shows up with our method.** With 15% of the slots it still signs the right name and gives the right number, but says the right word in only half of the prompts.
- **Protection and restore do not make forgetting fairer.** We expected them to. Protection moves the loss to whatever is not locked, and restore adds to it.
- **An even score can be an even failure.** With 15% of the slots, keeping the first and newest tokens forgets every instruction.

This follows [The Pitfalls of KV Cache Compression](https://arxiv.org/abs/2510.00231) (ACL 2026), which found the effect on large models with eviction. Related: a [security analysis of cache compression](https://aclanthology.org/2026.acl-long.1123/) (ACL 2026), where merging weakened safety behaviour. Building the site with `MOONSHOT=0` leaves the study out.

## What we could not reproduce

- **Merging beating eviction.** CaM reports that merging keeps more quality than evicting. Our CaM-style baseline loses to H2O-style eviction at every cache size. It is our own version of the idea, on one small model and tasks that need exact words, so this says little about the original.
- **A clear gain from undoing merges.** We expected restore to help most when the cache is smallest. The opposite happened.
- **Results on large models.** We did not run a pretrained model. Nothing here confirms or refutes the published numbers on Llama-class models.
- **Speed.** We count cache slots. The papers also report throughput; we did not measure it.

## How it works

1. **Tag.** Rules mark numbers, names, dates, negations and the question. They look at tokens only and never at the task. These tokens and the newest 64 are locked.
2. **Match and merge.** When room is needed, older slots are paired by the similarity of their keys. The most similar pairs become one slot, averaged by mass. Mass is the number of tokens a slot stands for, and attention adds its logarithm to the slot's score. A slot of three identical tokens therefore gets the attention that the three would have got.
3. **Keep the originals.** Merged keys and values go to a side store, as 16-bit numbers compressed with zstd.
4. **Restore.** If a merged slot draws more than 20% of an attention head in two single-token steps in a row, up to 32 of its tokens return before the next step. Other slots merge to make room, so the limit always holds.

The testbed is a four-layer transformer with 1.9 million weights, trained from scratch on synthetic text. Training again on the same machine (13 to 18 minutes) gave exactly the same weights, and a second full benchmark run gave the same `results/mbb.json`. The full design is in [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md); [docs/DEVIATIONS.md](docs/DEVIATIONS.md) lists every departure from it.

`results/mbb.json` follows the format of the Meaning Budget Benchmark. Its budget unit is `percent_kv`: live cache slots as a percentage of the prompt's tokens. This is an exception, since the sibling projects count tokens or bytes.

## Honest limits

- One small model and a made-up language. The ranking of methods may differ on large models.
- Restoring needs the originals. The compressed side store takes 42% to 84% of the full cache at 16-bit precision. It is ordinary memory, not attention slots, but it is not free.
- The tagger knows this language perfectly. In real text, telling names and dates apart is harder and makes mistakes.
- Two of the four tasks ask for numbers, which are locked. Protection is bound to help there; the copying task shows where it does not.
- The baselines are our own versions of the published ideas, not the authors' code.
- We count slots, not seconds. Matching costs time that evicting does not.

## Privacy

The command line tool never uses the network. The site is static: no cookies, no analytics, no third-party requests.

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
.venv/bin/chronos-context train --out checkpoints/tiny.pt           # train the model again
(cd site && npm run dev)                                          # the page, on a local port
.venv/bin/chronos-context report                                  # refresh the tables above
bash scripts/check.sh                                             # the quality gate
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow, [SECURITY.md](SECURITY.md) for reporting issues and [CITATION.cff](CITATION.cff) for citing. MIT licence.

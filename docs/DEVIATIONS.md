# Deviations from the build plan

Everything below differs from [BUILD_PLAN.md](BUILD_PLAN.md) or settles something it left open, with the reason.

## Toolkit and site

- **CSP:** the `<meta>` tag omits `frame-ancestors`. Browsers ignore that directive there and log a console
  error, which the required zero-console-errors test rejects. The preview server sends it as a header instead.
- **MBB validator:** section 13 names `scripts/validate_mbb.py`; the appendix and `check.sh` use
  `scripts/validate_mbb.mjs`, which is the one shipped.
- **MBB unit:** `budget_unit` is `percent_kv` (live slots as a percentage of the prompt's tokens), as section 9
  allows for this project.
- **Pre-commit hook:** the appendix version pipes the staged diff into `grep -q`. With `pipefail`, a match near
  the top of a large diff ends the pipe early and counts as "no match", so the hook lets it through.
  `tests/test_hooks.py` proves this; the shipped hook reads the diff from a here-string.
- **Deploy script:** two lines differ from the appendix. Cloudflare answers asset uploads with HTTP 202, which the
  script rejected. The check of the page fallback piped `curl` into `grep -q`, which closes the pipe early and
  fails under `pipefail`, like the hook above.

## Testbed

- **Training takes 13 to 18 minutes** with eight threads on a laptop CPU that was also doing other work, not 6. It
  reads 15 million tokens; counting is learned last and needs them. A second training on the same machine gave the
  same weight hash.
- **Five tasks are trained, not four.** The instruction study of section 4 must run on the committed checkpoint, so
  its task is part of the training mix from the start.
- **Copy drills.** The first 300 steps only repeat random blocks. Without them the model learned to copy nothing in
  the same time.
- **The question ends in the key** ("code of Rosa", "count not red") so that a model this small can bind it. With a
  shared last word it answered one of three needles at random.
- **Counts go up to 4 per colour.** A list has up to 21 items in three colours.
- **The hash covers the weights,** not the file, so it does not depend on the archive format. `check_ckpt.py` also
  checks that the training plan in the code is the one behind the checkpoint.
- **pytest-xdist** is an extra development dependency: it runs the tests in parallel.

## Method

- **The threshold gives way to the budget.** The plan asks for pairs at least τ similar and for a budget met within
  2%. When too few pairs are similar enough, τ falls in steps of 0.1 until the budget fits.
- **Room is made before tokens arrive,** so no layer ever holds more slots than allowed, not even for a moment.
  The 64-token window counts the arriving tokens. Single steps free up to 8 slots at once to save matching rounds.
- **Matching runs whenever room is needed,** which is every 32 tokens (the stride) while reading.
- **Only single-token steps count towards a restore,** and the attention that counts is the largest over the heads.
- **A restore pays first.** Other slots merge to free the space. At most 32 tokens return at once; if the slot holds
  more, those that best match the current query return and the rest stay averaged.
- **Restored tokens are left alone for 8 steps,** unless the budget cannot be met otherwise.
- **τ, ρ and the limits were checked on seed 777 only.** Changing them made little difference, so the plan's values
  stayed. The benchmark uses seed 1234.

## Benchmark

- **Extra baseline `evict_protect`:** eviction by attention with the same locked classes as ours. Without it, a
  comparison of merging with evicting would really be a comparison of protection with no protection.
- **Extra ablation `window_only`:** merging with the recent window but no protected classes.
- **The full run uses 200 prompts per task** and takes 34 minutes on eight cores. The quick run uses four methods,
  one budget and 512-token prompts. A second full run gave the same `mbb.json` byte for byte.
- **Ablations are named `ablation:…`** in `mbb.json`, so that only real alternatives count as baselines.
- **Quality is the share of prompts answered exactly,** averaged over the four tasks. The interval resamples prompt
  numbers across all tasks together.

## Site and instruction study

- **The recorded run is chosen,** not drawn at random: the first of the candidates that restores tokens and answers
  correctly. The caption says so.
- **The figure has a layer picker.** Slots differ from layer to layer, so there is no single picture of "the" cache.
- **Tables in the README and numbers in the site's text come from the result files.** `chronos-context report` fills
  the tables, and a test fails when they are out of date.
- **One kind of instruction is not scored for fairness.** The model never learned to pick the allowed one of two
  colours. Its numbers are shown, but the spread between kinds leaves it out.
- **The instruction study is on by default.** Its tests pass and it reproduces the uneven loss. The hoped-for effect
  of protection and restore did not appear; README and site report that.

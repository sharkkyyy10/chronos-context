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

## Testbed

- **Training takes 18 minutes** on an eight-core laptop CPU that was also doing other work, not 6. It reads 15
  million tokens; counting is learned last and needs them.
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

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

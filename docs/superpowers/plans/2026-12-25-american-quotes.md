# American quotes: plan

Spec: [design](../specs/2026-12-25-american-quotes-design.md). Tests first in each task; CPU only (the GPU is on hold).

1. `options.implied_vols` and `services` (`tests/test_american_quotes.py`): vols planted with `baw`, `bjs` and `tree` come
   back; Black-76 on the same premiums is higher; `bachelier`, unknown names and `steps < 1` are `ConfigError`; the default
   is unchanged; the surface goes through the planted vols.
2. Command, API, `[parameters.iv]`: `--model baw`; the key in the file; the API refuses `bachelier` and too much work (422).
3. `factor_attribution` with a constant factor; `survivorship_bias` with a partial year.
4. Documents (configuration.md, config.example.toml, quick start, llms-full, README, future_features, CHANGELOG
   "Unreleased"), a section in notebook 14, full suite, review, PR.

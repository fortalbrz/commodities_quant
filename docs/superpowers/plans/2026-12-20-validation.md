# Validation of backtests Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline; the author chose it by default
> in the autonomous period). Steps use checkbox (`- [ ]`) syntax. Every task is TDD: the test is written and run first.

**Goal:** Deflated Sharpe, multiple-testing adjusters and haircut, Reality Check / SPA, PBO by CSCV, bootstrap CIs and
purged splits, exposed through `validate_run`, `commodities-quant validate`, `POST /v1/validate` and notebook 10.

**Architecture:** one pure module `validation.py` (NumPy, the bootstrap product on `xp`), `sweep_returns` in `sweep.py`,
one service, one CLI command, one API route, one executed notebook. The bootstrap indices are drawn on the host from
`SeedSequence`, so results agree across devices.

**Tech Stack:** NumPy, pandas, `commodities_quant.backend.array_module`, `special.norm_cdf/norm_ppf`; tests use
`statistics.NormalDist`, `statsmodels` and `arch` (extra `stats`, `importorskip`); notebook uses plotly.

**Spec:** [`docs/superpowers/specs/2026-12-20-validation-design.md`](../specs/2026-12-20-validation-design.md) (authority;
formulas, conventions and the builder-check rulings live there).

## Global Constraints

- Per-period Sharpe inside formulas, annualised (`x sqrt(252)`) in tables; non-excess kurtosis (normal = 3).
- `from __future__ import annotations`, Google docstrings, absolute imports, frozen dataclasses, no module-level mutable
  state; `ruff`, `pyrefly` and coverage >= 90 % stay green (`make check`).
- Data problems return NaN statistics and log; only configuration errors raise `ConfigError`.
- `numpy` randomness only through `np.random.default_rng(np.random.SeedSequence(seed))`.
- Public API changes update `README.md`, `llms.txt`, `llms-full.txt` (and the notebook list); `CHANGELOG.md` under 0.1.1.
- After any `uv sync` use `uv sync --all-extras --group notebooks`.

## Review Focus

Inputs the spec implies but no happy-path test exercises; each has a test in the owning task:

1. A sample shorter than `2 * n_blocks` rows, or one trial: NaN report, verdict `"inconclusive"`, no exception (Task 7).
2. A trial with zero variance (flat returns): Sharpe NaN, no division warning, the other trials still ranked (Tasks 2, 5, 7).
3. Identical columns (ties) in PBO ranks: average ranks, PBO still in [0, 1] (Task 5).
4. `n_boot` large enough to exceed the memory budget: chunked result equals the unchunked one (Task 4).
5. NaN in the JSON of `POST /v1/validate` is `null`, not an invalid token (Task 8).

## File structure

- Modify `src/commodities_quant/sweep.py`: `sweep_returns`.
- Create `src/commodities_quant/validation.py`: everything numeric (about 600 lines).
- Modify `services.py` (`ValidationRun`, `validate_run`), `cli.py` (`validate`), `api.py` (route, body).
- Create `tests/test_validation_sharpe.py`, `test_validation_bootstrap.py`, `test_validation_pbo_splits.py`,
  `test_validate_services.py`, `tests/test_validation_notebook.py`; extend `tests/test_sweep.py`.
- Create `notebooks/_build/10_validation.py`, `notebooks/10_validation.ipynb`, `scripts/bench_validation.py`; `Makefile` target `nb-10`.

---

### Task 1: `sweep_returns`

**Files:** Modify `src/commodities_quant/sweep.py`; test `tests/test_sweep.py`.

**Interfaces:** Produces `sweep_returns(panel, lookbacks, skips=(21,), vol_windows=(60,), target=0.10, costs=None,
device=None, max_bytes=2**30) -> pd.DataFrame` (rows = `panel.pnl.index`, columns `MultiIndex` names
`("lookback", "skip", "vol_window")` in `momentum_sweep` grid order, daily net returns, NaN before the first held row).
Same argument checks and skipped-combination log as `momentum_sweep`; an empty grid gives an empty frame.

- [ ] **Step 1: tests.** `test_sweep_returns_matches_sweep_rows`: for the existing synthetic panel fixture, each column
  through `performance(column)` equals the matching `momentum_sweep` row on `sharpe`, `ann_return`, `max_drawdown`
  (`pytest.approx(rel=1e-9)`); `test_sweep_returns_grid_order_and_nan_prefix` (column order == sweep table order; the
  first rows are NaN, then finite); `test_sweep_returns_invalid_arguments` (`ConfigError` as the sweep).
- [ ] **Step 2:** run them, expect `ImportError`/FAIL.
- [ ] **Step 3:** refactor `_chunk` to also return the net array `(P, T)`; add an internal `_sweep(...)` used by both
  public functions; `sweep_returns` masks rows before each combination's `start` with NaN and returns the frame
  (net moved with `to_numpy`). `momentum_sweep` output must not change (existing tests green).
- [ ] **Step 4:** `uv run --no-sync pytest tests/test_sweep.py -q --no-cov` all green.
- [ ] **Step 5:** commit `feat(sweep): sweep_returns, the per-combination daily net returns`.

### Task 2: Sharpe inference

**Files:** Create `validation.py` (first part); test `tests/test_validation_sharpe.py`.

**Interfaces:** Produces `probabilistic_sharpe`, `min_track_record`, `expected_max_sharpe`, `sharpe_pvalue`,
`deflated_sharpe` and frozen `DeflatedSharpe(column, sharpe, annual_sharpe, sr0, annual_sr0, psr0, dsr, n_trials, n_obs,
skew, kurtosis, trial_variance)` exactly as in the spec; helper `_moments(returns: ndarray) -> (sr, n, skew, kurt)`
(per-period Sharpe ddof 1, `skew` = biased Fisher g1, kurtosis non-excess, over finite values).

- [ ] **Step 1: tests** (oracle `statistics.NormalDist`):
  `test_psr_normal_closed_form` (skew 0, kurt 3: `PSR == Phi((sr - b) sqrt(n-1) / sqrt(1 + sr^2/2))`);
  `test_psr_at_benchmark_is_half`; `test_psr_vectorised_and_nan_radicand` (radicand <= 0 -> NaN);
  `test_min_track_record_closed_form_and_inf_when_not_above` ; `test_expected_max_sharpe_known_value` (N=10, V=1 ->
  `0.4228 * z(0.9) + 0.5772 * z(1 - 1/(10 e))` within 1e-9, N=1 -> 0.0, grows with N);
  `test_sharpe_pvalue_is_one_minus_psr`; `test_deflated_sharpe_noise_is_conservative` (200 seeded sims of 50 noise
  columns x 750 rows: share with `dsr >= 0.95` <= 0.10); `test_deflated_sharpe_planted_edge` (annual Sharpe about 2
  among noise: `dsr >= 0.95`); `test_deflated_sharpe_flat_column_ignored` (a zero-variance column does not break it and
  is not counted in `n_trials`); `test_deflated_sharpe_series_input` (a Series = one trial, `sr0 == 0`).
- [ ] **Step 2:** run, expect FAIL (module missing).
- [ ] **Step 3:** implement with `special.norm_cdf/norm_ppf` on NumPy (`np`) for scalars and arrays; `deflated_sharpe`
  picks the best finite-Sharpe column, `trial_variance` = ddof-1 variance of the finite per-period Sharpe ratios,
  `n_trials` default = finite columns; log + NaN fields when fewer than 2 observations.
- [ ] **Step 4:** green. **Step 5:** commit `feat(validation): PSR, minimum track record, expected max Sharpe, DSR`.

### Task 3: multiple testing and haircut

**Files:** `validation.py`; test appended to `tests/test_validation_sharpe.py`.

**Interfaces:** Produces `adjust_pvalues(pvalues, method="holm")` (`bonferroni | holm | bh | bhy`, input order, monotone
in the sorted order, clipped to 1, NaN preserved and excluded from `m`), `haircut_sharpe(annual_sharpes, n_obs,
method="holm", periods=252)` and `hlz_hurdle(n_tests, level=0.05)`; unknown method -> `ConfigError`.

- [ ] **Step 1: tests:** hand-worked vector (`p = [0.01, 0.04, 0.03, 0.005]`: Bonferroni `[0.04, 0.16, 0.12, 0.02]`; Holm
  `[0.03, 0.06, 0.06, 0.02]`; BH `[0.02, 0.04, 0.04, 0.02]`; BHY = BH x `c(4) = 2.0833`, `[0.0417, 0.0833, 0.0833, 0.0417]`);
  `test_adjusters_match_statsmodels` (`multipletests` methods `bonferroni`, `holm`, `fdr_bh`, `fdr_by`, 200 random vectors,
  `importorskip`); `test_adjust_nan_passthrough`; `test_haircut_hlz_round_trip` (m = 1 Bonferroni: haircut 0 for a
  t = 4 Sharpe; with `m = 100` it is in (0, 1) and decreasing in the Sharpe; `p_adj = 1` -> 1; a Sharpe <= 0 -> NaN);
  `test_hlz_hurdle` (`m = 1` -> 1.95996 within 1e-4; `m = 100` -> 3.48 +- 0.02; unknown method rejected on `adjust_pvalues`).
- [ ] **Steps 2-4:** run FAIL, implement (BHY `c(m) = sum_{i<=m} 1/i`; step-down/up by sort order), green.
- [ ] **Step 5:** commit `feat(validation): p-value adjusters, HLZ haircut and hurdle`.

### Task 4: stationary bootstrap, Reality Check / SPA, bootstrap CI

**Files:** `validation.py`; test `tests/test_validation_bootstrap.py`.

**Interfaces:** Produces `stationary_indices(n_obs, n_boot, mean_block, seed) -> ndarray[int64](n_boot, n_obs)`;
internal `_boot_means(x, idx_chunks, xp)` computing `W @ x` (`W` the count matrix of one chunk of resamples /
`n_obs`), chunked by `_BYTES_BUDGET`; `reality_check(returns, benchmark=None, n_boot=2000, mean_block=None, seed=0,
device=None) -> SPAResult`; `bootstrap_ci(returns, n_boot=2000, mean_block=None, level=0.95, seed=0, periods=252,
device=None) -> BootstrapCI(sharpe, sharpe_lo, sharpe_hi, max_drawdown, dd_lo, dd_hi, sharpe_samples, dd_samples,
level, n_boot, mean_block)`; frozen `SPAResult` as in the spec. Module constant `VALIDATION_GPU_PAYS = False` (decided in
Task 7); `_resolve(device)` as in `sweep.py`. Default block `max(2, round(n_obs ** (1/3)))`; `n_boot >= 1`, `level` in
(0, 1), `mean_block >= 1`, else `ConfigError`.

- [ ] **Step 1: tests:** `test_indices_range_dtype_and_seed` (in `[0, n)`, int64, same seed identical, other seed
  differs); `test_indices_mean_block_length` (the mean run length of consecutive `+1 mod n` steps over 400 x 2000 within
  10 % of `mean_block`); `test_count_matrix_mean_equals_gather` (`W @ x` equals `x[idx].mean(axis=1)` to 1e-12);
  `test_chunking_does_not_change_results` (tiny budget == default; Review Focus 4);
  `test_reality_check_reference_loop` (a plain-Python loop with the same indices reproduces `statistic_*` and the
  p-values exactly: RC `p = share(max_k sqrt(n)(mean* - mean) >= V)`, SPA as in the spec);
  `test_spa_p_value_ordering` (`p_lower <= p_consistent <= p_upper` on 20 random datasets);
  `test_reality_check_size_and_power` (40 seeded null datasets of 30 zero-mean columns: RC rejects at 5 % in <= 0.12 of
  them; one planted edge column: `p_consistent < 0.05`); `test_spa_matches_arch` (`importorskip("arch")`; a dataset with
  an obvious edge: `p_consistent` within 0.06 of `arch.bootstrap.SPA(...).pvalues["consistent"]` at 4000 replicates, and
  a null dataset: both above 0.2); `test_bootstrap_ci_brackets_and_coverage` (point inside the interval; 200 seeded
  series of 750 days: the 90 % Sharpe interval covers the true Sharpe in 0.80 to 0.97 of them); `test_bootstrap_ci_drawdown`
  (`dd_lo <= max_drawdown`-ish: the point is within `[dd_lo * 0.5, dd_hi * 1.5]`, drawdowns >= 0);
  `test_device_parity_cpu_vs_gpu` (same indices, `rtol=1e-9`; skipped without a GPU as the project's tests do);
  invalid arguments raise `ConfigError`; a DataFrame benchmark mismatch (length) raises `ConfigError`.
- [ ] **Steps 2-4:** run FAIL; implement `stationary_indices` as in the spec (`last_jump = maximum.accumulate(where(jump,
  t, 0))`, `idx = (start[last_jump] + t - last_jump) % n`), counts through one `np.bincount`; `omega_k` = std over
  the bootstrap of `sqrt(n) mean*`; flat or NaN columns are dropped with a log; green.
- [ ] **Step 5:** commit `feat(validation): stationary bootstrap, Reality Check, SPA, bootstrap intervals`.

### Task 5: probability of backtest overfitting

**Files:** `validation.py`; test `tests/test_validation_pbo_splits.py`.

**Interfaces:** Produces `pbo(returns, n_blocks=16, device=None) -> PBOResult(pbo, prob_loss, logits, is_sharpe,
oos_sharpe, n_combinations, n_blocks, n_trials)`; `n_blocks` even and >= 4 else `ConfigError`; needs >= 2 finite
columns and >= `2 * n_blocks` rows else a NaN result (logged).

- [ ] **Step 1: tests:** `test_pbo_matches_bruteforce_loop` (8 blocks, 6 trials: a double loop over combinations with
  explicit pooled Sharpe and average ranks equals the vectorised `logits`, exactly sorted-equal);
  `test_pbo_combination_count` (`C(S, S/2)`); `test_pbo_noise_near_half` (40 noise trials x 1600 rows: 0.35 to 0.65);
  `test_pbo_planted_edge_low` (one column with a real edge: `pbo < 0.1`, `prob_loss == 0`); `test_pbo_scale_invariant`
  (returns x 100 same result); `test_pbo_ties_and_flat_columns` (duplicated columns and one flat column: finite,
  in [0, 1]; Review Focus 2 and 3); `test_pbo_short_or_single_trial_is_nan` (no exception);
  `test_pbo_invalid_blocks`.
- [ ] **Steps 2-4:** run FAIL; implement block sums `(S, K)` of `r`, `r^2` and counts, combination mask matrix
  `(C, S)` from `itertools.combinations`, in-sample sums `mask @ block_sums` (on `xp`), complement for out-of-sample,
  Sharpe from sums, `argmax` selected trial per combination, ascending average ranks out of sample, logits as in the
  spec; green.
- [ ] **Step 5:** commit `feat(validation): probability of backtest overfitting (CSCV)`.

### Task 6: purged splits

**Files:** `validation.py`; test appended to `tests/test_validation_pbo_splits.py`.

**Interfaces:** Produces frozen `Split(train, test)` and `purged_kfold(n_obs, n_splits=5, horizon=0, embargo=0)`,
`walk_forward(n_obs, train_size, test_size, step=None, horizon=0, expanding=False)` as in the spec; `ConfigError` on
`n_splits < 2`, sizes < 1, `n_splits > n_obs`, or a first window that does not fit.

- [ ] **Step 1: tests:** `test_kfold_without_purge_partitions` (tests partition `range(n)`, train = complement);
  `test_kfold_excluded_rows_exact` (`horizon=3, embargo=5`: for test `a..b` the excluded rows are exactly
  `a-3 .. b+5`; `horizon=6, embargo=2`: `a-6 .. b+6`; clipped to `[0, n)`); `test_kfold_no_label_overlap` (for every
  split no train row `i` has `[i, i+h]` intersecting `[a, b+h]`); `test_walk_forward_order_and_purge` (every train row
  before the test start, the last `horizon` train rows purged, windows roll by `step`, expanding keeps the start at 0);
  `test_splits_are_sorted_int64`; invalid arguments.
- [ ] **Steps 2-4:** FAIL, implement (`np.array_split` style contiguous folds), green.
- [ ] **Step 5:** commit `feat(validation): purged and embargoed K-fold and walk-forward splits`.

### Task 7: `validate_trials`, report and GPU benchmark

**Files:** `validation.py`; `scripts/bench_validation.py`; test `tests/test_validation_report.py` (new).

**Interfaces:** Produces `validate_trials(returns, n_trials=None, n_boot=1000, mean_block=None, n_blocks=16, seed=0,
periods=252, device=None) -> ValidationReport(table, best, dsr, pbo, spa, ci, n_trials, n_obs, first_row, verdict)`,
frozen; `table` columns `annual_sharpe, psr, pvalue, p_holm, p_bhy, haircut_holm, haircut_bhy` indexed like the input
columns, computed on the common sample; `verdict` per the spec (`robust` / `overfit` / `inconclusive`).

- [ ] **Step 1: tests:** `test_report_planted_edge_is_robust` (60 noise columns + one real edge, 1500 rows: verdict
  `robust`, `best` is the edge); `test_report_pure_noise_is_not_robust` (several seeds: never `robust`; `pbo` in
  0.3-0.7); `test_report_common_sample_and_ragged_nan` (columns starting at different rows: `n_obs` equals the
  intersection, all-NaN column dropped, logged via `caplog`); `test_report_degenerate_inputs` (Review Focus 1: one
  column, fewer than `2 * n_blocks` rows, all-flat columns: NaN fields, verdict `inconclusive`, no exception);
  `test_report_table_columns_and_order`; `test_report_deterministic_and_seed_sensitive`;
  `test_report_n_trials_override` (larger `n_trials` lowers `dsr`).
- [ ] **Step 2-3:** FAIL; implement composing Tasks 2-5 (`ci` of the best column).
- [ ] **Step 4:** benchmark: `scripts/bench_validation.py` times `reality_check` (`T=5000, K=100, B=2000`) and
  `bootstrap_ci` on CPU and GPU, idle machine, prints a table and the parity error; run it (one GPU job, no other
  python in `nvidia-smi`); set `VALIDATION_GPU_PAYS` to the result with a dated comment like `sweep.py`'s; a test
  `test_validation_gpu_default_recorded` asserts the constant is a bool and `_resolve(None)` follows it.
- [ ] **Step 5:** commit `feat(validation): validate_trials report, GPU benchmark`.

### Task 8: service, CLI, API, docs

**Files:** `services.py`, `cli.py`, `api.py`; test `tests/test_validate_services.py` (+ cases in the existing
`test_cli.py`, `test_api.py` style); `README.md`, `llms.txt`, `llms-full.txt`, `CHANGELOG.md`, `docs/architecture.md`,
`docs/roadmap.md` (M8 line), `docs/future_features.md` (item 1 marked done).

**Interfaces:** Produces `validate_run(settings, assets, lookbacks, skips, vol_windows, target=0.10, cost_bps=2.0,
depth=1, n_boot=1000, mean_block=None, n_blocks=16, seed=0, device=None) -> ValidationRun(report, assets, skipped)`
(`report` None when no asset has data; same data loading as `sweep_run`, then `sweep_returns`, then `validate_trials`);
CLI `validate MOMENTUM ASSETS... [--lookbacks --skips --vol-windows --target --cost-bps --n-boot --block --blocks --seed
--device --depth --config --output]` (verdict line, DSR, PBO, SPA p, Sharpe CI, top-10 table; saves the table Parquet like
`sweep`; bad input -> exit 2 with `error: ...`, no data -> exit 1); API `POST /v1/validate` with a body model mirroring the
sweep's (`n_boot` capped by `MAX_BOOTSTRAP`), response `{verdict, best, n_trials, n_obs, dsr, pbo, spa, ci, table, assets,
skipped}`; NaN serialised as `null`.

- [ ] **Step 1: tests:** services on the `seeded` fixture of `test_services.py` (`validate_run` equals
  `validate_trials(sweep_returns(...))`; empty data -> `report is None`); CLI via `CliRunner` (happy path output contains
  the verdict, exit codes 0/1/2, a skip >= lookback grid rejected, `--n-boot` and `--blocks` validated); API via
  `TestClient` (200 body keys, 422 on `n_boot` above the cap, NaN -> `null` using `json.loads` strict: Review Focus 5,
  404 behaviour like the sweep for unknown asset).
- [ ] **Step 2-4:** FAIL, implement, update the docs (API names, CLI command, notebook 10 listed, changelog line,
  roadmap and `future_features.md`), green incl. `tests/test_docs.py`.
- [ ] **Step 5:** commit `feat: validate service, CLI command and API route`.

### Task 9: notebook 10 and figure test

**Files:** Create `notebooks/_build/10_validation.py`, `notebooks/10_validation.ipynb`; `Makefile` (`nb-10`, `.PHONY`,
aggregate); `tests/test_validation_notebook.py`.

**Interfaces:** consumes everything above. Seven sections as in the spec (figures 1-7), each a question, one or two
figures (plotly, `cq` template, helpers of `09_gallery`), a short "what to see" verified against computed numbers. Worlds
built with seeded generators in the notebook (`noise` book, `edge` book, a momentum grid via `sweep_returns` on a
synthetic `AssetPanel`); one cell calls `services.validate_run` on the shipped seed data for the honest-uncertainty
figure.

- [ ] **Step 1: tests** (pattern of `test_gallery_notebook.py`): `test_has_at_least_eight_figures`; every figure titled,
  axis-titled and tagged "synthetic" or "seed data"; `test_each_cell_can_be_rerun_after_run_all` (copy the gallery test
  pattern); `test_stated_verdicts_hold` (the notebook's printed verdicts: noise book not `robust`, edge book `robust`).
- [ ] **Step 2-3:** FAIL; write the generator; `make nb-10` (`PYTHONUTF8=1`); read the rendered figures in Chrome
  (headless render script from the gallery work), fix layout issues, check every number in the text against the
  computed values.
- [ ] **Step 4:** size < 8 MB, no private paths (`tests/test_notebooks.py`), `uv run --no-sync pytest tests/test_validation_notebook.py -q --no-cov`.
- [ ] **Step 5:** commit `feat(nb10): validation notebook`.

### Task 10: gate, review, PR

- [ ] `make check` green (ruff, pyrefly, pytest, coverage >= 90 %); notebooks 02/09 not dirtied.
- [ ] `review-package` + fresh opus reviewer with this plan's Review Focus; ONE fix pass with TDD; deferred minors to the
  ledger; archive the ledger to `.superpowers/sdd/2026-12-19-autonomous/validation-ledger.md`, delete the workspace.
- [ ] Open the PR to `main` (REST); update memory STATE and the report (pt-BR).

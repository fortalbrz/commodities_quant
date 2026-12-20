# Validation of backtests: design

Status: approved by default (autonomous period, 2026-12-20; see "Decisions taken by default").
Source of the idea: item 1 of [`docs/future_features.md`](../../future_features.md).

## Intent

`momentum_sweep` tries a grid of parameters and ranks it by Sharpe. The best cell of a grid is biased upward by the
mere number of cells, and the toolkit has nothing that says by how much. A reader of a backtest (the author, a
reviewer of the thesis) needs to know, for any search the toolkit runs: how likely is it that the winner is luck, how
much of its Sharpe survives the number of trials, how wide is the honest uncertainty, and how out-of-sample would a
choice made in-sample have ranked. This feature answers those four questions with published, tested statistics, a
`validate` service shared by the CLI and the API, and a notebook that shows the effect on data where the truth is
known.

## Goals

1. **Sharpe inference**: probabilistic Sharpe ratio (PSR), minimum track-record length, expected maximum Sharpe of
   `N` trials and the deflated Sharpe ratio (DSR) (Bailey and Lopez de Prado 2012, 2014).
2. **Multiple testing**: adjusted p-values (Bonferroni, Holm, Benjamini-Hochberg, Benjamini-Yekutieli) of the trials'
   Sharpe ratios and the Harvey-Liu-Zhu haircut Sharpe (2016).
3. **Data-snooping tests**: White's Reality Check and Hansen's SPA (lower, consistent, upper p-values) on a matrix
   of trial returns against a benchmark (default 0), with the stationary bootstrap (Politis and Romano 1994).
4. **Probability of backtest overfitting** by combinatorially symmetric cross-validation (CSCV; Bailey, Borwein,
   Lopez de Prado and Zhu 2017).
5. **Bootstrap confidence intervals** of the Sharpe ratio and the maximum drawdown of one return series.
6. **Purged and embargoed splits**: K-fold and walk-forward (Lopez de Prado 2018, ch. 7) as index generators.
7. **Plumbing**: `sweep_returns` (the per-trial daily net returns the sweep already computes), `validate_trials`
   (pure, one call for everything above), `services.validate_run`, CLI `commodities-quant validate`, API
   `POST /v1/validate`, notebook `10_validation`, docs and tests.

## Non-goals

- No new strategy or signal. No machine-learning pipeline around the splits (only the index generators).
- No optimal block-length selection (Politis-White); a rule of thumb with an override.
- No combinatorial purged CV with path reconstruction; CSCV covers the overfitting probability.
- No false-discovery control by the Romano-Wolf step-down (StepM, MCS): the four adjusters above are enough for now.
- No claim about live performance anywhere in the output: every statistic is about the sample it was given.

## Anti-goals (what would make this a failure even if it runs)

- A p-value or probability that is not what its name says (every statistic is tested against a closed form, a
  brute-force reference or a published implementation).
- A "robust" verdict on pure noise, or an "overfit" verdict on a planted strong edge (Monte Carlo tests of both).
- Results that depend on the device, the chunk size or the number of workers beyond rounding.
- Silent handling of NaN, a too-short sample or a single trial (each returns NaN statistics with a log line, never
  a number that looks real).

## Constraints (from `AGENTS.md`)

Pure functions and frozen value objects; `xp = array_module(device)` for the heavy path; a GPU path stays only if a
recorded benchmark shows it faster end to end; seeded randomness from `SeedSequence`; errors derive from
`CommoditiesQuantError` (configuration errors only; data problems return NaN and log); public API changes update
`README.md`, `llms.txt`, `llms-full.txt`; every feature ships unit tests and a notebook section.

## Approaches considered

| | What | Trade-off |
|---|---|---|
| **A (picked)** | One in-house module `validation.py` (+ `sweep_returns`), NumPy/`xp` only, parity-tested against `arch` and `statsmodels` | No new runtime dependency; the bootstrap is one matrix product that runs on the GPU; deterministic across devices; more code than a wrapper |
| B | Wrap `arch.bootstrap` (SPA, RC) and `statsmodels` (`multipletests`) | Least code, but `arch` is an optional extra, CPU only, and DSR, PBO, haircut and splits do not exist there; the services would break without the extra |
| C | A `validation/` package, one file per topic | Clean for a larger API; premature for about 600 lines with shared helpers (the bootstrap is used by three of them) |

A also keeps B's strength: the tests compare the in-house SPA and adjusters against `arch` and `statsmodels` (extra
`stats`, installed in dev), which is the strongest available check.

## Design

### Units and conventions

Returns are daily net returns (the backtest `net` column), one column per trial. Sharpe ratios inside the formulas are
**per period** (mean / std, ddof 1), as the published formulas are; results meant for people (tables, CLI, API) are
also given **annualised** (`x sqrt(252)`, `PERIODS_PER_YEAR` of `performance`). Kurtosis is the non-excess
(normal = 3). "Trial" = one tried parameter set; `n_trials` is the number of columns unless overridden.

### `sweep.py`

`sweep_returns(panel, lookbacks, skips=(21,), vol_windows=(60,), target=0.10, costs=None, device=None, max_bytes=2**30)
-> pd.DataFrame`: rows = the panel's index, columns = a `MultiIndex` named `(lookback, skip, vol_window)` in the grid
order of `momentum_sweep`, values = the daily net return of each combination, NaN before its first held row. It runs
the same kernel (`_chunk`) as `momentum_sweep`, so `performance(column)` equals the sweep row to rounding (test).
`momentum_sweep` is unchanged for callers.

### `validation.py` (public names)

```python
probabilistic_sharpe(sharpe, n_obs, skew=0.0, kurtosis=3.0, benchmark=0.0) -> float | ndarray
min_track_record(sharpe, skew=0.0, kurtosis=3.0, benchmark=0.0, confidence=0.95) -> float | ndarray
expected_max_sharpe(n_trials, trial_variance) -> float                  # 0.0 for n_trials < 2
deflated_sharpe(returns, n_trials=None, periods=252) -> DeflatedSharpe  # returns: DataFrame (trials) or Series
sharpe_pvalue(sharpe, n_obs, skew=0.0, kurtosis=3.0) -> float | ndarray # one-sided, 1 - PSR(0)
adjust_pvalues(pvalues, method="holm") -> ndarray                       # bonferroni | holm | bh | bhy
haircut_sharpe(annual_sharpe, n_obs, adjusted_pvalue, periods=252) -> float | ndarray   # fraction lost, in [0, 1]
hlz_hurdle(n_tests, method="bonferroni", level=0.05) -> float           # t-statistic a single claim needs
reality_check(returns, benchmark=None, n_boot=2000, mean_block=None, seed=0, device=None) -> SPAResult
bootstrap_ci(returns, n_boot=2000, mean_block=None, level=0.95, seed=0, periods=252, device=None) -> BootstrapCI
pbo(returns, n_blocks=16, device=None) -> PBOResult
purged_kfold(n_obs, n_splits=5, horizon=0, embargo=0) -> list[Split]
walk_forward(n_obs, train_size, test_size, step=None, horizon=0, embargo=0, expanding=False) -> list[Split]
validate_trials(returns, n_trials=None, n_boot=1000, mean_block=None, n_blocks=16, seed=0, periods=252, device=None)
    -> ValidationReport
stationary_indices(n_obs, n_boot, mean_block, seed) -> ndarray[int64] (n_boot, n_obs)
```

Formulas (the contract the tests pin):

- **PSR** `= Phi( (SR - SR*) sqrt(n-1) / sqrt(1 - g3 SR + (g4 - 1)/4 SR^2) )`, `SR` per period, `g3` skewness, `g4`
  kurtosis. NaN when the radicand is <= 0 or `n_obs < 2`.
- **MinTRL** `= 1 + (1 - g3 SR + (g4 - 1)/4 SR^2) (z / (SR - SR*))^2`, `z = Phi^-1(confidence)`; `inf` when
  `SR <= SR*`.
- **Expected max Sharpe** `SR0 = sqrt(V) [ (1 - gamma) Phi^-1(1 - 1/N) + gamma Phi^-1(1 - 1/(N e)) ]`, `V` = variance
  (ddof 1) of the trials' per-period Sharpe ratios, `gamma` = Euler-Mascheroni.
- **DSR** `= PSR(SR_best; benchmark = SR0)`, with the best trial's own `n_obs`, skewness and kurtosis. `n_trials`
  defaults to the number of finite columns; a grid of correlated trials overstates the independent trials, so the
  parameter exists and the docstring says to pass an effective count when it is known.
- **p-values**: `sharpe_pvalue = 1 - PSR(SR; 0)` (normal approximation with the non-normality correction, one-sided
  `H0: SR <= 0`). Adjusters are the standard step-up / step-down procedures (BHY uses `c(m) = sum 1/i`); output is in the
  input order, monotone, clipped to 1.
- **Haircut** (HLZ): `t_adj = Phi^-1(1 - p_adj / 2)`-style inversion on the two-sided scale of the same `p`;
  `SR_adj = t_adj sqrt(periods) / sqrt(n_obs)`; haircut `= 1 - SR_adj / SR`, floored at 0 and capped at 1
  (a Sharpe whose adjusted p-value is 1 loses everything).
- **Stationary bootstrap**: the Politis-Romano resample with geometric block lengths of mean `mean_block`
  (default `max(2, round(n_obs ** (1/3)))`), indices drawn on the host from `np.random.default_rng(SeedSequence(seed))`,
  so a seed gives the same indices on every device. Resampled means are computed as `W @ X` with `W` the
  `(n_boot, n_obs)` count matrix (one bincount), which is the only step that runs on `xp`; chunked by a memory
  budget so the result does not depend on it.
- **Reality Check / SPA** on `f = returns - benchmark` (`n_obs` x `K`): `V_k = sqrt(n) mean(f_k)`; RC statistic
  `max(max_k V_k, 0)` with the bootstrap null centred at the sample mean; SPA studentised by the bootstrap standard
  error `omega_k` and recentred with the lower (`g = min(mean, 0)`), consistent (`g = mean * 1[V_k/omega_k <=
  -sqrt(2 log log n)]`) and upper (`g = mean`) rules of Hansen (2005): three p-values `p_lower <= p_consistent <=
  p_upper`. `SPAResult` carries `best` (column of the largest `V_k/omega_k`), the statistics, `n_boot`, `mean_block`.
- **CSCV / PBO**: trim the leading `n % n_blocks` rows, split into `n_blocks` (even, >= 4) equal contiguous blocks;
  for every one of the `C(n_blocks, n_blocks/2)` choices of in-sample blocks, the best in-sample trial (Sharpe from
  per-block sums, so every choice is a row of one matrix product) is ranked among all trials out of sample;
  `omega = rank / (K + 1)`, `logit = ln(omega / (1 - omega))`; `PBO = share(logit <= 0)`. `PBOResult` also holds the
  `logits`, the in-sample and out-of-sample Sharpe of the selected trial per combination (for the degradation plot)
  and `prob_loss` (share of combinations whose selected trial loses out of sample). Needs `K >= 2` trials.
- **`bootstrap_ci`**: Sharpe from `W @ r` and `W @ r^2`; the maximum drawdown (`performance` convention: cumulative
  sum of net returns, peak floored at 0) from the gathered resamples (`cummax` from `performance`); percentile
  intervals at `level`. Returns the point values, the bounds and the bootstrap samples.
- **Splits**: `Split(train, test)` frozen with sorted `int64` index arrays. A label at row `i` spans rows
  `i .. i + horizon`; a train row is purged when its span overlaps the test block, and rows `b+1 .. b+embargo` after a
  test block ending at `b` are embargoed. Walk-forward: train window then test window, rolled by `step`
  (default `test_size`), expanding if asked. Both raise `ConfigError` on impossible sizes.
- **`validate_trials`** returns `ValidationReport(table, best, dsr, pbo, spa, ci, n_trials, n_obs, verdict)`:
  `table` = one row per trial (`annual_sharpe, n_obs, psr, pvalue, p_holm, p_bhy, haircut_holm, haircut_bhy`), `best`
  = the column with the highest Sharpe, `ci` = `bootstrap_ci` of the best, `verdict` = `"robust"` when `dsr.dsr >= 0.95`,
  `pbo.pbo < 0.5` and `spa.p_consistent < 0.05`; `"overfit"` when none holds; `"inconclusive"` otherwise. Rows with
  any non-finite value are dropped first (count logged); fewer than 2 trials or fewer than `2 * n_blocks` rows give a
  report of NaN statistics and verdict `"inconclusive"`, never an exception.

### `services.py`

`validate_run(settings, assets, lookbacks, skips, vol_windows, target=0.10, cost_bps=2.0, depth=1, n_boot=1000,
mean_block=None, n_blocks=16, seed=0, device=None) -> ValidationRun(report, assets, skipped)`; `report` is None when no
asset has data. It loads the panel exactly as `sweep_run` does, calls `sweep_returns`, then `validate_trials`. A
`sharpe_run`-style service for one stored backtest is not added (YAGNI): `bootstrap_ci` is reachable from the same
report (CI of the best trial) and from the API/Python directly.

### CLI and API

`commodities-quant validate --assets ... --lookbacks ... --skips ... --vol-windows ... [--n-boot --block --blocks
--seed --device --output]` prints the verdict, the four headline numbers (DSR, PBO, SPA p, Sharpe CI) and the table of
the top trials; `POST /v1/validate` takes the same fields (limits as the other routes: `MAX_BOOTSTRAP` caps `n_boot`)
and returns the report as JSON (NaN as null).

### Notebook `10_validation`

Generator `notebooks/_build/10_validation.py`, same machinery as notebook 09 (plotly, `cq` template, JSON figures).
Synthetic worlds with a known answer, seeded, titles tagged "(synthetic, seeded)", plus one figure on the shipped
seed data (honest about its short history):

1. Same grid, two worlds: Sharpe of every trial in a pure-noise book and in a book with a planted trend, with the
   expected maximum under luck and the best trial marked.
2. DSR as the number of trials grows (best-of-N noise Sharpe versus the hurdle `SR0(N)`).
3. CSCV: logit histogram with PBO shaded, and in-sample versus out-of-sample Sharpe of the selected trial, noise vs edge.
4. Reality Check / SPA: bootstrap distribution of the maximum statistic with the observed value, noise vs edge.
5. Multiple testing: adjusted p-values and haircut Sharpe by method, and the t-hurdle against the number of tests.
6. Bootstrap uncertainty: Sharpe and maximum-drawdown distributions of the selected trial, and the same on seed data.
7. Purged K-fold and walk-forward timelines (train, test, purged, embargoed rows) as a Gantt-style figure.

A test reads each figure's JSON as in `tests/test_gallery_notebook.py` (title, axis titles, data tag), and checks the
reproducibility of the verdicts the text states.

## Testing (TDD; all offline)

- Closed forms with `statistics.NormalDist` as oracle: PSR, MinTRL, expected max Sharpe (including `N = 1`), p-value.
- Adjusters: hand-worked vectors and `statsmodels.stats.multitest.multipletests` parity (`importorskip`).
- RC / SPA: parity with `arch.bootstrap.SPA` p-values within a stated tolerance on a fixed dataset (`importorskip`);
  size under the null (rejection rate over seeded simulations) and power under a planted edge.
- DSR: Monte Carlo on noise (best-of-N is "significant" at about its nominal rate) and on a planted edge (DSR high).
- PBO: a brute-force loop reference equals the vectorised one; noise gives about 0.5; a planted edge about 0; the
  number of combinations is `C(S, S/2)`; scale invariance.
- Bootstrap: indices in range, mean block length near `mean_block`, same seed same result, CI covers the truth at
  about the nominal rate, CPU/GPU parity within tolerance when a GPU exists (the project's marker pattern).
- Splits: no overlap, purge and embargo exactly as defined, coverage of the test blocks, walk-forward ordering.
- `sweep_returns`: equals `momentum_sweep` rows through `performance`; grid order; NaN before the first held row.
- Services, CLI and API: as the sweep's (temporary store, `CliRunner`, `TestClient`), including the empty-data path.
- Docs sync (`tests/test_docs.py`) and notebook tests (`tests/test_notebooks.py`, the new figure test).

## Performance

A benchmark script `scripts/bench_validation.py` (like `bench_sweep.py`) times `reality_check` and `bootstrap_ci` on
CPU and GPU (`T = 5000`, `K = 100`, `B = 2000`); the module constant `VALIDATION_GPU_PAYS` records the result and
decides what `device=None` means. If the GPU does not win, it stays `False` and the path is kept only for parity.

## Decisions taken by default (autonomous period, no questions)

1. Scope = all six sub-items of item 1 of `future_features.md`, delivered as one module and one service.
2. Approach A (in-house) over wrapping `arch` (see the table).
3. Services deliver the sweep-validation use (`validate_run`); no separate single-backtest service.
4. Default `n_trials` = number of finite columns; effective-N estimation is left to the caller.
5. Verdict thresholds (0.95 / 0.5 / 0.05) are conventions, documented, not options.
6. Mean block length rule `max(2, round(T^(1/3)))`, override available.
7. Notebook number 10; synthetic worlds for the demonstrations, seed data for the honest-uncertainty figure.

## Left to the builder

Internal layout of `validation.py` (helpers, chunking); exact tolerances of the parity tests (stated in each test);
colours and layout of the figures within the `cq` template and the gallery conventions; the wording of CLI output.

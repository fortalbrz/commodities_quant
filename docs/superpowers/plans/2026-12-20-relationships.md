# Relationships (M6) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Lead-lag, cointegration, Johansen and unit-root tests for commodity series, as library functions, services,
CLI commands, API routes and notebook 07.

**Architecture:** `leadlag.py` (core, NumPy/CuPy; Granger needs the `stats` extra), `cointegration.py` and
`unitroot.py` (`stats` extra: statsmodels + `arch`), thin services over `asset_frames`, CLI and API shells.

**Tech Stack:** NumPy / CuPy (`array_module`), pandas 3, statsmodels 0.15, arch 9, scipy (via statsmodels), Typer +
Rich (`_ui`), FastAPI.

**Spec:** `docs/superpowers/specs/2026-12-20-relationships-design.md`

## Global Constraints

- Positive lag k = x leads y by k rows: `corr(x[t-k], y[t])`.
- Lead-lag runs on returns only; cointegration and unit roots on levels: roots `log(ratio_adjusted)`, spreads
  `difference_adjusted` (never logged); returns roots `log1p(ret)`, spreads `pnl`.
- Degenerate input (fewer than `stats.MIN_PAIRS` = 10 usable rows, constant or collinear series, too short for the
  lags) gives a NaN result and a warning log, never an exception.
- Core import never needs `stats` extras: statsmodels, scipy and arch are imported lazily; missing ->
  `DependencyError("... pip install 'commodities-quant[stats]'")`.
- Random draws only from `numpy.random.default_rng(seed)` on the CPU, then moved to the device; CPU and GPU results
  equal to `rtol=1e-9`.
- `LEADLAG_GPU_PAYS = False`, `JOHANSEN_GPU_PAYS = False` (benchmark queued for an idle GPU); `device=None` means
  `"auto"` when the flag is True, else `"cpu"`.
- Stored-series interfaces (services, CLI, API) offer only intercept options: `trend` in `c | ct`, `det_order` 0 or 1.
- API limits: `max_lag` 1..60, assets 2..12 (Johansen) / exactly 2 (lead-lag, hedge), `bootstrap` 0..9999,
  `k_ar_diff` 0..24, `depth` 1..`MAX_DEPTH`.
- Johansen: 2..12 series (critical-value tables).

## Review Focus

1. Series on different indexes with NaNs inside: aligned on common dates (HY: own dates), NaNs dropped, no error —
   `test_ccf_aligns_and_drops_nan` (Task 1), `test_hy_two_calendars` (Task 2).
2. Very short input for every public function: NaN result, logged — `test_short_inputs_give_nan` in Tasks 1, 3, 4,
   5, 6.
3. Exactly collinear columns in Johansen and hedge ratios (`y = 2 x`): NaN, no `LinAlgError` —
   `test_johansen_collinear_nan` (Task 5), `test_hedge_collinear_nan` (Task 4).
4. `max_lag` at or beyond half the sample: clipped to `n // 4` with a log, never an index error —
   `test_max_lag_clipped` (Task 1).
5. Appending stored data across a roll leaves hedge ratios and Johansen statistics unchanged —
   `test_levels_invariant_to_appended_data` (Task 7).

---

### Task 1: Prewhitened cross-correlation and the lead-lag matrix (`leadlag.py`)

**Files:** Create `src/commodities_quant/leadlag.py`; Test `tests/test_leadlag.py`

**Interfaces — Produces:**
- `prewhiten(x: pd.Series, max_order: int = 10) -> tuple[pd.Series, int]` (AR residuals by OLS, order by BIC in
  `0..max_order`; returns residual series and order).
- `CcfResult(lags: np.ndarray, ccf: np.ndarray, band: float, best_lag: int, best_corr: float, pvalue: float,
  llr: float, n: int)` frozen dataclass.
- `cross_correlation(x, y, max_lag=10, prewhiten=True, device=None) -> CcfResult`.
- `LeadLagMatrix(best_lag: DataFrame, best_corr: DataFrame, pvalue: DataFrame, llr: DataFrame, n: int)`.
- `lead_lag_matrix(returns: DataFrame, max_lag=10, prewhiten=True, device=None) -> LeadLagMatrix`.
- `LEADLAG_GPU_PAYS = False`; `sidak_pvalue(r: float, n: int, n_lags: int) -> float`.

- [ ] **Step 1: Tests** (seeded `np.random.default_rng`):
  - `test_planted_lag_recovered`: `x` AR(1) phi 0.3, n 600, `y[t] = 0.6 x[t-3] + e`; `best_lag == 3`,
    `pvalue < 1e-6`, `llr > 1`; swapping x and y gives `best_lag == -3`, `llr < 1`.
  - `test_null_pvalue_calibrated`: 300 pairs of independent AR(1) phi 0.5, n 250, max_lag 10; share of
    `pvalue < 0.05` in `[0.02, 0.09]`.
  - `test_prewhiten_order`: AR(2) input -> order 2; white noise -> order 0.
  - `test_sidak_pvalue`: `sidak_pvalue(0, 100, 21) == 1.0`; equals `1 - (2 Φ(z) - 1)^21` at `r = 0.25, n = 100`.
  - `test_ccf_aligns_and_drops_nan`: y on a shifted index with NaNs; `n` = count of common finite rows.
  - `test_max_lag_clipped`: n 40, max_lag 30 -> `lags` span `-10..10`, a warning in `caplog`.
  - `test_matrix_agrees_with_pairs`: 4 columns; every off-diagonal pair equals `cross_correlation` (best_lag
    exact, best_corr and pvalue `rtol=1e-12`); `best_lag` antisymmetric.
  - `test_matrix_gpu_equals_cpu`: skip unless `gpu_available()`; `rtol=1e-9`.
  - `test_short_inputs_give_nan`: 5 rows -> `best_corr` NaN, `pvalue` NaN, log.
- [ ] **Step 2:** `uv run pytest tests/test_leadlag.py -q --no-cov` -> FAIL (module missing).
- [ ] **Step 3:** Implement. Haugh: prewhiten each series separately, align residuals on common dates, standardise,
  `ccf[k] = mean(x_s[t-k] y_s[t])` over the overlap. Matrix: same per-column residuals, one `xp` matmul per lag.
  Šidák with `special.norm_cdf`.
- [ ] **Step 4:** Tests pass; `make check`-equivalent gate green.
- [ ] **Step 5:** Commit `feat(m6): prewhitened cross-correlation and lead-lag matrix`.

### Task 2: Hayashi-Yoshida lead-lag (`leadlag.py`)

**Interfaces — Produces:** `HyResult(lags: np.ndarray, corr: np.ndarray, best_lag: int, best_corr: float, n_x: int,
n_y: int)`; `hayashi_yoshida(x: pd.Series, y: pd.Series, max_lag=10, device=None) -> HyResult` (x, y are levels).

- [ ] **Step 1: Tests:**
  - `test_hy_same_calendar_matches_ccf`: same dates, no NaN: `corr` equals the unprewhitened CCF of the returns at
    every lag (`rtol=1e-10`).
  - `test_hy_two_calendars`: common latent random walk; x observed on dates A, y on dates B (different 10 % of days
    dropped from each), y lagging 2 union-calendar sessions; `best_lag == 2`; no forward-fill used (check: zero
    returns not introduced, `n_x`, `n_y` = own observation counts minus 1).
  - `test_hy_short_gives_nan`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement: union calendar positions; intervals `(s[i-1], s[i]]` per series; for
  shift θ, y intervals moved by θ; overlap index ranges by `searchsorted`; sums by cumulative sums; all θ batched on
  `xp`; correlation = covariance / sqrt(Σ r_x² Σ r_y²). **Step 4:** PASS + gate. **Step 5:** Commit
  `feat(m6): hayashi-yoshida lead-lag`.

### Task 3: Granger causality and the `arch` dependency

**Files:** Modify `leadlag.py`, `pyproject.toml` (`stats = ["statsmodels>=0.15", "arch>=9"]` via
`uv add --optional stats "arch>=9"`), `uv.lock`; Test `tests/test_leadlag.py`.

**Interfaces — Produces:** `GrangerResult(lag: int, f_xy: float, p_xy: float, f_yx: float, p_yx: float, n: int)`;
`granger(x: pd.Series, y: pd.Series, max_lag: int = 10) -> GrangerResult` (scipy imported lazily).

- [ ] **Step 1: Tests:** `test_granger_direction` (planted x -> y at lag 2: `p_xy < 1e-6`, `p_yx > 0.01`);
  `test_granger_matches_statsmodels` (same lag: F equals `grangercausalitytests` `ssr_ftest` to `rtol=1e-8`);
  `test_granger_missing_scipy` (monkeypatch import -> `DependencyError`); `test_short_inputs_give_nan`.
- [ ] **Step 2:** FAIL. **Step 3:** VAR(p) on common dates, p by BIC over `1..max_lag` on the same sample
  (first `max_lag` rows dropped for every p), restricted vs unrestricted OLS, F with scipy. **Step 4:** PASS + gate;
  `uv run --with` not needed after `uv add`. **Step 5:** Commit `feat(m6): granger causality; arch in the stats extra`.

### Task 4: Unit roots, hedge ratios, Phillips-Ouliaris, Kalman hedge

**Files:** Create `src/commodities_quant/unitroot.py`, `src/commodities_quant/cointegration.py`; Tests
`tests/test_unitroot.py`, `tests/test_cointegration.py`.

**Interfaces — Produces:**
- `unit_root(x: pd.Series, tests=("adf", "dfgls", "pp", "kpss", "za"), trend="c", method="maic", max_lags=None) ->
  pd.DataFrame` indexed by test, columns `stat, pvalue, lags, nobs, crit_1, crit_5, crit_10, null, reject_5`;
  `verdict(table: pd.DataFrame) -> str` in `stationary | unit root | inconclusive`.
- `HedgeResult(method: str, beta: pd.Series, alpha: float, se: pd.Series, spread: pd.Series, half_life: float,
  sigma_eq: float, n: int)`; `hedge_ratio(y, x, method="dols", trend="c") -> HedgeResult` (`x` Series or DataFrame;
  methods `ols | dols | fmols | ccr`; `johansen` added in Task 5).
- `CointTest(test: str, stat: float, pvalue: float, critical: dict[str, float])`;
  `phillips_ouliaris(y, x, test_type="zt", trend="c") -> CointTest`.
- `kalman_hedge(y, x, delta=1e-4, warmup=60) -> pd.DataFrame` columns `alpha, beta, spread, spread_std, zscore`.

- [ ] **Step 1: Tests:**
  - `test_unit_root_random_walk` (verdict `unit root`), `test_unit_root_stationary` (AR(1) 0.5: `stationary`),
    table columns and `null` per test (`kpss` -> `stationary`, others `unit root`), `lags` chosen by MAIC.
  - `test_hedge_methods_recover_beta`: `y = 1 + 2 x + AR(1) noise`, n 800; `|beta - 2| < 0.02` for all methods;
    `se` finite; `spread` = `y - alpha - beta x`; DOLS `se` from HAC (`cov_type="kernel"`).
  - `test_hedge_collinear_nan`: `y = 2 x` exactly -> NaN result, log; constant x -> NaN.
  - `test_phillips_ouliaris`: cointegrated pair `pvalue < 0.01`; independent random walks `pvalue > 0.05`.
  - `test_kalman_no_lookahead`: outputs for rows `< t` identical when rows after t are changed.
  - `test_kalman_shift_invariant`: x + 3, y - 5 -> identical `beta`, `spread`, `zscore` (`atol=1e-10`).
  - `test_kalman_tracks_beta_change`: beta 1 -> 2 at mid-sample; beta mean over the last 100 rows within 0.1 of 2.
  - `test_missing_arch_raises_dependency_error`; `test_short_inputs_give_nan` for each function.
- [ ] **Step 2:** FAIL. **Step 3:** Implement on `arch` (`ADF`, `DFGLS`, `PhillipsPerron`, `KPSS`, `ZivotAndrews`,
  `phillips_ouliaris`, `DynamicOLS`, `FullyModifiedOLS`, `CanonicalCointegratingReg`); half-life via
  `stats.half_life`; `sigma_eq` = spread std. Kalman per spec (demean by warm-up means; observation variance from
  warm-up OLS). **Step 4:** PASS + gate. **Step 5:** Commit `feat(m6): unit roots, hedge ratios, kalman hedge`.

### Task 5: Johansen statistic, critical values, vector (`cointegration.py`)

**Interfaces — Produces:** `JohansenResult(trace: np.ndarray, max_eig: np.ndarray, crit_trace: np.ndarray,
crit_max: np.ndarray, pvalue_trace: np.ndarray, rank: int, rank_asymptotic: int, eigenvalues: np.ndarray,
beta: pd.DataFrame, alpha: pd.DataFrame, k_ar_diff: int, det_order: int, nobs: int, bootstrap: int, seed: int)`;
`johansen(levels: pd.DataFrame, det_order=0, k_ar_diff=None, bootstrap=399, seed=0, level=0.05, device=None)`;
`hedge_ratio(..., method="johansen")`. In this task `bootstrap=0` behaviour only (p-values NaN, `rank` =
`rank_asymptotic` by the 95 % trace critical value).

- [ ] **Step 1: Tests:** `test_johansen_matches_statsmodels` (3 series, `det_order` in -1, 0, 1, `k_ar_diff` in 0..3:
  `trace`, `max_eig`, `eigenvalues`, crit arrays equal `coint_johansen` to `rtol=1e-8`; no warning raised —
  `warnings.simplefilter("error")`); `test_johansen_rank` (two cointegrated + one independent walk -> rank 1; beta
  first row 1, second ≈ −true ratio within 0.05); `test_lag_selection_bic` (VAR(3) DGP -> `k_ar_diff == 2`);
  `test_johansen_collinear_nan`; `test_johansen_bounds` (1 series or 13 series -> `ConfigError`);
  `test_short_inputs_give_nan`.
- [ ] **Step 2:** FAIL. **Step 3:** Mirror statsmodels' procedure (polynomial detrend on `linspace(-1, 1)`, lagged
  differences, residual moment matrices `S00, S0k, Skk`), then the symmetric problem: `L = chol(Skk)`,
  `eigh(L⁻¹ Sk0 S00⁻¹ S0k L⁻ᵀ)`; `beta = L⁻ᵀ v`. **Step 4:** PASS + gate. **Step 5:** Commit
  `feat(m6): johansen statistic and rank`.

### Task 6: Johansen wild bootstrap (batched on `xp`)

**Interfaces — Consumes:** Task 5. **Produces:** `pvalue_trace`, bootstrap `rank`; `JOHANSEN_GPU_PAYS = False`.

- [ ] **Step 1: Tests:** `test_bootstrap_pvalues_range` (`1/(B+1) <= p <= 1`); `test_bootstrap_rank` (DGP of Task 5:
  rank 1 with B 199, seed 0); `test_bootstrap_null_rank0` (independent walks: rank 0); `test_bootstrap_seeded`
  (same seed -> identical; another seed -> different p); `test_bootstrap_gpu_equals_cpu` (skip without GPU;
  `rtol=1e-9`); `test_bootstrap_size` (100 null DGPs, B 99, n 200: rejection share at 5 % in `[0.01, 0.12]`).
- [ ] **Step 2:** FAIL. **Step 3:** Algorithm (Cavaliere, Rahbek, Taylor), for each rank r tested sequentially:
  ```
  fit restricted VECM of rank r on the detrended levels: beta_r (first r eigenvectors), alpha_r = S0k beta_r,
      Gamma by OLS of (dx - alpha_r beta_r' x_{t-1}) on the lagged differences; residuals e_t (T x k)
  w ~ Rademacher(B, T) from default_rng(seed + r)   # CPU, then xp
  x*_0..k = detrended data's first k_ar_diff+1 rows
  for t: dx*_t = alpha_r beta_r' x*_{t-1} + sum_i Gamma_i dx*_{t-i} + e_t * w[:, t]      # (B, k) per step
  trace*_r = statistic of rank r on every replicate (batched detrend, lagmat, normal equations, cholesky, eigh)
  p_r = (1 + #{trace*_r >= trace_r}) / (B + 1); stop at the first r with p_r > level -> rank
  ```
  **Step 4:** PASS + gate. **Step 5:** Commit `feat(m6): johansen wild bootstrap on the gpu`.

### Task 7: Services

**Files:** Modify `src/commodities_quant/services.py`; Test `tests/test_services.py`.

**Interfaces — Produces:**
- `relationship_series(settings, assets: list[str], kind: str = "levels", depth: int = 1) -> tuple[pd.DataFrame,
  dict[str, str]]` (columns = asset names, rows = dates, NaN kept; skipped assets with reasons).
- `LeadLagRun(ccf: CcfResult, hy: HyResult, granger: GrangerResult | None, assets: list[str], n: int)`;
  `leadlag_run(settings, x: str, y: str, max_lag=10, depth=1) -> LeadLagRun` (`granger` None without the extra).
- `CointRun(johansen: JohansenResult, hedge: HedgeResult, eg: CointResult | None, po: CointTest | None,
  assets: list[str], n: int)`; `coint_run(settings, assets, det_order=0, k_ar_diff=None, bootstrap=399, seed=0,
  hedge="dols", depth=1, device=None) -> CointRun` (EG and PO only for two assets).
- `UnitRootRun(table: pd.DataFrame, verdict: str, asset: str, on: str, n: int)`;
  `unitroot_run(settings, asset, on="levels", trend="c", depth=1) -> UnitRootRun`.
- Validation -> `ConfigError`: `det_order` not in 0, 1; `trend` not in c, ct; asset count; `max_lag` range.

- [ ] **Step 1: Tests** (the `seeded` fixture): `test_relationship_series_kinds` (roots logged, spreads not; returns
  `log1p(ret)`/`pnl`); `test_levels_invariant_to_appended_data` (write ZS/ZM histories, run `coint_run` with
  bootstrap 0; append rows crossing a roll; DOLS `beta` and Johansen `trace` unchanged `rtol=1e-8` on the original
  date range — compare by passing the original date range); `test_runs_on_seed_data` (each run returns without error;
  NaN allowed); `test_unknown_or_missing_assets` (ContractError, DataNotFoundError); `test_stored_options_limited`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement over `asset_frames`. **Step 4:** PASS + gate. **Step 5:** Commit
  `feat(m6): relationship services`.

### Task 8: CLI commands

**Files:** Modify `src/commodities_quant/cli.py`; Test `tests/test_cli.py`.

**Interfaces — Consumes:** Task 7. **Produces:** commands `leadlag X Y [--max-lag 10] [--depth 1] [--config]`,
`coint ASSET... [--det-order 0] [--lags N] [--bootstrap 399] [--seed 0] [--hedge dols] [--depth 1] [--device]
[--config]`, `unitroot ASSET [--on levels|returns] [--trend c|ct] [--depth 1] [--config]`, help panel `Statistics`.

- [ ] **Step 1: Tests:** each command on the `seeded` data exits 0 and prints its table (`best lag`, `trace`, `verdict`
  words); bad option values exit 2; unknown asset exits 2; missing data exits 1; `test_help_panels` lists
  `Statistics`; piped output has no escape codes.
- [ ] **Step 2:** FAIL. **Step 3:** Thin shells through `_ui` (tables, warnings for NaN results, spinner on `coint`).
  **Step 4:** PASS + gate. **Step 5:** Commit `feat(m6): cli leadlag, coint, unitroot`.

### Task 9: API routes

**Files:** Modify `src/commodities_quant/api.py`; Test `tests/test_api.py`.

**Interfaces — Produces:** `POST /v1/leadlag` (`{x, y, max_lag, depth}`), `/v1/cointegration`
(`{assets, det_order, k_ar_diff, bootstrap, seed, hedge, depth}`), `/v1/unitroot` (`{asset, on, trend, depth}`),
bounded per Global Constraints; JSON via `jsonable`.

- [ ] **Step 1: Tests:** 200 with expected keys on the seeded data; 422 for each bound (`max_lag` 61, 13 assets,
  `bootstrap` 10000, `det_order` -1, `trend` "n"); 404 missing data; 4xx unknown asset; 501 when `arch` is missing
  (monkeypatched `DependencyError`).
- [ ] **Step 2:** FAIL. **Step 3:** Pydantic bodies with `Field` bounds; call the services. **Step 4:** PASS + gate.
  **Step 5:** Commit `feat(m6): api routes for relationships`.

### Task 10: Notebook 07 and docs

**Files:** Create `notebooks/_build/07_relationships.py`, `notebooks/07_relationships.ipynb`; Modify `Makefile`
(`nb-07`, `.PHONY`, `notebooks`), `README.md`, `llms.txt`, `llms-full.txt`, `docs/architecture.md`,
`docs/roadmap.md` (M6 `[x]` with spec/plan links, M7 `[ ]` deseasonalization with the research note),
`docs/development.md`, `CHANGELOG.md`.

- [ ] **Step 1:** Write the builder (synthetic sections per spec; seed-data cells illustrative; CLI cells via
  subprocess with `NO_COLOR=1`; GPU cells only when `gpu_available()` and `COMMODITIES_QUANT_DEVICE != "cpu"`).
- [ ] **Step 2:** `COMMODITIES_QUANT_DEVICE=cpu make nb-07`: 0 error outputs, no machine paths; read every output and
  check the takeaways (planted lag 3 found; rank 1; verdicts).
- [ ] **Step 3:** Docs; `uv run pytest tests/test_docs.py tests/test_notebooks.py -q` PASS; full gate.
- [ ] **Step 4:** Commit `docs(m6): notebook 07 and docs`; push; open the PR to main.

# Deseasonalization (M7) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deseasonalize series (harmonic in calendar time, expanding, MSTL, unobserved components, tests) and futures
curves (seasonal premium by delivery month, expanding premium, Sørensen model, constant-maturity seasonal PCA), as
library functions, services, CLI commands, API routes and notebook 08.

**Architecture:** `deseasonalize.py` (harmonic core on NumPy/CuPy; MSTL, UC and the tests need the `stats` extra) and
`curve_seasonality.py` (premium and PCA on NumPy/CuPy; Sørensen on statsmodels `MLEModel`), thin services over
`relationship_series` and `stored_history`, CLI and API shells as in M6.

**Tech Stack:** NumPy / CuPy (`array_module`), pandas 3, statsmodels 0.15 (MSTL, UnobservedComponents, MLEModel),
scipy (via statsmodels), Typer + Rich (`_ui`), FastAPI.

**Spec:** `docs/superpowers/specs/2026-12-20-deseasonalization-design.md`

## Global Constraints

- Calendar time `u = (date - 2000-01-01).days / 365.25`; harmonic k = `cos(2πku)`, `sin(2πku)`; the seasonal has
  zero mean over a year. Never the row index (except MSTL / UC, documented as session-based: periods 5 and 252).
- Series default `on="differences"`; minimum calendar span `min_years = 2.0` (expanding: 3.0); shorter → NaN + one
  warning log, never an exception.
- Curves: delivery month from `parse_code(contract).month`; τ = (maturity − base_date).days / 365.25, maturity from
  the spec's expiry rule (`expiry_date`) when the stored one is missing; prices ≤ 0 dropped (logged); contracts with
  `0 < τ ≤ max_tau` (default 2.0); dates with fewer than `min_contracts = 3` skipped and counted.
- Core import never needs the `stats` extra: statsmodels and scipy imported lazily; missing →
  `DependencyError("... pip install 'commodities-quant[stats]'")`.
- `DESEASON_GPU_PAYS = False`, `CURVE_SEASON_GPU_PAYS = False`; `device=None` → `"auto"` if the flag else `"cpu"`;
  CPU and GPU equal to `rtol=1e-9`; memory budgets `DESEASON_MAX_BYTES = CURVE_SEASON_MAX_BYTES = 2**28`, results
  independent of the chunk size.
- Stored-series interfaces: `MAX_HARMONICS = 12` (series), curve `harmonics` 1..6, Sørensen ≤ 8 contracts and ≤ 2
  harmonics on the API; `max_tau` 0.25..5. API returns factors, coefficients and statistics, never adjusted series
  or prices.
- Exit codes as M6: bad option 2, missing extra 2 (with the install hint), missing data 1, all-NaN result 1 after the
  table.

## Review Focus

1. Gaps and holidays in a series: the seasonal is a function of the date — `test_gaps_do_not_move_seasonal` (Task 1).
2. Data appended after the sample, or a constant added to the levels / to a date's log prices: earlier results
   unchanged — `test_constant_shift_invariant` (Task 1), `test_expanding_no_lookahead` (Task 2),
   `test_premium_invariant_to_date_scaling` and `test_expanding_premium_no_lookahead` (Tasks 4, 5).
3. Thin curve dates (one or two contracts, non-positive prices, every contract on one delivery month): skipped,
   counted, logged; NaN premium when nothing is left — `test_premium_skips_thin_dates` (Task 4).
4. A contract whose stored maturity falls in another month than its delivery (CLF27 matures in December):
   `test_delivery_month_from_code` (Task 4).
5. Sørensen on a short or flat history (optimizer fails): NaN parameters and a log line, no exception —
   `test_sorensen_short_history_nan` (Task 6).

---

### Task 1: Harmonic seasonal of series (`deseasonalize.py`)

**Files:** Create `src/commodities_quant/deseasonalize.py`; Test `tests/test_deseasonalize.py`

**Interfaces — Produces:**
- `calendar_years(index: pd.DatetimeIndex) -> np.ndarray` (u above).
- `HarmonicFit(coef: DataFrame (rows a1, b1, ..., a{K_max}, b{K_max}; zeros beyond a column's K), harmonics: Series[int],
  seasonal: DataFrame, adjusted: DataFrame, amplitude: Series, r2: Series, nobs: Series)` frozen dataclass.
- `harmonic_seasonal(frame: DataFrame | Series, harmonics: int | None = None, max_harmonics: int = 6,
  on: str = "differences", min_years: float = 2.0, device: str | None = None) -> HarmonicFit`.
- `seasonal_at(fit: HarmonicFit, dates: pd.DatetimeIndex) -> DataFrame`.
- `by_month(seasonal: DataFrame) -> DataFrame` (mean of the seasonal over each calendar month, rows 1..12, evaluated
  on a daily grid of one year so it does not depend on the sample's dates).

**Algorithm (pinned):**
- Differences: for column j, its observed rows i (dates d_i): `Δy_i = y_i − y_{i−1}`, regressors
  `[(d_i − d_{i−1}).days / 365.25, H(d_i) − H(d_{i−1})]` with `H = [cos 2πku, sin 2πku]_{k≤K}`. Built on the shared
  date grid by gathering `H` at each column's previous observed row; columns batched in chunks under
  `DESEASON_MAX_BYTES`; per-column `X'X`, `X'y` solved in one batched `xp.linalg.solve`.
- Levels: regressors `[1, H(d_i)]`.
- K by BIC `n ln(RSS/n) + p ln n`, p = number of regressors, over `1..max_harmonics` (nested), per column;
  `r2 = 1 − RSS_K / RSS_0` (RSS_0: drift or constant only).
- `amplitude` = max − min of the seasonal on a daily grid of one year.
- NaN column (logged once, naming the columns): span < `min_years`, constant, or n ≤ 2 × (2K_max + 1).
- `ConfigError`: `on` not in `("differences", "levels")`, `harmonics` / `max_harmonics` outside 1..12, a non-datetime
  index.

- [ ] **Step 1: Write the failing tests** — `test_planted_seasonal_recovered` (random walk + `0.05 cos(2πu) +
  0.03 sin(4πu)`, 6 years of weekdays: `coef` within 0.01, `harmonics == 2`, `amplitude` within 10 %);
  `test_levels_on_random_walk_is_spurious_differences_is_not` (no seasonal planted; differences: `r2 < 0.01` and K = 1
  coefficients below 0.02 in absolute value; levels fit gives a larger amplitude);
  `test_gaps_do_not_move_seasonal` (drop 20 % of rows at random: coefficients within 0.01 of the full fit);
  `test_constant_shift_invariant` (`frame + 7.0` gives identical coef, seasonal, `adjusted − 7.0`);
  `test_batched_equals_loop` (3 columns with different NaN patterns: equal to fitting each column alone, rtol 1e-10);
  `test_short_or_constant_column_nan` (1.5 years; a constant column: NaN, warning naming it, other columns fitted);
  `test_bad_options_config_error`; `test_by_month_shape` (12 rows, mean over the year ≈ 0);
  `test_gpu_equals_cpu` (skip without a GPU).
- [ ] **Step 2: Run** `uv run pytest tests/test_deseasonalize.py -q` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run** the same — Expected: PASS.
- [ ] **Step 5: Commit** `feat(m7): harmonic seasonal in calendar time`.

### Task 2: Expanding harmonic seasonal (no look-ahead)

**Files:** Modify `src/commodities_quant/deseasonalize.py`; Test `tests/test_deseasonalize.py`

**Interfaces — Produces:** `expanding_harmonic(frame, harmonics: int = 2, min_years: float = 3.0,
on: str = "differences", device: str | None = None) -> DataFrame` (the seasonal on each date from coefficients fitted
on rows whose dates are strictly before it: cumulative sums of per-row `x x'` and `x y` shifted by one row, solved per
date in a batch; NaN while the used rows span less than `min_years`).

- [ ] **Step 1: Write the failing tests** — `test_expanding_no_lookahead` (values up to date t identical when every
  row after t is replaced by noise or dropped); `test_expanding_converges_to_full` (last value within 1e-8 of the
  full-sample seasonal fitted on all rows but the last, fixed K = 2); `test_expanding_chunk_invariant`
  (`DESEASON_MAX_BYTES = 2**16` gives identical output); `test_expanding_nan_before_min_years`.
- [ ] **Step 2: Run** — Expected: FAIL (`expanding_harmonic` missing).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(m7): expanding harmonic seasonal`.

### Task 3: MSTL, unobserved components, seasonality tests (`stats` extra)

**Files:** Modify `src/commodities_quant/deseasonalize.py`; Test `tests/test_deseasonalize.py`

**Interfaces — Produces:**
- `mstl(series: Series, periods: tuple[int, ...] = (5, 252), robust: bool = True) -> DataFrame` (columns `trend`,
  `seasonal_5`, `seasonal_252`, `resid`; observed rows only; NaN frame + log when fewer than 2 × max(periods) rows).
- `unobserved_seasonal(series: Series, harmonics: int = 2, period: int = 252) -> DataFrame` (columns `filtered`,
  `smoothed`: the seasonal; local linear trend + `freq_seasonal=[{"period": period, "harmonics": harmonics}]`;
  non-convergence → NaN + log).
- `seasonality_tests(series: Series, harmonics: int = 2) -> DataFrame` on the differences (rows `kruskal_month`,
  `harmonic_wald` (HAC, maxlags `int(4 (n/100)^(2/9))`), `month_f`; columns `stat, pvalue, df, reject_5`) and
  `season_verdict(table) -> str` ("seasonal": `harmonic_wald` and one other reject at 5 %; "not seasonal": none
  rejects; else "inconclusive").

- [ ] **Step 1: Write the failing tests** — `test_mstl_columns_and_reconstruction` (components sum to the input
  within 1e-8); `test_uc_filtered_has_no_lookahead` (filtered seasonal up to t unchanged when later rows change);
  `test_tests_size_and_power` (100 random walks without seasonal: `harmonic_wald` rejects ≤ 10 %; with a 0.05
  annual seasonal on 6 years, verdict "seasonal" in ≥ 90 %); `test_missing_stats_extra` (monkeypatched import →
  `DependencyError` naming the extra); `test_short_series_nan_frames`.
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement** (lazy imports through the existing `_module` helper pattern of `cointegration.py`).
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(m7): mstl, unobserved components, seasonality tests`.

### Task 4: Curve seasonal premium (`curve_seasonality.py`)

**Files:** Create `src/commodities_quant/curve_seasonality.py`; Test `tests/test_curve_seasonality.py`; Modify
`tests/conftest.py` (helper `seasonal_history`)

**Interfaces — Produces:**
- `tests.conftest.seasonal_history(spec: ContractSpec, years: int = 4, premium: dict[int, float] | None = None,
  seed: int = 0) -> DataFrame` (stored long format; weekdays; every listed contract with τ ≤ 2; log price =
  level random walk + slope·τ (slope a random walk too) + premium[delivery month] + N(0, 0.002) noise per contract).
- `curve_points(history: DataFrame, spec: ContractSpec, max_tau: float = 2.0) -> DataFrame` (columns `base_date,
  contract, month, tau, log_price`; filters above, logged).
- `PremiumFit(premium: Series (index 1..12, NaN for unlisted months), se: Series, basis: str, dates_used: int,
  dates_skipped: int, r2: float, nobs: int)`.
- `seasonal_premium(history, spec, basis: str = "months", harmonics: int = 2, min_contracts: int = 3,
  max_tau: float = 2.0, se_lags: int | None = None, device: str | None = None) -> PremiumFit`.
- `deseasonalize_curve(history, spec, premium: Series | DataFrame) -> DataFrame` (adds `seasonal`,
  `deseasonalized_price = last_price · exp(−seasonal)`; a DataFrame premium is indexed by date, columns 1..12).

**Algorithm (pinned):** per date, project `[1, τ]` out of `log_price` and of the basis (month dummies of the listed
months, or `cos(2πkm/12)`, `sin(2πkm/12)` for k ≤ harmonics, the sine dropped at k = 6); pooled least squares on the
projected data by `pinv` (minimum norm: with dummies the null direction is the ones vector, so the premium sums to
zero over the listed months; Fourier is mean-zero by construction). Driscoll-Kraay: scores `z_i e_i` summed per date,
Newey-West (Bartlett) across dates with `se_lags` (None → `floor(4 (D/100)^(2/9))`), bread `pinv(Z'Z)`. Per-date
projections batched on `xp` (dates × contracts, padded with masks).

- [ ] **Step 1: Write the failing tests** — `test_premium_recovers_planted` (ZC spec, 4 years, premium
  {3: 0.02, 5: 0.03, 7: 0.01, 9: −0.04, 12: −0.02}: within 0.005, sums to 0); `test_fourier_basis_smooth`
  (12-month CL-like spec, premium `0.03 cos(2πm/12)`: Fourier K = 1 within 0.005);
  `test_premium_invariant_to_date_scaling` (one date's prices × 1.3 and rows shuffled: identical premium);
  `test_premium_skips_thin_dates` (dates with 2 contracts, a zero price, a date whose contracts share one month:
  counted in `dates_skipped`, logged; all thin → NaN premium); `test_delivery_month_from_code` (a contract whose
  maturity is in the previous month keeps its code's month); `test_driscoll_kraay_lag0_is_date_cluster`
  (`se_lags=0` equals the date-clustered sandwich computed directly); `test_dk_se_covers` (200 replications with
  AR(0.95) contract errors: the 95 % interval covers the truth in ≥ 85 %); `test_deseasonalize_curve_columns`;
  `test_gpu_equals_cpu` (skip without a GPU).
- [ ] **Step 2: Run** `uv run pytest tests/test_curve_seasonality.py -q` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(m7): curve seasonal premium by delivery month`.

### Task 5: Expanding curve premium

**Files:** Modify `src/commodities_quant/curve_seasonality.py`; Test `tests/test_curve_seasonality.py`

**Interfaces — Produces:** `expanding_premium(history, spec, basis="months", harmonics=2, min_contracts=3,
max_tau=2.0, min_dates=250, device=None) -> DataFrame` (index: dates; columns 1..12; the premium from dates strictly
before each date: cumulative per-date `Z'Z`, `Z'y` shifted by one date, `pinv` per date batched on `xp` in chunks
under `CURVE_SEASON_MAX_BYTES`; NaN before `min_dates` usable dates).

- [ ] **Step 1: Write the failing tests** — `test_expanding_premium_no_lookahead`; `test_expanding_premium_last_equals_full`
  (the last row equals `seasonal_premium` on all dates but the last, 1e-10); `test_expanding_premium_chunk_invariant`;
  `test_deseasonalize_curve_with_expanding`.
- [ ] **Step 2–4:** run (FAIL) → implement → run (PASS).
- [ ] **Step 5: Commit** `feat(m7): expanding curve premium`.

### Task 6: Sørensen two-factor seasonal model

**Files:** Modify `src/commodities_quant/curve_seasonality.py`; Test `tests/test_curve_seasonality.py`

**Interfaces — Produces:** `SorensenFit(params: Series, se: Series, premium: Series (1..12), factors: DataFrame
(chi, xi filtered), loglike: float, converged: bool, nobs: int)`; `sorensen(history, spec, harmonics: int = 2,
max_contracts: int = 8, max_tau: float = 2.0, maxiter: int = 500) -> SorensenFit`.

**Model (pinned):** positions j = 1..max_contracts are `listed_contracts(base_date, max_contracts, spec)` per date,
NaN when not priced or τ > max_tau. State `[χ, ξ]`; transition with Δt = calendar gap / 365.25 (time-varying):
`χ' = e^{−κΔt} χ + η1`, `ξ' = ξ + μ Δt + η2`, `Var η1 = σχ²(1 − e^{−2κΔt})/(2κ)`, `Var η2 = σξ² Δt`,
`Cov = ρσχσξ(1 − e^{−κΔt})/κ`. Observation `ln F = e^{−κτ} χ + ξ + A(τ) + s(m) + ε_j`, with
`A(τ) = μ* τ − (1 − e^{−κτ}) λ/κ + ½[(1 − e^{−2κτ}) σχ²/(2κ) + σξ² τ + 2(1 − e^{−κτ}) ρσχσξ/κ]`,
`s(m) = Σ_k a_k cos(2πkm/12) + b_k sin(2πkm/12)`, `Var ε_j = σ_j²` (one per position). Parameters `kappa, sigma_chi,
sigma_xi, rho, mu, lam, mu_star, a1, b1, ..., s1..s{max_contracts}`; transforms keep κ, σ > 0 and |ρ| < 1.
statsmodels `MLEModel` subclass with time-varying `design`, `obs_intercept`, `transition`, `state_intercept`,
`state_cov`; diffuse initialisation.

- [ ] **Step 1: Write the failing tests** — `test_sorensen_recovers_parameters` (simulate 3 years from the model with
  κ = 1.5, σχ = 0.3, σξ = 0.15, ρ = 0.3, seasonal a1 = 0.03, 6 positions: κ within 35 %, premium within 0.01,
  `converged`); `test_sorensen_premium_matches_seasonal_premium` (same data: Fourier `seasonal_premium` and Sørensen
  premium within 0.01); `test_sorensen_short_history_nan` (40 dates or a flat curve: NaN params, `converged` False,
  log); `test_sorensen_missing_extra`.
- [ ] **Step 2–4:** run (FAIL) → implement → run (PASS).
- [ ] **Step 5: Commit** `feat(m7): sorensen two-factor seasonal model`.

### Task 7: Constant-maturity seasonal PCA

**Files:** Modify `src/commodities_quant/curve_seasonality.py`; Test `tests/test_curve_seasonality.py`

**Interfaces — Produces:** `PcaResult(tenors: np.ndarray, loadings_raw: DataFrame, explained_raw: Series,
loadings_adjusted: DataFrame, explained_adjusted: Series, n: int)`; `seasonal_pca(history, spec, premium: Series,
tenors: int = 6, max_tau: float = 2.0, n_components: int = 3) -> PcaResult` (grid `max_tau · g / tenors`,
g = 1..tenors; per date `np.interp` in τ over the date's sorted contracts, NaN outside its τ range; daily changes per
grid point; complete rows; eigen-decomposition of the correlation matrix, loadings signed so the largest absolute
entry of each component is positive).

- [ ] **Step 1: Write the failing tests** — `test_pca_adjusted_removes_seasonal_component` (planted premium 0.05
  amplitude, 4 years: the raw first-three explained share is lower than the adjusted one, and the adjusted first
  loading has all signs equal (level)); `test_pca_no_cross_date_interpolation` (a date with one contract gives NaN
  grid points, no values borrowed from other dates); `test_pca_too_few_rows_nan`.
- [ ] **Step 2–4:** run (FAIL) → implement → run (PASS).
- [ ] **Step 5: Commit** `feat(m7): constant-maturity seasonal pca`.

### Task 8: Services and CLI commands

**Files:** Modify `src/commodities_quant/services.py`, `src/commodities_quant/cli.py`; Test `tests/test_services.py`,
`tests/test_cli.py`

**Interfaces — Produces:**
- `DeseasonRun(asset: str, method: str, n: int, by_month: DataFrame (month, seasonal), amplitude: float,
  harmonics: int | None, r2: float, tests: DataFrame, verdict: str)`; `deseason_run(settings, asset,
  method: str = "harmonic" | "mstl" | "uc", harmonics: int | None = None, depth: int = 1) -> DeseasonRun` (levels
  from `relationship_series(settings, [asset], "levels", depth)`; for mstl / uc, `by_month` = mean of the annual
  component per calendar month of the observed rows; `DataNotFoundError` when nothing is stored).
- `CurveSeasonRun(root: str, model: str, basis: str, premium: DataFrame (month, premium, se), dates_used: int,
  dates_skipped: int, params: dict[str, float] | None, loglike: float | None)`; `curve_season_run(settings, root,
  basis: str = "months", harmonics: int = 2, model: str = "premium" | "sorensen", max_tau: float = 2.0)
  -> CurveSeasonRun`.
- CLI (panel `Statistics`): `deseason ASSET [--method] [--harmonics] [--depth] [--config]`;
  `curve-season ROOT [--basis] [--harmonics] [--model] [--max-tau] [--config]`, through `_relationship`.

- [ ] **Step 1: Write the failing tests** — services: `test_deseason_run_seeded_short_is_nan` (seed series < 2
  years: NaN amplitude, verdict "inconclusive" or NaN rows, no exception); `test_curve_season_run_planted`
  (`seasonal_history` written under the tmp data dir for ZC: premium recovered); `test_runs_bad_options`
  (`ConfigError`); `test_premium_unchanged_by_appended_dates` (history truncated vs full: premium on the truncated
  run equals `seasonal_premium` on the same dates). CLI: `test_deseason_command`, `test_curve_season_command`
  (tables printed; words "premium", "delivery month"), bad options exit 2 (no "No such command"), missing data
  exit 1, missing extra exit 2, all-NaN exit 1 after the table, piped output plain.
- [ ] **Step 2–4:** run (FAIL) → implement → run (PASS).
- [ ] **Step 5: Commit** `feat(m7): deseason and curve-season services and commands`.

### Task 9: API routes

**Files:** Modify `src/commodities_quant/api.py`; Test `tests/test_api.py`

**Interfaces — Produces:** `DeseasonBody(asset, method: Literal["harmonic","mstl","uc"] = "harmonic",
harmonics: int | None (1..12), depth)`; `CurveSeasonBody(root, basis: Literal["months","fourier"] = "months",
harmonics: int (1..6) = 2, model: Literal["premium","sorensen"] = "premium", max_tau: float (0.25..5) = 2.0)`;
`POST /v1/deseasonalize` → `{asset, method, n, by_month: records, amplitude, harmonics, r2, tests: records,
verdict}`; `POST /v1/curve-seasonality` → `{root, model, basis, premium: records, dates_used, dates_skipped, params,
loglike}`; model `sorensen` with harmonics > 2 → 422.

- [ ] **Step 1: Write the failing tests** — routes return the keys above and no price or adjusted-series field;
  422 on out-of-range fields; 404 on missing data; 501 without the `stats` extra; NaN → null.
- [ ] **Step 2–4:** run (FAIL) → implement → run (PASS).
- [ ] **Step 5: Commit** `feat(m7): api routes for deseasonalization`.

### Task 10: Notebook 08 and docs

**Files:** Create `notebooks/_build/08_deseasonalization.py`, `notebooks/08_deseasonalization.ipynb`; Modify
`Makefile` (`nb-08`), `README.md`, `llms.txt`, `llms-full.txt`, `docs/architecture.md`, `docs/roadmap.md` (M7 [x]),
`docs/development.md` (section "Deseasonalization"), `CHANGELOG.md`.

Sections (synthetic first, then seed): planted seasonal with gaps; levels-on-random-walk vs differences; expanding
without look-ahead; MSTL and UC compared; tests' size and power; curve premium vs per-contract factors (inconsistent
across maturities); Fourier basis on a 12-month curve; Sørensen recovery; raw vs deseasonalized constant-maturity PCA;
seed data (ZS curve premium on its ~500 dates; series too short → NaN path); CLI and API calls; degenerate inputs;
summary. Takeaways quote the seeded outputs; timings qualitative.

- [ ] **Step 1:** build with `COMMODITIES_QUANT_DEVICE=cpu uv run python notebooks/_build/08_deseasonalization.py` —
  Expected: "0 error outputs".
- [ ] **Step 2:** docs and notebook tests (`uv run pytest tests/test_docs.py tests/test_notebooks.py -q`) — PASS.
- [ ] **Step 3:** full gate (`make check`) — GATE-OK.
- [ ] **Step 4: Commit** `docs(m7): notebook 08 and docs`.

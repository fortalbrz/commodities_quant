# M6 — Relationships between series: lead-lag, cointegration, Johansen and unit-root tests

**Request (author, 2026-12-20):** "Add SOTA methods to: 1) estimate the lag between 2 times series; 2) estimate
cointegration; 3) johansen and ADF tests". Autonomous period: every open choice below is the recommended option,
recorded in the decision table; questions only the author can answer are queued in the report.

## Intent

A researcher holding a set of commodity series (roots, spreads, or their own data) wants to know, with methods that
hold up to current practice:

1. **who leads whom, and by how much** (CBOT soybeans vs B3 soybeans, crude vs products, the crush legs);
2. **whether a set of series is cointegrated**, with an efficient hedge ratio, the spread it implies and how fast that
   spread reverts — the inputs of a spread trade;
3. **the tests behind those statements** (Johansen for the rank, ADF and its stronger relatives for unit roots), with
   p-values that are honest in samples of a few hundred daily rows and under the volatility clustering of commodity
   returns.

`stats.py` already has `half_life` (GPU), `adf` and `engle_granger` (statsmodels). M6 extends it; nothing there changes.

## Goals

- Lead-lag: prewhitened cross-correlation with a p-value corrected for picking the best of many lags; the
  Hayashi-Yoshida lead-lag estimator for series on different calendars; the lead-lag ratio; Granger causality both
  ways; a lead-lag matrix of a whole universe batched on the GPU.
- Cointegration: efficient hedge ratios (DOLS, FM-OLS, CCR, with HAC standard errors; OLS and the Johansen vector for
  comparison); the Phillips-Ouliaris test; a Kalman-filter time-varying hedge ratio without look-ahead; the spread,
  its half-life and equilibrium standard deviation.
- Johansen: trace and maximum-eigenvalue statistics, asymptotic critical values, and wild-bootstrap p-values and rank
  (Cavaliere, Rahbek and Taylor), the bootstrap batched on the GPU.
- Unit roots: ADF and DF-GLS with MAIC lag selection (Ng-Perron), Phillips-Perron, KPSS (stationarity null, as a
  confirmation) and Zivot-Andrews (one structural break), plus a combined verdict.
- Every function works on plain pandas data; services, CLI commands, bounded API routes and notebook 07 over the
  stored roots and spreads.

## Non-goals

- Transfer entropy, DTW, wavelet coherence, intraday (tick) lead-lag: daily settlements only.
- Gregory-Hansen and other break-robust cointegration tests; panel cointegration; VECM forecasting.
- MacKinnon-Haug-Michelis response-surface p-values for Johansen (the tables are not reproducible here; the bootstrap
  gives the p-values).
- Raw user series in the API (assets only, like the backtest route); the library takes any series.

## Anti-goals (a failure even if it runs)

- Spurious lead-lag from levels (I(1) levels correlate at every lag): lead-lag only ever runs on returns.
- A "best lag" reported as significant only because it is the best of 2L+1 lags.
- Look-ahead: a Kalman hedge whose noise variance is fitted on the whole sample, a level construction that changes
  past values when data is appended in a way that changes the hedge ratio.
- A test that throws on short, constant or collinear input instead of returning a logged NaN result.
- Results that differ between CPU and GPU beyond floating-point tolerance, or between runs with the same seed.

## Constraints

- Core functions that need only NumPy/CuPy stay in the core install (`leadlag.py`: CCF, Hayashi-Yoshida, matrix).
  Anything needing p-value tables or `arch` sits behind the `stats` extra, imported lazily, `DependencyError`
  otherwise (house pattern of `stats.py`).
- `arch>=9` joins the `stats` extra (it needs only numpy, pandas, scipy and statsmodels, already there). Verified:
  arch 9.0.0 with pandas 3.1 / numpy 2.5 runs ADF, DF-GLS, PP, KPSS, ZA, Phillips-Ouliaris, DOLS, FM-OLS, CCR.
- GPU paths are chosen by `array_module(device)`; random draws are made on the CPU with
  `numpy.random.default_rng(seed)` and moved to the device, so results are identical on every device up to float
  tolerance. A `*_GPU_PAYS` constant per GPU path, `False` until benchmarked on an idle GPU (the GPU is busy with
  another job now; the benchmark is queued, as M4 Task 8).
- Degenerate inputs (fewer than `MIN_PAIRS` usable rows, constant or collinear series) give NaN results with a
  warning log, never an exception.
- API: 127.0.0.1 only, every input bounded, only roots in `settings.instruments` and spreads in `settings.spreads`.

## Which series go in (decided)

From `services.asset_frames` (roots: front continuous series; spreads: spread series), at a roll-cycle depth:

| Use | Root | Spread |
|---|---|---|
| Lead-lag (returns) | `log1p(ret)` | `pnl` (price units; correlation is scale-free) |
| Cointegration, unit roots (levels) | `log(ratio_adjusted)` | `difference_adjusted` |

`ratio_adjusted` is anchored at the last row, so appending data shifts every earlier log level by one constant; the
intercept absorbs it and the hedge ratio does not move (pinned by a test). A NaN return breaks the chain: earlier
levels are NaN and are dropped (logged), never filled. Spreads can be negative, so they are never logged. Series are
aligned on their common dates for CCF, Granger, cointegration and unit roots; Hayashi-Yoshida keeps each series' own
dates.

## Approaches

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | statsmodels + `arch` for tests whose p-values need response surfaces (ADF/DF-GLS/PP/KPSS/ZA, Phillips-Ouliaris, DOLS/FM-OLS/CCR); in-house NumPy/CuPy for what neither offers or does well (Hayashi-Yoshida, Šidák-corrected CCF, lead-lag matrix, Johansen statistic and its wild bootstrap, Kalman hedge) | One small extra dependency; p-values come from maintained, published response surfaces; the GPU is used where the work is batched |
| B | Everything in-house | No new dependency, but response-surface tables re-typed from papers: high risk of silent numerical errors |
| C | statsmodels only | No DF-GLS, PP, KPSS with MAIC, no DOLS/FM-OLS/CCR, no Phillips-Ouliaris; Johansen without p-values and with a `ComplexWarning` on ordinary data |

## Design

### `leadlag.py` (core)

Sign convention everywhere: **a positive lag k means x leads y by k rows** (`corr(x[t-k], y[t])`).

- `cross_correlation(x, y, max_lag=10, prewhiten=True, device=None) -> CcfResult`: common dates, returns as given.
  Prewhitening (Haugh 1976): each series gets its own AR(p) filter by OLS, p by BIC in `0..10`; under the null of
  independent series the cross-correlations of the two residual series are independent N(0, 1/n). The same per-series
  filters are used by `lead_lag_matrix`, so a pair and the matrix agree exactly.
  `CcfResult(lags, ccf, band, best_lag, best_corr, pvalue, llr, n)`: `band = 1.96/sqrt(n)`; `best_lag = argmax |ccf|`;
  `pvalue` is the Šidák p-value of the maximum: `1 - (2 Φ(|r| sqrt(n)) - 1)^(2L+1)` (independent N(0, 1/n) lags under
  the null after prewhitening); `llr` the Huth-Abergel lead-lag ratio `Σ_{k>0} ccf² / Σ_{k<0} ccf²` (> 1: x leads).
- `hayashi_yoshida(x, y, max_lag=10, device=None) -> HyResult`: x and y are **levels** with their own dates (NaNs
  dropped per series); returns on each series' own observation intervals; time is the position on the union of both
  calendars. For each shift θ in `-L..L` the Hayashi-Yoshida covariance sums `r_x(I) r_y(J)` over overlapping
  intervals `I` and `J - θ` (Hoffmann, Rosenbaum and Yoshida 2013), normalised to a correlation by the realised
  volatilities. Vectorised: `searchsorted` + cumulative sums per θ, all θ at once on `xp`. `HyResult(lags, corr,
  best_lag, best_corr, n_x, n_y)`. Note in the docs: daily settles at different clock times (CBOT vs B3) can show as
  a one-day lead that is only the closing time.
- `lead_lag_matrix(returns: DataFrame, max_lag=10, prewhiten=True, device=None) -> LeadLagMatrix`: each column
  prewhitened by its own AR filter (as above), then standardised on the common dates; one matrix product per lag gives a `(2L+1, N, N)` tensor; per pair the best lag, its correlation, the
  Šidák p-value and the lead-lag ratio, as N×N DataFrames. GPU when it pays (`LEADLAG_GPU_PAYS`).
- `granger(x, y, max_lag=10) -> GrangerResult` (`stats` extra: scipy F distribution): bivariate VAR on the common
  dates, lag order by BIC in `1..max_lag`; F-tests x→y and y→x: `GrangerResult(lag, f_xy, p_xy, f_yx, p_yx, n)`.

### `cointegration.py` (`stats` extra)

- `johansen(levels: DataFrame, det_order=0, k_ar_diff=None, bootstrap=399, seed=0, level=0.05, device=None) ->
  JohansenResult`: `det_order` and the statistic as statsmodels' `coint_johansen` defines them (−1 none, 0 constant,
  1 trend; computed in-house as the symmetric generalised eigenproblem, equal to statsmodels to 1e-8, without its
  `ComplexWarning`); `k_ar_diff=None` chooses the VAR order of the levels by BIC in `1..min(12, n/10)` minus one;
  2..12 series (the critical-value tables). Asymptotic critical values from `statsmodels.tsa.coint_tables`.
  Wild-bootstrap p-values for the trace statistic of each rank r (Cavaliere, Rahbek and Taylor 2012, 2014): the
  restricted VECM of rank r is estimated, its residuals multiplied by Rademacher draws (one per date, shared across
  equations), the series rebuilt recursively from the first `k_ar_diff + 1` observations, and the statistic
  recomputed; `pvalue = (1 + #{stat* ≥ stat}) / (B + 1)`; the rank is the first r not rejected at `level`
  (sequential). Replicates batched on `xp` (`JOHANSEN_GPU_PAYS`). `bootstrap=0` gives the asymptotic rank only.
  `JohansenResult(trace, max_eig, crit_trace, crit_max, pvalue_trace, rank, rank_asymptotic, eigenvalues, beta,
  alpha, k_ar_diff, det_order, nobs, bootstrap, seed)`; `beta` normalised so its first row is 1.
- `hedge_ratio(y, x, method="dols", trend="c") -> HedgeResult`: `method` in `ols | dols | fmols | ccr` (arch;
  DOLS leads/lags by BIC, HAC kernel covariance) or `johansen` (the first cointegrating vector). `HedgeResult(method,
  beta: Series, alpha, se: Series, spread: Series, half_life, sigma_eq, n)`; `spread = y - alpha - x @ beta`.
- `phillips_ouliaris(y, x, test_type="zt", trend="c") -> CointTest(stat, pvalue, critical, test)`.
- `kalman_hedge(y, x, delta=1e-4, warmup=60) -> DataFrame` (CPU; sequential): x and y are demeaned by their means
  over the first `warmup` rows (so a constant shift of either series, as appended data gives, leaves every output
  unchanged); state `(alpha, beta)` a random walk with covariance `delta/(1-delta) I`; the observation variance is the
  OLS residual variance of the warm-up rows and the filter starts after them (no look-ahead). Columns `alpha, beta, spread` (one-step prediction error),
  `spread_std`, `zscore`.

### `unitroot.py` (`stats` extra)

- `unit_root(x, tests=("adf", "dfgls", "pp", "kpss", "za"), trend="c", method="maic", max_lags=None) -> DataFrame`
  (arch): one row per test: `stat, pvalue, lags, nobs, crit_1, crit_5, crit_10, null` (`unit root` or `stationary`),
  `reject_5` (bool). MAIC for ADF, DF-GLS and ZA; PP and KPSS use Newey-West bandwidths.
- `verdict(table) -> str`: `stationary` when ADF or DF-GLS rejects and KPSS does not; `unit root` when neither ADF
  nor DF-GLS rejects and KPSS rejects; `inconclusive` otherwise (confirmatory analysis).

### Services, CLI, API

- `services.relationship_series(settings, assets, kind="levels"|"returns", depth=1) -> (DataFrame, skipped)`;
  `services.leadlag_run`, `coint_run`, `unitroot_run` returning dataclasses that the CLI prints and the API returns.
- CLI (help panel "Statistics"): `leadlag X Y [--max-lag 10] [--depth 1]` (CCF, Hayashi-Yoshida, Granger table),
  `coint ASSET... [--det-order 0] [--lags N] [--bootstrap 399] [--seed 0] [--hedge dols]` (Johansen table, rank,
  hedge ratio with standard errors, spread half-life; Engle-Granger and Phillips-Ouliaris for two assets),
  `unitroot ASSET [--on levels|returns] [--trend c|ct]` (test table and verdict). Exit codes as the other commands.
- API: `POST /v1/leadlag`, `/v1/cointegration`, `/v1/unitroot`; limits `max_lag ≤ 60`, assets `2..12`,
  `bootstrap ≤ 9999`, `k_ar_diff ≤ 24`, `depth ≤ MAX_DEPTH`; unknown assets 4xx, missing data 404,
  `DependencyError` 501.

### Invariance to appended data (decided)

Appending data shifts every earlier stored level by a constant. Options with an intercept are invariant (the
intercept absorbs it): `trend` in `c | ct | ctt`, `det_order` 0 or 1, the demeaned Kalman filter. The library still
accepts `det_order=-1` and `trend="n"` (documented: meaningful only for series with a true zero); the services, CLI
and API do not offer them for stored series. Tests pin the invariance by appending rows that cross a roll.

### Notebook 07

Synthetic data with known answers (a planted lag of 3 rows; a cointegrated triple with known vector; a random walk vs
an AR(1); two calendars with different holidays for Hayashi-Yoshida) carries every claim. The stored seed data is thin
(builder check: after gaps, tens of usable rows per pair — e.g. 49 common return rows for ZS/ZM/ZL, 84 for ZS/SOY), so
its cells are illustrative only: they show the commands and their honest output (short-sample warnings, NaN where a
test cannot run). No data is fetched for M6. With gaps, a lag counts rows of the common dates, not calendar sessions
(stated in the docs). CLI cells; GPU cells when a GPU is free.

## Decision table (autonomous calls)

| # | Decision | Why | Cost if wrong |
|---|---|---|---|
| 1 | Approach A: statsmodels + `arch` + in-house NumPy/CuPy | Published response surfaces; GPU where batched | One extra dependency in `stats` |
| 2 | Positive lag = x leads y | Reads as "x leads by k" | Sign confusion; documented and tested |
| 3 | Šidák p-value for the best CCF lag | Exact under the null after prewhitening; analytic | Conservative if lags are correlated |
| 4 | Hayashi-Yoshida time = position on the union calendar | Integer shifts in sessions; no weekend artefacts | Mixed holidays give uneven real time |
| 5 | Levels: `log(ratio_adjusted)` / `difference_adjusted` | Invariant up to a constant to appended data | Different from raw prices; documented |
| 6 | Johansen statistic as statsmodels defines `det_order`; bootstrap p-values | Comparable with the common reference; no tables to type | Case nuances (restricted constant) not offered |
| 7 | Wild (Rademacher) bootstrap, B = 399 default | Robust to heteroskedasticity; CRT recommend wild | Slower than i.i.d.; GPU-batched |
| 8 | DOLS default hedge, HAC covariance | Efficient, simple, valid inference | FM-OLS might suit some data better (offered) |
| 9 | Kalman observation variance from a warm-up window | No look-ahead | Early estimates noisy |
| 10 | MAIC lags for ADF/DF-GLS/ZA | Ng-Perron: size and power | Different lags than statsmodels' AIC `adf` |
| 11 | Confirmatory verdict ADF/DF-GLS + KPSS | Standard practice | "inconclusive" often on short samples |
| 12 | `*_GPU_PAYS = False` until benchmarked | GPU busy now | CPU used where GPU might pay |
| 13 | Builder check 1: real-data examples illustrative; no data fetch in M6 | Seed data has tens of usable rows; synthetic data proves the methods | Notebook's real-data cells say little |
| 14 | Builder check 2: invariance only for options with an intercept; stored-series interfaces offer only those; Kalman demeaned by warm-up means | Keeps the anti-goal exact and testable | `det_order=-1` / `trend="n"` unreachable from CLI/API |
| 15 | Builder check 3: Haugh per-series prewhitening for pairs and the matrix | Valid Šidák p-values; pair and matrix agree exactly | Differs from Box-Jenkins x-filter prewhitening |

## Left to the builder

Internal helper names, the exact BIC search code, how HY overlaps are swept, error messages' wording, table layout of
the CLI output (through `_ui`), and test fixture shapes.

## References

Hoffmann, Rosenbaum, Yoshida (2013) *Bernoulli*; Huth, Abergel (2014) *J. Empirical Finance*; Box, Jenkins
(prewhitening); Granger (1969); Johansen (1988, 1991); Cavaliere, Rahbek, Taylor (2012) *Econometrica*, (2014)
*Econometric Reviews*; Stock, Watson (1993) DOLS; Phillips, Hansen (1990) FM-OLS; Park (1992) CCR; Phillips,
Ouliaris (1990); Elliott, Rothenberg, Stock (1996) DF-GLS; Ng, Perron (2001) MAIC; Phillips, Perron (1988);
Kwiatkowski et al. (1992) KPSS; Zivot, Andrews (1992); Sheppard, `arch` documentation.

# Commodity-specific signals: design

Item 2 of [future_features.md](../../future_features.md). Autonomous period: the options below were taken by default
and are listed under "Decisions taken by default".

## Intent

Signals today are price-only (momentum, carry, value, seasonal). The literature's commodity factors also use curve
shape, positioning, fundamentals and weather, and a research toolkit needs the standard ways to combine and regime-filter
them. This item adds the factor library, offline, point in time, with unit tests and a notebook.

## Goals

1. **Curve factors** from the stored per-contract history: slope, curvature (butterfly of annualised roll yields), carry
   along the whole curve (mean roll yield over consecutive pairs), and **basis-momentum** (Boons-Prado: trailing return
   of the first nearby minus that of the second nearby).
2. **Statistical factors** on the panel: skewness (score = minus the trailing skewness) and idiosyncratic volatility
   (score = minus the volatility of the residual against the equal-weighted market).
3. **Carver-style trend ensemble**: EWMAC forecasts at several speeds, volatility-normalised, capped at +-20, combined
   with a forecast-diversification multiplier (FDM) from the expanding pooled correlation of the rule forecasts.
4. **Regimes**: a Gaussian hidden Markov model (EM in NumPy, forward filtering) and a CUSUM change-point detector.
5. **ML signal**: pooled ridge regression of the next-period return on lagged features, evaluated by purged
   walk-forward (`validation.walk_forward`), returning out-of-sample predictions and an honest report (IC, hit rate).
6. **Exogenous signals from user-supplied files**: CFTC COT (hedging and speculative pressure), fundamentals
   (stocks-to-use, seasonal anomaly vs the last k years, report surprise z-score), weather (degree days, ENSO regime).
   Every exogenous series is aligned **as of its release date** (explicit `release_date` column, or `report_date +
   lag_days`), never its observation date.
7. The panel-only factors (`skewness`, `idio_vol`, `trend`) through `backtest_run`, the `backtest` command and `POST /v1/backtest` (no separate `factor_run` / `factor` command / route, see "Changes made while building"), and notebook 11.

## Non-goals

- No network fetchers (EIA, USDA, NOAA, CFTC downloads): data enter as files or frames with a documented schema.
- No intraday data, no vendor APIs, no order layer.
- No claims of profitability: the notebook uses seeded synthetic data with planted effects, plus the seed curves.

## Anti-goals

- Look-ahead of any kind: every score at `t` uses only information released by `t`. The HMM fits on a stated training
  window and says which rows are in sample.
- A score that silently uses a different calendar from the panel: all signals return frames on the panel's index.

## Approaches

A. **Library of pure functions + one service** (picked): each factor is a function on `AssetPanel` / frames, tested on
   its own; `services.factor_positions` stitches the panel-only ones to the backtest. Smallest, matches `signals/`.
B. A plug-in registry with classes per factor. More ceremony, no user needs it yet.
C. Wrap `hmmlearn` / `scikit-learn`. New heavy dependencies for 60 lines of NumPy; rejected.

## Formulas and conventions

- Roll yield between depths `i < j` as in `carry.roll_yield`: `ln(F_i / F_j) * 365.25 / days`. Slope = depth (1, 2),
  curvature = `y(1,2) - y(2,3)`, curve carry = mean of `y(k, k+1)` for `k = 1 .. n-1` that are finite (n = 4).
- Basis-momentum = `momentum(front) - momentum(second)` on the same window.
- Skewness score `-g1` of the unit pnl over the window (80 % finite as in `_windows`); idiosyncratic volatility = std of
  `pnl_i - beta_i * market` over the window, `market` = row mean of the other assets; score `-sigma_idio`.
- EWMAC(fast, slow) = `(EWMA_fast(price) - EWMA_slow(price)) / sigma_price`, on cumulative unit pnl as the price proxy;
  forecast scalars `{8: 5.3, 16: 3.75, 32: 2.65, 64: 1.87}` rescale each rule to mean absolute value 10 (superseded: expanding scalars, see below); capped +-20.
  FDM = `min(1 / sqrt(w' H w), 2.5)` with `H` the expanding pooled correlation of the rule forecasts over the cells where every rule exists (no shift is needed: row `t` uses rows up to `t`).
  Positions come from `vol_target(forecast / 10, ...)`.
- HMM: K = 2 Gaussian states, EM on the first `fit_rows`, filtered probabilities for all rows (rows up to `fit_rows`
  flagged in sample). CUSUM: two-sided on returns standardised with an expanding sigma, threshold h, drift k.
- Ridge: standardised features, closed form, `lambda` fixed; target = pnl summed over the next `horizon` rows; training
  windows are purged by `horizon`.
- Point-in-time alignment: `align_release(frame, index, value, release_date=None, lag_days=0)` = as-of join
  (backward) of the value on the release date.
- COT: hedging pressure = `(prod_long - prod_short) / oi`, speculative = `(mm_long - mm_short) / oi`; signals are the
  rolling percentile rank of each over `window` weekly observations, centred (`2 * pct - 1`). Default lag 4 days
  (Tuesday data, Friday afternoon release after the close, usable Monday); scores older than 21 days are stale.

## Testing plan

Exact values on hand-made frames (basis-momentum, slope, curvature, degree days, hedging pressure); look-ahead tests
(truncate the future: scores up to `t` unchanged; release-date tests: a value is not visible before its release);
planted effects (a skewed asset ranks low, a noisy asset ranks low on idio-vol, a planted trend gives a positive
ensemble Sharpe, a planted predictor gives a positive OOS IC while pure noise gives IC near 0); HMM recovers the
means and variances of a simulated two-state series and its filtered probabilities use no future rows; CUSUM flags a
planted level shift within a bounded delay; determinism; service / CLI / API equal the library.

## Changes made while building

- The forecast scalars are the expanding pooled mean of `|rule|` (target 10), not Carver's fixed table: no look-ahead
  and no hard-coded constants.
- `backtest_run` / CLI / API accept the panel-only signals (`skewness`, `idio_vol`, `trend`). Curve factors,
  basis-momentum, ML and exogenous signals are library calls: their inputs are not in `asset_frames`.
- The ENSO regime is confirmed only after `min_run` periods (no look-ahead), so it lags the raw index on purpose.
- On the shipped seed only soybeans have a long series: `idio_vol` and `trend` return NaN there (logged); the notebook
  says so.

- Review fixes (one pass, each with a failing test first): `idio_vol` / `skewness` positions are ranked across assets
  (`factor_positions`; a sign rule made `idio_vol` "short everything"); `trend` keeps the forecast size; the FDM
  correlation uses only cells where every rule exists; the `MIN_ROWS` gate counts rows, not asset-row cells; COT scores
  go stale after 21 days and the default lag is 4 days; the HMM variance floor is relative (no state on exact-zero
  returns); `seasonal_anomaly` uses strictly earlier observations; `align_release` rejects tz-aware or unsorted
  indexes with a `ConfigError`.

## Decisions taken by default

1. Offline only (data as files), no fetchers. 2. In-house HMM/ridge in NumPy. 3. FDM from expanding pooled
correlation. 4. COT default lag 4 days. 5. `backtest_run` covers the panel-only factors; ML and exogenous signals
are library functions shown in the notebook (their inputs are not in the data layer). 6. Builder-check replaced by the
final whole-branch review.

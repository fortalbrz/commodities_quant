# Portfolio construction: design

Item 3 of [future_features.md](../../future_features.md). Autonomous period: choices below were taken by default.

## Intent

`vol_target` gives every active asset the same stand-alone risk and ignores how assets move together, so the book's
volatility drifts below its target when assets are uncorrelated and toward it when they are not, trades every day, and
has no notion of margin, leverage or capacity. This item adds the standard fixes, offline, on the existing panel.

## Goals

1. **Shrunk covariance**: `ledoit_wolf` (Ledoit-Wolf 2004, shrinkage to a scaled identity) and a rolling `covariance_at`.
2. **Risk weights**: `inverse_vol`, `risk_parity` (equal risk contribution), `hrp` (Lopez de Prado's hierarchical risk
   parity, in-house single-linkage clustering, no SciPy).
3. **Correlation-aware sizing**: `portfolio_positions` turns a signal (signs or forecasts) into positions whose book
   volatility is the target (`p' S p`), with weights from one of the methods, re-estimated every `step` rows from the
   trailing window only.
4. **No-trade bands**: `buffer(positions, band)` trades to the nearest edge of a band around the target position.
5. **Limits**: `apply_limits` (per-asset cap, gross-exposure cap, margin cap from per-asset margin rates), scaling a
   row down proportionally, and `margin_usage`.
6. **Capacity**: `impact_drag` (square-root impact on the traded notional against the asset's average daily volume) and
   `capacity_curve` (Sharpe against capital).
7. `backtest_run`, the `backtest` command and `POST /v1/backtest` accept `sizing`, `buffer` and `max_gross`.
8. Notebook 12.

## Non-goals

No optimiser with constraints (mean-variance, Black-Litterman), no intraday or order-book impact, no margin model
beyond a fixed rate per asset, no tax or financing. ADV and margin rates are user-supplied (no fetchers).

## Anti-goals

Look-ahead: the covariance at row `t` uses returns up to `t - 1`... rows up to `t` (positions are applied from `t + 1`
by `backtest`), estimated on the trailing window only. A silent unit mix: roots (returns) and spreads (price units)
have incomparable covariances, so covariance-based sizing treats the panel's assets as they are; mixed-kind panels are
accepted but the notebook and docstring say covariances are in each asset's own pnl units.

## Approaches

A. **One module `portfolio.py` of pure functions + service hooks** (picked): smallest, matches `signals/`.
B. A `Portfolio` class with state. More ceremony, not needed (the backtest is stateless).
C. Wrap `scikit-learn` / `riskfolio-lib` / `PyPortfolioOpt`. New dependencies for ~250 lines of NumPy; rejected.

## Formulas and conventions

- LW: `S` sample covariance (ddof 0, demeaned), `mu = tr(S)/p`, `d2 = ||S - mu I||_F^2 / p`,
  `b2 = min(d2, (1/T^2) sum_t ||x_t x_t' - S||_F^2 / p)`, `a = d2 - b2`; shrunk = `b2/d2 * mu I + a/d2 * S`.
  Rows with any NaN are dropped (listwise, logged); fewer than `p + 1`... fewer than 3 rows: NaN (logged).
- ERC: cyclical coordinate descent of Maillard-Roncalli-Teiletche on `0.5 w' S w - (1/p) sum log w_i`, then normalised.
- HRP: distance `sqrt((1 - rho)/2)`, single linkage, quasi-diagonal order, recursive bisection with cluster variances
  of inverse-variance portfolios.
- Signed positions: for a sign vector `s` the covariance is `D S D`, `D = diag(s)`; weights are for `|p|` and the
  position is `s * w * k` with `k = target / (sqrt(252) * sqrt(p' S p))` so the book's annual volatility is `target`.
- Buffer: for target `x_t` and held `h`, `lo, hi = x (1 -+ band)` ordered; `h' = clip(h, lo, hi)`; first value = target.
- Limits: row scale `min(1, max_gross / sum|p|, max_margin / sum(m_i |p_i|))`; per-asset clip before it.
- Impact: cost of trading `q` (fraction of capital) in asset `i`: `y * sigma_i * sqrt(|q| C / ADV_i)` per unit
  of traded value; `drag_t = sum_i |dq_i| * y * sigma_i * sqrt(|dq_i| C / ADV_i)` as a fraction of capital.

## Testing plan

Exact values (LW on a known matrix, ERC equal contributions, HRP on a two-block matrix, buffer edge cases, limits);
properties (LW shrinkage in [0, 1], ERC contributions equal, HRP weights positive sum 1, book volatility equals the
target on a known covariance); point-in-time (truncating the future leaves earlier positions unchanged); degenerate
inputs (one asset, all-NaN asset, singular covariance, constant series); service / CLI / API parity.

## Decisions taken by default

1. Own clustering and ERC solver (no SciPy). 2. Covariance of unit pnl, trailing window 252, re-estimated every 21
rows. 3. Buffer relative to the target position. 4. Capacity library-only (needs ADV from the user). 5. Builder-check
replaced by the final whole-branch review.

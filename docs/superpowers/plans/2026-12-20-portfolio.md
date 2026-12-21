# Portfolio construction implementation plan

> **For agentic workers:** executing-plans, inline; TDD per task; ledger at `.superpowers/sdd/2026-12-20-portfolio/progress.md`.

**Goal:** shrunk covariance, risk weights, correlation-aware sizing, buffers, limits, capacity, service hooks, notebook 12.
**Spec:** `docs/superpowers/specs/2026-12-20-portfolio-design.md`.

## Global Constraints
ruff/pyrefly clean, coverage >= 90 %, `ConfigError` only for bad arguments (data problems: NaN + log), no look-ahead,
frames on the panel index, no new dependencies, deterministic.

## Review Focus
1. Look-ahead in the rolling covariance. 2. Singular / one-asset / all-NaN assets. 3. Sign handling in ERC/HRP.
4. Buffer with NaN positions and sign flips. 5. Limits when margin rates are missing for an asset.

### Task 1: covariance (`portfolio.py`: `ledoit_wolf`, `covariance_at`)
### Task 2: weights (`inverse_vol`, `risk_parity`, `hrp`)
### Task 3: sizing (`portfolio_positions`)
### Task 4: buffer, limits, margin (`buffer`, `apply_limits`, `margin_usage`)
### Task 5: capacity (`impact_drag`, `capacity_curve`)
### Task 6: service / CLI / API (`sizing`, `buffer`, `max_gross`)
### Task 7: notebook 12, figure test, docs sync
### Task 8: gate, review, one fix pass, PR (base feat/commodity-signals)

## Changes made while building

- Added `hrp_order` (public, for the clustered heatmap), `capacity` (the capital at a Sharpe fraction) and a `min_rows`
  argument of `covariance_at` (default half the window).
- Service takes `cov_window` too; `factor_signal` split out of `factor_positions` so the portfolio sizings reuse it.
- `buffer` is relative to the target, so a target near zero is never held away from zero by more than the band.

## Final review (opus) — fix pass, 2026-12-20

Fixed, each test-first: mixed-unit shrinkage (shrink the correlation, not `mu * I`), constant pnl getting the largest
position, delisted assets counting for ever against gross / margin limits, a closed market erasing the day's impact,
forecast size lost to the single scale factor (now `k` from the signs), unbounded leverage on collinear hedges
(`max_leverage=10`), typos and NaN in `max_position`.

Deferred minors: limits overshoot on holidays (documented), gross / margin / impact meaningless on mixed-unit panels,
`buffer` keeps its held position through a NaN target, HRP clustering is O(n^3) in Python (4.8 s at 200 assets),
listwise deletion in `ledoit_wolf` after a delisting, impact booked one row after `backtest` books costs.

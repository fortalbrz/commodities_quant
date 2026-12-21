# Commodity signals implementation plan

> **For agentic workers:** executing-plans, inline; TDD per task; ledger at `.superpowers/sdd/2026-12-20-commodity-signals/progress.md`.

**Goal:** the item-2 factor library, service/CLI/API and notebook 11.
**Spec:** `docs/superpowers/specs/2026-12-20-commodity-signals-design.md`.

## Global Constraints
ruff/pyrefly clean, coverage >= 90 %, `ConfigError` only for bad arguments (data problems: NaN + log), no look-ahead,
all frames on the panel index, no new dependencies.

## Review Focus
1. Look-ahead in FDM, HMM, ridge, COT alignment. 2. Panels with short samples / one asset / all-NaN assets: NaN, no
exception. 3. Release date after the panel end. 4. Duplicate dates in exogenous frames. 5. `factor_run` with no data.

### Task 1: curve factors and basis-momentum
`signals/curve.py`: `curve_factors(history, spec, n=4) -> DataFrame[base_date, slope, curvature, carry_curve]`,
`curve_signal(factors, panel, column, window=1)`; `signals/basis.py`: `basis_momentum(front, second, lookback=252, skip=0)`.
Tests: `tests/test_signals_curve.py` (exact slope/curvature on a hand-made curve, whole-curve carry, basis-momentum
equals momentum difference, truncation invariance).
### Task 2: skewness and idiosyncratic volatility
`signals/factors.py`: `skewness(panel, window=252)`, `idio_vol(panel, window=252)`. Tests: planted skew / noise ranking,
truncation invariance, one-asset panel NaN.
### Task 3: trend ensemble
`signals/trend.py`: `ewmac`, `trend_ensemble(panel, speeds=..., vol_window=60) -> TrendForecast(forecast, fdm, rules)`.
Tests: cap, scalars give mean |f| near 10, FDM in [1, 2.5], planted trend positive Sharpe, truncation invariance.
### Task 4: regimes
`regime.py`: `hmm_filter(returns, n_states=2, fit_rows=756, n_iter=100) -> RegimeResult`, `cusum(returns, k, h)`.
Tests: recovery of simulated parameters, filtered probs invariant to future rows after fit window, CUSUM delay.
### Task 5: ML signal
`ml.py`: `ridge_signal(panel, horizon=5, lookbacks=(21,63,126,252), train_rows=756, step=63, alpha=10.0) -> MLResult`.
Tests: planted predictor IC > 0.05 vs noise |IC| < 0.05, purge (training rows end `horizon` before test), determinism.
### Task 6: exogenous signals
`exogenous.py`: `align_release`, `load_cot`, `cot_pressure`, `cot_signal`, `stocks_to_use`, `seasonal_anomaly`,
`surprise_z`, `degree_days`, `enso_regime`. Tests: release-date visibility, exact values, duplicates, schema errors.
### Task 7: service, CLI, API, docs
`services.factor_positions` and the three panel-only signals in `backtest_run` / CLI `backtest` / `POST /v1/backtest` (changed from a separate `factor_run`); docs sync (README, llms*, CHANGELOG,
architecture, roadmap, future_features).
### Task 8: notebook 11 and figure test
`notebooks/_build/11_commodity_signals.py`, `make nb-11`, `tests/test_signals_notebook.py`.
### Task 9: gate, review, fix pass, PR (base feat/validation).

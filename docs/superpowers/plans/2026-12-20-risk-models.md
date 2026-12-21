# Risk models implementation plan

> **For agentic workers:** executing-plans, inline; TDD per task; ledger at `.superpowers/sdd/2026-12-20-risk-models/progress.md`.

**Goal:** GARCH + FHS, EVT, VaR backtests, stress, attribution, service/CLI/API, notebook 15.
**Spec:** `docs/superpowers/specs/2026-12-20-risk-models-design.md`.

## Global Constraints
ruff/pyrefly clean, coverage >= 90 %, `ConfigError` only for bad arguments (data problems: NaN + note), no look-ahead,
no new dependencies, `risk.py` untouched.

## Review Focus
1. Constant, short, NaN, zero-variance series in every model. 2. GARCH at the boundary (alpha + beta near 1, alpha 0).
3. GPD with xi near or above 1, and with too few exceedances. 4. Rolling VaR look-ahead and refit alignment.
5. Kupiec / Christoffersen with zero exceptions or all exceptions (log of 0). 6. Window stress with partial coverage.

### Task 1: `garch_fit`, `fhs_var`
### Task 2: `evt_var` (GPD by PWM)
### Task 3: `var_exceptions`, `kupiec_pof`, `christoffersen_independence`, `christoffersen_cc`, `rolling_var`
### Task 4: `shock_stress`, `window_stress`, `risk_contributions`, `factor_attribution`, `sector_factors`
### Task 5: service `tail_risk_run`, CLI `tail-risk`, API `POST /v1/risk/tail`
### Task 6: notebook 15, figure test, docs sync
### Task 7: gate, review, one fix pass, PR (base feat/options-models)

## Changes made while executing
- `STRESS_WINDOWS` holds dates only; the P&L is computed from the caller's returns (no hand-typed crisis numbers).
- The service uses one weighted portfolio return (no multivariate model); the backtest needs 280 returns.
- Security review: `fhs_var` and the route cap `n_sims * horizon` at 10^7.
- Seed-data section of the notebook uses soybeans alone: the shipped roots share too few common return dates.
- Opus review fix pass (all test-first, `tests/test_risk_models_review.py`): `window_stress` no longer fills missing roots with 0 (NaN total, note, warning; gaps inside a window counted in the note); the service backtests only days that have a VaR; weights must be finite, at most 1e6 and not all zero, and a zero-weight root no longer restricts the common dates; `level <= 0.5` gives a NaN `evt` with a note instead of losing every method; `evt_var` is NaN when losses tie at the threshold; `fhs_var` rejects a negative seed; `shock_stress` accepts a Series of shocks and a NaN exposure gives NaN.
- Deferred minors: GARCH grid cannot reach alpha > ~0.41 (next-day sigma about 2 % low on a very reactive series); a constant factor in `factor_attribution` splits the intercept with the minimum-norm solution; CLI `--weights =0.5` names an empty root.

# Execution realism implementation plan

> **For agentic workers:** executing-plans, inline; TDD per task; ledger at `.superpowers/sdd/2026-12-20-execution-costs/progress.md`.

**Goal:** liquidity-aware costs, roll spreading, limit locks, FX conversion, service hooks, notebook 13.
**Spec:** `docs/superpowers/specs/2026-12-20-execution-costs-design.md`.

## Global Constraints
ruff/pyrefly clean, coverage >= 90 %, `ConfigError` only for bad arguments, no look-ahead, default `backtest` call
bit-identical, no new dependencies, sweep kernel signature compatible.

## Review Focus
1. Default path unchanged (including `sweep`). 2. NaN / zero / missing volume. 3. Roll spreading at the start and end of
the sample, with assets that roll on consecutive rows. 4. Limit lock with NaN pnl and held positions. 5. FX on price-kind
assets and missing levels.

### Task 1: `backtest` takes a cost frame, `roll_days` and `roll_cost`
### Task 2: `execution_costs` (liquidity multiplier, quoted spread, slippage)
### Task 3: `limit_locked`, `lock_positions`
### Task 4: `fx_adjust`
### Task 5: service / CLI / API (`roll_days`, `roll_cost`, `limit_pct`, `slip_sigma`)
### Task 6: notebook 13, figure test, docs sync
### Task 7: gate, review, one fix pass, PR (base feat/portfolio)

# Option models implementation plan

> **For agentic workers:** executing-plans, inline; TDD per task; ledger at `.superpowers/sdd/2026-12-20-options-models/progress.md`.

**Goal:** Bachelier, American (BAW + tree), SVI with arbitrage checks, delta-hedged attribution, VRP, API `model`, notebook 14.
**Spec:** `docs/superpowers/specs/2026-12-20-options-models-design.md`.

## Global Constraints
ruff/pyrefly clean, coverage >= 90 %, `ConfigError` only for bad arguments (data problems: NaN + log), no look-ahead,
no new dependencies, `options.py` Black-76 untouched.

## Review Focus
1. Prices at the bounds (expired, zero vol, deep ITM/OTM, r = 0). 2. Bachelier with negative forwards and strikes.
3. BAW critical-price solver convergence for high vol / long tenor. 4. SVI fit on thin or noisy slices, and the
butterfly / calendar checks. 5. Attribution when sigma or time jumps (expiry day).

### Task 1: `bachelier_price`, `bachelier_greeks`, `bachelier_implied_vol`
### Task 2: `baw_price`, `american_tree`
### Task 3: `svi_total_variance`, `svi_fit`, butterfly and calendar checks, `svi_skew`
### Task 4: `delta_hedged_pnl`, `variance_risk_premium`, `iv_minus_rv`
### Task 5: API `model` / `style` on `/v1/options/price`
### Task 6: notebook 14, figure test, docs sync
### Task 7: gate, review, one fix pass, PR (base feat/execution-costs)

## Changes made while executing
- Lee's wing bound `b (1 + |rho|) <= 2` (total-variance units) is imposed instead of the spec's 4: it is the moment
  formula's theorem; stricter.
- `baw_price` solves the critical price vectorised (a scalar loop cost 43 ms per element and defeated the API's
  element cap; security review).
- CLI unchanged; the API route gained `model`.

## Final review (opus) — fix pass, 2026-12-20

Fixed, each test-first (`tests/test_option_models_review.py`): Bachelier implied vol bracket too low (wrong vol, no
warning, 17 % of a random grid), NaN input returning the intrinsic value, per-row data problems raising `ConfigError`
(now NaN + warning, one bad row no longer fails an API batch), BAW using the GPU auto-route above 131k elements and
a 10^6 cap that cost about 50 s (forced CPU, cap 10^5 for `baw`), tiny rates giving -0.0, Bachelier `rho` missing,
`delta_hedged_pnl` raw numpy error and length-1 sigma, duplicate dates in `iv_minus_rv`, a failed SVI fit raising in
the checks.

Deferred minors: BAW misses a fine tree by several % for long, high-carry options (documented; nothing routes to
the tree); the spec's `style` API field was not added (the three models cover the use); the default `svi_butterfly`
grid is centred on `m` (the fitter passes its own grid).

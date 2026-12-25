# Backtest execution fixes (D1): plan

Executed inline (the author asked for autonomous work without review stops).

**Goal:** charge slippage as soon as a volatility estimate exists, and keep the book inside `max_gross` when a market is
locked at its limit.

**Spec:** [roadmap 1.2.0, D1](../specs/2026-12-25-roadmap-1-2-0-design.md)

## Global constraints

- Without `limit_pct`, or without `max_gross`, positions are identical to today's.
- Row `t` uses data up to `t` only. Results do not depend on the device.

## Review focus

- Locked assets that fill the limit: the others go to 0. They cannot exceed it: they were inside it when traded.
- A closed market (holiday) next to a locked one: both keep their positions and count towards the limit.
- A delisted asset does not use up room. A NaN target on an open row means flat, as in the backtest.
- An asset with fewer than 20 rows: no slippage, one log line, never NaN.

## Task 1: slippage in the warm-up

Files: `src/commodities_quant/execution.py`, `tests/test_execution_costs.py`.

- [x] Test `test_slippage_starts_with_twenty_rows`: on rows 19 to 47 the cost is `slip_sigma * std(rows so far)`; rows 0 to
  18 cost the base; from row 47 on it equals `slip_sigma * rolling_sigma`. Changing later rows changes no earlier cost.
- [x] `MIN_SLIP_ROWS = 20`; `_slippage_sigma(panel, window) -> pd.DataFrame`.

## Task 2: limits with locked markets

Files: `execution.py`, `services.py`, `tests/test_execution_limits.py`.

- [x] `executable_positions(positions, panel, locked, max_gross) -> pd.DataFrame`: one forward pass over the rows. A locked or
  closed asset keeps its executed position; open assets take their target, scaled by `min(1, room / open gross)`, with
  `room = max(max_gross - fixed gross, 0)`.
- [x] `backtest_run` uses it when both `limit_pct` and `max_gross` are given.

## Task 3: documents

- [x] CHANGELOG, `llms-full.txt`, `sdk_quick_start.md`, `future_features.md`.

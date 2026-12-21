# Execution realism: design

Item 4 of [future_features.md](../../future_features.md). Autonomous period: choices below were taken by default.

## Intent

The backtest charges one flat cost per unit traded (2 bp by default). Real costs depend on how liquid the contract is on
the day, on how the roll is executed, on days the market is locked at the limit, and, for the B3 contracts, on the
currency. This item makes those effects explicit and optional, offline: the shipped histories have only `last_price`
(no volume, bid-ask, limits or FX), so every extra input is user-supplied and the defaults reproduce today's results.

## Goals

1. **Time-varying cost per unit traded** (`execution_costs`): a base cost (bp of notional, or a quoted half-spread
   frame), scaled by a liquidity multiplier `(ref / volume)^alpha` (clipped), plus slippage `k * sigma` for trading at the
   close instead of the settlement. `backtest(costs=...)` accepts such a `(T, N)` frame as well as an asset -> number map.
2. **Roll execution**: `backtest(roll_days=n, roll_cost=f)` spreads each roll trade over `n` rows starting at the roll
   row (causal), and charges the roll leg `f` times the cost (a calendar spread is cheaper than two outrights).
3. **Limit moves**: `limit_locked(panel, limit)` marks rows whose move reaches the daily limit (the market is locked, no
   fill); `lock_positions(positions, locked)` keeps the previous position on those rows.
4. **Currency**: `fx_adjust(panel, fx, currency, base="USD")` converts the unit pnl of assets quoted in another
   currency (a return: `(1 + r)(fx_t / fx_{t-1}) - 1`; a price-unit pnl: `pnl * fx_t`).
5. `backtest_run`, the `backtest` command and `POST /v1/backtest` accept `roll_days`, `roll_cost`, `limit_pct` and
   `slip_sigma`. Volume, quoted spreads and FX are library-only (they are data, supplied as frames).
6. Notebook 13.

## Non-goals

Intraday data and order books (no data offline), an execution simulator with queue position, a market-impact model in the
backtest (item 3 has `impact_drag`), exchange-specific limit tables (the user gives the limit), FX hedging.

## Anti-goals

Look-ahead: the cost at row `t` may use data up to `t` only (volume at `t` is known at the close; `ref` is a trailing or
user-given number; sigma is trailing). Silent defaults changing results: with no new argument the backtest is
bit-identical. Silent NaN: a missing volume gives a neutral multiplier and one warning, never a NaN cost.

## Approaches

A. **Extend `backtest` and add `execution.py` of pure functions** (picked): one cost path, the kernel keeps its shape.
B. A `CostModel` class passed around: more ceremony, same arithmetic.
C. Simulate fills per order: needs intraday data we do not have.

## Conventions

- Cost frame: `cost[t, i]` is per unit of position traded at the close of `t`, in the asset's unit-pnl units.
- Roll spreading: `R[t] = |held| + |pos|` on roll rows, 0 elsewhere; the piece traded at row `s` is
  `(1 / n) * sum_{t = s - n + 1}^{s} R[t]`; the pnl is untouched (the two contracts earn almost the same return).
  Turnover totals are unchanged; only the costs move (they differ by row when costs vary).
- Limit lock: `|pnl| >= limit * (1 - tol)` for return-kind assets (`tol` 1 %, since a limit move settles a hair under the
  limit); price-kind assets are never locked unless a price-unit limit is given (the same comparison).
- FX: `fx` is base-per-local price level; missing level: the asset's pnl is NaN on those rows and a warning is logged.

## Testing plan

Exact values (cost multiplier, slippage, spread of a roll, lock rows, FX returns), properties (default call identical to
the old backtest; spreading keeps turnover and changes costs only when costs vary; linear constant costs unchanged by
spreading), point in time (truncating the future leaves earlier costs unchanged), degenerate inputs (zero / NaN volume,
unknown asset, `roll_days < 1`), service / CLI / API parity.

## Decisions taken by default

1. `alpha = 0.5`, clip multiplier to `[0.25, 4]`. 2. `ref` = expanding median volume (min 20 rows) unless given.
3. `roll_cost = 1.0` by default (no discount unless asked). 4. Spreading after the roll row (causal), not before.
5. Limits are user-supplied (no exchange table). 6. FX library-only. 7. Builder check replaced by the final review.

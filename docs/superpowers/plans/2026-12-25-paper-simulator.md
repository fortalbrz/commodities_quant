# Paper simulator (D9): plan

Executed inline. **Spec:** [roadmap 1.2.0, D9](../specs/2026-12-25-roadmap-1-2-0-design.md)

**Goal:** follow a backtest signal day by day with whole contracts, limits, costs and next-day fills. No broker, no real
order.

## Decisions

- `paper.py` is the engine, without I/O: state + days + prices + targets -> new state and ledgers. `paper_services.py` keeps
  accounts on disk.
- A day `t`: mark the positions at the settlement; check the drawdown; fill the orders of the day before; decide the
  targets on the equity of `t`; write the orders for the next session.
- Whole contracts are rounded to the nearest and then cut until every limit holds.
- After the drawdown stop an order can only make a position smaller. A roll keeps the size.
- An account freezes its signal, roots and every parameter at `init`, the ones of `config.toml` included. A later change of
  the file does not change the account.
- A run stops at the last day that every root has, and names the root it waits for.
- Ledgers are dated and only grow. `account.json` is written last and says up to which day they count, so an interrupted
  write leaves the previous state.
- `contract_size` in `instruments.toml`, in the quantity of the price unit. Without it, or in a currency other than USD, a root
  is refused.
- Every setting is in `[parameters.paper]`.

## Review focus

- No look-ahead: later prices never change an earlier order or fill.
- Running twice, running week by week and running once give the same ledgers.
- Limits hold for the targets; the stop survives a restart; `resume` restarts the peak.
- Missing prices, limit days, negative prices, equity at or below zero.

## Tasks

- [x] 1. `contract_size`, engine, comparison with `backtest`.
- [x] 2. Accounts on disk, parameters.
- [x] 3. Commands `paper init|run|status|orders|resume`.
- [x] 4. Notebook 19, documents.

## Review

An independent review reproduced ten defects; each has a test. The main ones: waiting orders did not count in the gross
limit; a position whose old contract lost its prices was stuck; the automatic window of `ml` and the facts of the products
followed the configuration after the start; a damaged ledger was overwritten. A root on a price-limit day is now decided
again every day, so an order that waited follows the newest signal.

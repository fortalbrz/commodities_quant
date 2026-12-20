# Vision

## Problem
Commodity futures research breaks generic equity tooling. Contracts expire and must be rolled. Prices carry units,
multipliers and currencies. Value lives in the term structure (carry, roll yield), in spreads (calendar, crack, crush)
and in seasonality. The classic errors are silent: look-ahead in roll dates, P&L computed on back-adjusted prices,
and spreads built from mismatched units. `commodities-quant` is one tested library that gets these mechanics right once,
on licensed vendor data, and runs the heavy numerics on the GPU when one is present.

## Users
- **Researcher** (primary): Python API in notebooks and scripts.
- **Batch runs**: the `commodities-quant` CLI for data refreshes, backtests and risk reports.
- **Other tools and agents**: a local HTTP API (FastAPI) over the same core.

## Goals
- Futures curves done right: contract specs, expiry calendars, explicit roll schedules, continuous series, carry/roll yield.
- Spreads and seasonality: calendar, inter-commodity, crack/crush; seasonal profiles; cointegration and half-life.
- Signals and backtesting: carry, momentum, value and seasonality signals; a vectorised backtester with costs and stats.
- Options and risk: Black-76 prices, Greeks and implied vol; vol surfaces; historical, parametric and Monte Carlo VaR/ES.
- GPU whenever available: CuPy on NVIDIA GPUs, NumPy fallback, one code path for both.

## Non-goals
- Order routing, execution or live trading.
- Being a data vendor: no redistribution of licensed data.
- Real-time or tick-level streaming.
- A GUI or dashboards.

## Anti-goals
- A backtest that looks good because of look-ahead or because P&L was computed on non-tradable prices.
- Silent fallbacks to different data, contracts or devices that change results without saying so.
- GPU code that is faster but numerically different from the CPU reference beyond a stated tolerance.

## Success criteria
- Every signal and backtest passes a no-look-ahead test (perturbing data after `t` leaves outputs up to `t` unchanged).
- Black-76 prices, Greeks and implied vols match published reference values to 1e-10.
- Each GPU path has a CPU parity test with an explicit tolerance and a recorded benchmark on representative sizes showing
  it is faster end to end, transfers included; otherwise the GPU path is removed.
- Batch results are invariant to `n_jobs`; `make check` stays green with coverage >= 90 %.

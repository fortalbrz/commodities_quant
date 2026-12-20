# M3 — Signals and backtesting (design)

Status: approved by default (autonomous period 2026-12-19..21; every call below is **(default)** and listed in the
decision table for the author to check). Branch `feat/m3-signals-backtest`, from M2 `5b7372f`.

## Intent

Turn the M1b/M2 building blocks (tradable continuous series, roll yield, spread series, seasonal means) into research
the author can trust: carry, momentum, value and seasonality **scores**, turned into **positions**, run through a
**backtester** whose P&L is tradable and point in time, with **performance statistics** and **parameter sweeps** that
run batched on the GPU. The vision's anti-goal is the reason for the whole milestone: a backtest that looks good
because of look-ahead or non-tradable prices is worse than none.

## Goals

1. One input shape for every tradable asset: a **unit-pnl panel** (date x asset) plus a **rolled panel**, built from
   `continuous_series` frames (unit pnl = `ret`, per unit of notional) or `spread_series` frames (unit pnl = `pnl`, per
   package, in the spread's unit).
2. Signals as pure functions returning a **score panel** (date x asset), each value at `t` using only data known at
   `t`: `momentum`, `carry_signal`, `value`, `seasonal_signal`.
3. Position rules: `ts_sign`, `cs_rank`, and `vol_target` (scale each asset to a target annual volatility, equal risk
   across the assets active that day).
4. `backtest(positions, panel, costs)`: positions decided at the close of `t` earn the unit pnl of `t+1`; linear costs
   per unit traded, with the roll trade made explicit; gross, cost, net, turnover and missing-data counts per date.
5. `performance(net)`: annualised return, volatility, Sharpe, Sortino, max drawdown, Calmar, hit rate, skew,
   turnover, cost drag.
6. `momentum_sweep(...)`: the momentum family over a parameter grid, batched on `xp` (GPU when usable), identical to
   looping `backtest` within 1e-9; benchmark recorded.
7. CLI `backtest SIGNAL ASSET...` and `sweep momentum ASSET...` (assets = roots or spread names); notebook 04; docs.

## Non-goals

- Contract counts, multipliers, margin, capital constraints, compounding (results are additive returns of a fully
  collateralised, daily-rebalanced book).
- Execution, slippage models beyond linear costs, intraday data.
- Optimised portfolios (mean-variance, risk parity solvers): M4/M5 territory.
- Sweeps of signals other than momentum (carry/value/seasonal have no long lookback grid worth a GPU kernel yet).
- An HTTP endpoint (the API shell is a later milestone).

## Anti-goals

- Any output at `t` that changes when data after `t` changes (every signal, position rule and the backtest get a
  perturbation test).
- P&L from adjusted levels: unit pnl is the booked contract's own return or the booked package's own pnl.
- Silent fills: a missing unit pnl on a held asset is counted per date and logged, never invented.
- A GPU sweep that differs from the CPU loop beyond 1e-9 relative, or is kept on `auto` while slower end to end.

## Approaches

- **A. Panels + pure functions + one `xp` kernel (chosen).** Scores and positions are pandas DataFrames
  (date x asset); the P&L/cost/stats kernel runs on `xp`, so the single backtest (NumPy) and the batched sweep (CuPy)
  share one code path. Fits the architecture rules (host-side pandas alignment, device arrays for wide work).
- **B. Event-driven loop with orders and fills (rejected).** Readable per day, but slow, impossible to batch on the
  GPU, and models execution, which is a non-goal.
- **C. An external backtesting library (vectorbt, bt, zipline) (rejected).** Equity-centric (no rolls, units or
  spreads), extra dependencies, no CuPy path; vectorbt's licence adds restrictions.

## Design

### Panels (`panel.py`)

`AssetPanel(pnl: DataFrame, rolled: DataFrame, traded: DataFrame, kinds: Mapping[str, str])`, frozen; index =
sorted union of the assets' dates, columns = asset names; `traded[t, i]` is True where asset `i` has a row at `t`
(its market was open), whatever its pnl. `asset_panel(frames: Mapping[str, DataFrame])` takes per asset either a
continuous frame (`ret` column → kind `"return"`) or a spread frame (`pnl` column → kind `"price"`); a frame with
neither, or empty, is logged and skipped. A date on which an asset did not trade is NaN for that asset (its move is
booked on its next date, as the series already do), `traded` False and `rolled` False. A row that exists with a NaN
pnl is a **data gap** (traded, pnl NaN).

### Signals (`signals/` package: `momentum.py`, `carry.py`, `value.py`, `seasonal.py`)

All return a score DataFrame on the panel's index and columns; NaN where not yet defined. Windows count each
asset's **own trading rows** (`traded`), never union rows, so adding an asset never changes another asset's score;
on a non-traded row the score is NaN.

- `momentum(panel, lookback=252, skip=21)`: sum of unit pnl over the `lookback - skip` rows ending `skip` rows before
  `t`; needs at least 80 % finite values in the window (`MIN_FRACTION = 0.8`), else NaN.
- `carry_signal(roll_yields: Mapping[str, DataFrame], index, window=1)`: each root's `roll_yield` (from
  `carry.roll_yield`) reindexed to the panel, optionally averaged over `window` rows (trailing). Assets without a
  frame are NaN.
- `value(panel, lookback=1260, half_window=63)`: `mean(cum[t-lookback-h .. t-lookback+h]) - cum[t]` with
  `cum = cumulative sum of finite unit pnl` (a point-in-time level; adjusted levels are not used because they change
  with later data). Positive = cheap vs five years ago.
- `seasonal_signal(panel, by="month", min_years=3)`: for each `t`, the mean per-year sum of unit pnl over the bucket
  of the **next session** (`t + 1` weekday, pandas `BDay`; exchange holidays ignored, which only matters at a bucket
  edge), using only years strictly before that session's year
  (`seasonality` semantics).

### Positions (`signals/positions.py`)

- `ts_sign(score)`: `sign(score)`, NaN stays NaN.
- `risk_adjust(score, panel, window=60)`: `score / sigma_t` (the same point-in-time sigma as `vol_target`); use it
  before `cs_rank` when the panel mixes roots and spreads, whose scores are in different units.
- `cs_rank(score)`: per date, ranks of the non-NaN scores mapped linearly to [-1, 1] and demeaned; fewer than 2
  scores → all NaN that date.
- `vol_target(raw, panel, target=0.10, window=60)`: `raw / (sigma_t * sqrt(252)) * target / n_active_t`, with
  `sigma_t` the rolling standard deviation of unit pnl over the last `window` rows ending at `t` (at least 80 % finite;
  else NaN) and `n_active_t` the number of assets with a finite scaled position that day. `target` is the annual
  volatility of **each asset's** position before the equal split, so the portfolio's volatility equals `target` only
  when the assets are perfectly correlated, and is lower otherwise. Equal risk per active asset; for price-kind assets the position is per unit of the spread's pnl unit, which makes `position x pnl` a
  fraction of capital (vol-normalised).

### Backtest (`backtest.py`)

`backtest(positions, panel, costs=None) -> BacktestResult(frame, held)`.

- On a row where an asset did not trade, its position is carried from its last traded row (no trade, no cost):
  a position can only change at a close where its market was open.
- `held[t] = positions[t-1]` (positions decided at the close of `t-1`, after the carry). A NaN position means flat,
  at warm-up and mid-series alike (no signal → no position); it is not a fill.
- `gross[t] = sum_i held[t,i] * u[t,i]` over assets with finite `u`; `n_missing[t]` = assets with `held != 0`,
  `traded` True and NaN `u` (data gaps only, never market holidays; logged once with the total).
- Costs: `costs` maps asset → cost per unit of position traded, in that asset's unit-pnl units (e.g. `0.0002` for
  2 bp of notional on a root, `0.0025` US$/bu for a crush package). Traded at the close of `t`:
  `|pos[t] - pos[t-1]|` normally, `|pos[t-1]| + |pos[t]|` when the asset rolls at `t` (close the old contract, open
  the new). `cost[t]` is charged on the row of the trade.
- `frame` columns: `base_date, gross, cost, net, turnover, n_assets, n_missing`; `net = gross - cost`;
  `turnover[t]` = sum of units traded at `t` (roll trades included; a fraction of capital for roots, mixed units when
  spreads are in the book); `n_assets` = assets with a non-zero held position.
- Kernel `_run(pos, u, rolled, cost)` on `xp`, shapes `(T, N)` or batched `(P, T, N)`.

### Performance (`performance.py`)

`PERIODS_PER_YEAR = 252`. `performance(result_or_net) -> PerformanceStats` frozen: `n_days, ann_return, ann_vol,
sharpe, sortino, max_drawdown, calmar, hit_rate, skew, turnover, cost_drag` (drawdown on the cumulative sum of
net). The statistics start at the first row with a non-zero held position (warm-up excluded), per run; `n_days`
counts from there. `turnover` = mean daily turnover x 252; `cost_drag` = mean daily cost x 252 (= annual gross return
minus annual net return). Given a bare net Series, `turnover` and `cost_drag` are NaN. Fewer than 2 days → NaN
fields (logged). A batched `_stats(net: (P, T))` on `xp` backs the sweep.

### Sweep (`sweep.py`)

`momentum_sweep(panel, lookbacks, skips=(21,), vol_windows=(60,), target=0.10, costs=None, device=None,
max_bytes=...) -> DataFrame` (one row per combination: parameters + `PerformanceStats` fields). Positions =
`vol_target(ts_sign(momentum(...)))` computed on `xp` for all combinations at once (rolling sums via cumulative sums
with finite counts), chunked so one chunk stays under `max_bytes` (default 1 GiB). Invalid combinations
(`skip >= lookback`) are skipped and logged. Parity: each row equals `performance(backtest(...))` of the pandas path
within 1e-9 relative on CPU and GPU. Benchmark: N=20 assets, T=5000 rows, P=256 combinations, end to end
(transfers included: host DataFrames in, DataFrame out), the same kernel on NumPy vs CuPy; recorded in the plan
ledger and `docs/development.md`. The result fixes a module constant: if the GPU is not faster, `device=None` /
`"auto"` runs the sweep on the CPU (the shared code stays; explicit `"gpu"` still works). No timing at run time.

### CLI

- `commodities-quant backtest SIGNAL ASSET... [--lookback] [--skip] [--target 0.10] [--vol-window 60]
  [--cost-bps 2] [--depth 1] [--config] [--output]`: SIGNAL in `momentum | carry | value | seasonal`; an ASSET is a
  spread name or a root (stored history → `continuous_series`); positions `vol_target(ts_sign(score))`; prints the
  stats, writes `data_dir/backtests/<signal>.parquet`. `--cost-bps` applies to roots; spreads get cost 0 unless set
  in config (left out of M3). Exit 1 when no asset has data, 2 on bad arguments.
- `commodities-quant sweep momentum ASSET... --lookbacks 63,126,252 [--skips 0,21] [--vol-windows 20,60] [--device]`:
  prints the table sorted by Sharpe, writes `data_dir/backtests/momentum_sweep.parquet`.

### Notebook 04 (`notebooks/04_signals_and_backtest.ipynb`)

Panels from seed roots and the crush; each signal on the seed (short lookbacks, stated as a demo) and on a seeded
synthetic 20-asset, 20-year panel with planted momentum; costs and rolls; the no-look-ahead demonstration; the sweep
CPU vs GPU with timings; CLI; non-stop behaviour.

## Tests (beyond the M1a/M1b/M2 conventions)

- Hand-computed numbers for each signal, each position rule, the backtest (including a roll-day cost) and each stat.
- Perturbation (no look-ahead) for every signal, `vol_target`, `cs_rank` and the backtest: changing every unit pnl
  after `t` leaves outputs up to `t` unchanged (the backtest up to `t` as well, since `held[t]` uses `t-1`).
- Sweep parity CPU vs pandas loop (always) and GPU vs CPU (when a GPU is usable), 1e-9 relative.
- Mixed calendars (a B3 root and a CBOT root): union index, NaN where one did not trade, pnl booked once.
- CLI happy path, unknown asset (exit 2), missing history (exit 1), a spread asset.

## Left to the builder

Internal helpers, column order beyond what is listed, log wording, how chunk size is computed from `max_bytes`.

## Decision table (all **(default)**, autonomous period)

| # | Decision | Default | Why | Cost if wrong |
|---|---|---|---|---|
| 1 | Backtest space | Unit-pnl panel; additive returns, fully collateralised, no compounding, no multipliers | Works for roots and spreads alike; no multiplier metadata exists | Contract-count sizing later needs a multiplier field |
| 2 | Execution timing | Decided at close `t`, earns `t+1`; costs on the trade row | Architecture rule "positions formed at `t` earn from `t+1`" | None |
| 3 | Costs | Linear per unit traded; roll trades `|pos[t-1]| + |pos[t]|` | Rolls are the commodity-specific cost; linear is enough without execution data | Understates impact for big books |
| 4 | Missing unit pnl on a held asset | Contributes 0, counted in `n_missing`, logged | Keeps other assets' pnl; never silent | Bias if gaps cluster on big moves |
| 5 | Vol estimate | Rolling std, window 60, 80 % finite | Vectorises with cumulative sums on `xp` (EWM is recursive) | Slightly noisier than EWM |
| 6 | Value signal | Point-in-time cumulative unit pnl vs its 5-year-ago average (±63 rows) | Adjusted levels look ahead | None on the seed (too short); synthetic demo |
| 7 | Seasonal signal | Bucket of the next session, earlier years only | Signal at `t` is about `t+1` | None |
| 8 | Sweep scope | Momentum family only (lookback, skip, vol window) | Only family with a grid worth batching | Others loop in pandas |
| 9 | GPU keep rule | Benchmark N=20, T=5000, P=256; `auto` → CPU if not faster | AGENTS hard rule | None |
| 10 | Annualisation | 252 periods | Daily futures sessions | Minor for B3 |

## Calls made after the builder check (all **(default)**)

1. **Market holidays vs data gaps:** the panel carries a `traded` mask. Positions are carried through an asset's
   non-traded rows (no trade, no cost, not in `n_missing`); signal and volatility windows count the asset's own
   trading rows. Rejected: treating holidays as gaps (it would trade at stale prices with newer information and make
   `n_missing` useless).
2. **NaN position after warm-up = flat** (sell out, pay the cost). Rejected: holding the last position (a forward
   fill of stale signals). The 80 % finite rule keeps an isolated gap from flattening the book.
3. **Statistics start at each run's first non-zero held position.** In a sweep, combinations with long lookbacks
   therefore cover fewer days; `n_days` is in the table so the reader can see it. Rejected: counting flat warm-up
   zeros (it penalises long lookbacks).
4. **`turnover` and `cost_drag`** are annualised means (x 252) of the daily turnover (roll trades included) and the
   daily cost; NaN for a bare net Series.
5. **Mixed units in `cs_rank`:** a `risk_adjust` helper divides scores by the point-in-time sigma; the docs say to
   use it before `cs_rank` on a mixed panel. The CLI uses `ts_sign` only, so it is unaffected.
6. **Next session = next weekday** (`BDay`); the M3 seasonal signal sums the unit pnl (simple returns for roots),
   unlike the log returns shown by the M2 `seasonal` command; both are documented.
7. **`target`** is each asset's annual volatility before the equal split; the portfolio's is at most `target`.
8. **GPU keep rule:** one recorded benchmark on this machine (same kernel, NumPy vs CuPy, end to end) fixes the sweep's
   default device; no run-time timing.

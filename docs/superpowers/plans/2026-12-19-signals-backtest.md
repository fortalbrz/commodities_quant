# Signals and Backtesting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Carry, momentum, value and seasonal scores → positions → a point-in-time backtester with explicit roll
costs, performance statistics, and a GPU-batched momentum sweep, for roots and spreads alike.

**Architecture:** An `AssetPanel` (date x asset unit pnl, rolled, traded) built from M1b continuous frames or M2
spread frames; signals and position rules are pandas functions whose windows run on each asset's own trading rows
through shared `xp` window kernels; one `xp` backtest/statistics kernel serves the single backtest (NumPy) and the
batched sweep (CuPy when it pays).

**Tech Stack:** Python >= 3.10, NumPy, pandas, CuPy (optional `gpu` extra) via `array_module`, Typer (CLI).

**Spec:** `docs/superpowers/specs/2026-12-19-signals-backtest-design.md` (read its "Calls made after the builder
check": they override the body where they differ).

## Global Constraints

- No new dependency. `cupy` is imported only in `backend.py`; kernels take `xp = array_module(device)`.
- `PERIODS_PER_YEAR = 252`; `MIN_FRACTION = 0.8` (a window needs `ceil(0.8 * window)` finite values).
- Positions decided at the close of `t` earn the unit pnl of `t+1`; nothing at `t` may depend on data after `t`.
- A position changes only on a row where its asset traded; NaN position = flat; missing unit pnl on a held, traded
  asset contributes 0 and is counted in `n_missing` (logged), never filled.
- Bad parameters (window < 1, `skip >= lookback`, unknown `by`, unknown asset) raise `ConfigError`; data problems are
  logged and give NaN/empty results.
- Gate per task: `uv run ruff format .`, `uv run ruff check . --fix`, `uv run pyrefly check`, `uv run pytest -x -q`
  (coverage >= 90 %), no pipe hiding exit codes. Google docstrings; Raises sections only for explicit raises.
- Every public symbol goes into `llms-full.txt` (Task 10); every feature into notebook 04 (Task 9).

## Review Focus

1. An asset whose market is closed while others trade: its position is carried, costs nothing, is not in `n_missing`,
   and another market's holiday does not resize it (Task 5, `test_holiday_carries_position`).
2. Degenerate books: one asset, all-NaN scores, all-flat positions → zeros, NaN statistics, no warnings from division
   (Tasks 4 and 6, `test_degenerate_books`).
3. A positions frame misaligned with the panel (missing dates, extra asset): reindexed to the panel (missing = flat);
   an asset not in the panel is a `ConfigError` (Task 5, `test_positions_aligned_to_panel`).
4. A sweep larger than `max_bytes`: chunked, same table as one chunk (Task 7, `test_sweep_chunking_invariant`).
5. A spread asset in the book: its cost is in its pnl unit and its roll day trades `|pos[t-1]| + |pos[t]|` (Task 5,
   `test_roll_cost_on_spread`).

---

### Task 1: Asset panel

**Files:** Create `src/commodities_quant/panel.py`, `tests/test_panel.py`; add `tests/helpers.py::synthetic_frames`.

**Interfaces:**
- Produces: `AssetPanel(pnl, rolled, traded, kinds)` frozen (DataFrames on one sorted `DatetimeIndex` named
  `base_date`, columns = asset names; `kinds[name] in {"return", "price"}`); `asset_panel(frames: Mapping[str,
  DataFrame]) -> AssetPanel`; `carry_untraded(frame: DataFrame, traded: DataFrame) -> DataFrame` (each value on a
  non-traded row replaced by the value of the asset's last traded row, NaN before the first; values on traded rows,
  NaN included, unchanged); `own_index(traded) -> dict[str, ndarray]` (row positions where each asset traded).
- `synthetic_frames(n_assets, n_days, seed, drift=0.0) -> dict[str, DataFrame]`: continuous-style frames
  (`base_date, contract, price, ret, rolled`) on weekdays from 2005-01-03, rolled every 63rd row, asset `A00..`;
  asset 0 skips every 17th weekday (a second calendar).

- [ ] **Step 1: Write the failing tests** (`tests/test_panel.py`)
  - `test_kinds_and_columns`: one continuous frame (`ret`) and one spread frame (`pnl`) → `kinds == {"ZS": "return",
    "crush": "price"}`, `pnl` values equal the inputs on their dates.
  - `test_union_index_and_traded`: A on Mon-Wed, B on Tue-Thu → index Mon-Thu; `traded` A = [T,T,T,F], B = [F,T,T,T];
    `pnl` NaN where not traded; `rolled` False where not traded.
  - `test_data_gap_is_traded_nan`: a row with NaN `ret` → `traded` True, `pnl` NaN.
  - `test_bad_frames_skipped`: an empty frame and a frame with neither `ret` nor `pnl` are skipped, the log names them;
    all frames bad → empty panel (no columns).
  - `test_carry_untraded`: values `[1, 5, nan, 7]`, traded `[T, F, T, F]` → `[1, 1, nan, nan]` (a traded NaN stays
    NaN and is carried as NaN).
- [ ] **Step 2:** `uv run pytest tests/test_panel.py -q --no-cov` → FAIL (import error).
- [ ] **Step 3:** Implement; duplicated dates in a frame keep the last row (logged).
- [ ] **Step 4:** Same command → PASS; gate.
- [ ] **Step 5:** Commit `feat(m3): asset panel`.

### Task 2: Window kernels, momentum and value

**Files:** Create `src/commodities_quant/signals/__init__.py`, `signals/_windows.py`, `signals/momentum.py`,
`signals/value.py`, `tests/test_signals.py`.

**Interfaces:**
- Consumes: Task 1.
- Produces (in `_windows.py`, along the last axis of 1-D or `(..., T)` arrays, NaN-aware via cumulative sums of
  finite values and finite counts): `rolling_sum(x, window, xp)`, `rolling_mean(x, window, xp)`, `rolling_std(x,
  window, xp)` (ddof 1); each NaN where fewer than `ceil(MIN_FRACTION * window)` finite values; `shift(x, k, xp)`
  (NaN-filled); `per_asset(values: DataFrame, traded: DataFrame, fn) -> DataFrame` (applies `fn` to each asset's own
  traded rows as a NumPy array and writes back; NaN on non-traded rows).
- `momentum(panel, lookback=252, skip=21) -> DataFrame`; `value(panel, lookback=1260, half_window=63) -> DataFrame`.
  Exported from `commodities_quant.signals` with every signal and position rule of Tasks 3-4.

- [ ] **Step 1: Write the failing tests**
  - `test_rolling_kernels_match_pandas`: random series with NaNs, windows 1/5/60 → equal to pandas
    `rolling(w, min_periods=ceil(0.8*w)).sum()/mean()/std()` within 1e-12.
  - `test_momentum_hand_numbers`: u = 1..10 at rows 0..9 (one asset), lookback 4, skip 1 → the window is the 3 rows
    ending at `t-1`: at row 9 `7+8+9 = 24`, at row 3 `1+2+3 = 6`; rows < 3 NaN.
  - `test_momentum_own_rows`: the 2-calendar synthetic panel: momentum of asset `A01` identical with and without
    asset `A00` in the panel; NaN on `A00`'s non-traded rows.
  - `test_value_hand_numbers`: u = 0.01 constant, lookback 10, half_window 1 → `cum[t-11..t-9]` mean minus `cum[t]`
    = `-0.10` on every defined row.
  - `test_signals_no_look_ahead` (parametrised over momentum, value; Tasks 3-4 add theirs): perturb every unit pnl
    after a cut (5 cuts) → scores up to the cut unchanged.
  - `test_bad_window_parameters`: `momentum(lookback=0)`, `momentum(skip=252, lookback=252)`, `value(half_window=
    lookback)` → `ConfigError`.
- [ ] **Step 2:** FAIL (import). **Step 3:** Implement: momentum = `shift(rolling_sum(u, lookback - skip), skip)`,
  value = `shift(rolling_mean(cum, 2h + 1), lookback - h) - cum` with `cum` = cumulative sum of finite u (NaN where u
  is NaN), all per asset on own rows. **Step 4:** PASS; gate. **Step 5:** Commit `feat(m3): momentum and value`.

### Task 3: Carry and seasonal signals

**Files:** Create `signals/carry.py`, `signals/seasonal.py`; modify `seasonality.py` (extract
`_expanding_table(increments, by, min_years) -> DataFrame` bucket x year of means over strictly earlier years,
reused by `expanding_seasonal`); tests in `tests/test_signals.py`.

**Interfaces:**
- `carry_signal(roll_yields: Mapping[str, DataFrame], panel, window=1) -> DataFrame`: `roll_yield` per root placed on
  the panel's rows where the root traded (no fill), trailing `rolling_mean(window)` on own rows; assets without a
  frame NaN (logged once).
- `seasonal_signal(panel, by="month", min_years=3) -> DataFrame`: at `t`, `_expanding_table` value for
  (bucket, year) of `t + BDay(1)` from the asset's own unit pnl.

- [ ] **Step 1: Tests**
  - `test_carry_signal_window`: roll_yield `[0.1, 0.2, 0.3]` on three traded rows, window 2 → `[nan, 0.15, 0.25]`
    (window 2 needs 2 finite values); a spread asset → all NaN.
  - `test_seasonal_signal_next_session`: the planted series of `tests/test_seasonality.py` (`jan_up_jul_down`),
    `min_years=2` → on 2022-12-30 (next weekday 2023-01-02) the value is +1.0; on 2022-12-29 it is the December mean 0.
  - `expanding_seasonal` tests still pass unchanged.
  - Add both to `test_signals_no_look_ahead`.
- [ ] **Steps 2-4:** FAIL → implement → PASS; gate. **Step 5:** Commit `feat(m3): carry and seasonal signals`.

### Task 4: Position rules

**Files:** Create `signals/positions.py`; tests `tests/test_positions.py`.

**Interfaces:**
- `ts_sign(score) -> DataFrame`; `cs_rank(score) -> DataFrame`; `rolling_sigma(panel, window=60) -> DataFrame`
  (daily std of unit pnl on own rows); `risk_adjust(score, panel, window=60) -> DataFrame`; `vol_target(raw, panel,
  target=0.10, window=60) -> DataFrame` = `raw / (sigma * sqrt(252)) * target / n_active`, `n_active` = finite
  values per row of `carry_untraded(scaled, panel.traded)`.

- [ ] **Step 1: Tests**
  - `test_cs_rank_hand_numbers`: scores `[3, 1, 2, nan]` → `[1, -1, 0, nan]`; a row with one score → all NaN.
  - `test_vol_target_hand_numbers`: two assets, sigma 0.01 and 0.02 daily, raw `[1, -1]`, target 0.1 → `[0.1 /
    (0.01*sqrt(252)) / 2, -0.1 / (0.02*sqrt(252)) / 2]`.
  - `test_vol_target_ignores_other_market_holiday`: on a row where only asset B is closed, asset A's position equals
    its value with B counted (B's carried position keeps `n_active` = 2).
  - `test_degenerate_books` (part 1): one asset → `cs_rank` all NaN; all-NaN raw → all NaN, no RuntimeWarning
    (`pytest.warns` none / `warnings.simplefilter("error")`).
  - Add `vol_target`, `cs_rank`, `risk_adjust` to the look-ahead test.
- [ ] **Steps 2-4:** FAIL → implement → PASS; gate. **Step 5:** Commit `feat(m3): position rules`.

### Task 5: Backtest

**Files:** Create `src/commodities_quant/backtest.py`, `tests/test_backtest.py`.

**Interfaces:**
- `BACKTEST_COLUMNS = ("base_date", "gross", "cost", "net", "turnover", "n_assets", "n_missing")`;
  `BacktestResult(frame: DataFrame, held: DataFrame)` frozen.
- `backtest(positions, panel, costs: Mapping[str, float] | None = None) -> BacktestResult`.
- `_run(pos, u, rolled, cost, xp) -> tuple[gross, cost, turnover, n_assets, n_missing]` on arrays `(..., T, N)`
  (pos already carried and NaN→0; `u` NaN allowed; `cost` shape `(N,)`).
- `carry_index(traded: ndarray) -> ndarray` (host): for each `(t, i)` the row of the last traded row ≤ `t` (or -1);
  the sweep gathers with it via `xp.take_along_axis`.

- [ ] **Step 1: Tests**
  - `test_backtest_hand_numbers`: one asset, u = `[nan, 0.01, -0.02, 0.03]`, positions `[1, 1, -1, -1]`, rolled
    `[F, T, F, F]`, cost 0.001 → gross `[0, 0.01, -0.02, -0.03]`, turnover `[1, 2, 2, 0]`, cost `[0.001, 0.002,
    0.002, 0]`, net `[-0.001, 0.008, -0.022, -0.032]`.
  - `test_holiday_carries_position` (Review Focus 1).
  - `test_roll_cost_on_spread` (Review Focus 5): a price-kind asset with cost 0.0025 rolling with `pos` 2 → 3: cost
    `0.0025 * 5`.
  - `test_missing_pnl_counted`: a traded NaN u on a held asset → contributes 0, `n_missing` 1, log says 1; a holiday
    row → `n_missing` 0.
  - `test_positions_aligned_to_panel` (Review Focus 3).
  - `test_backtest_no_look_ahead`: perturb u after a cut → frame up to the cut unchanged.
- [ ] **Steps 2-4:** FAIL → implement → PASS; gate. **Step 5:** Commit `feat(m3): backtest with roll costs`.

### Task 6: Performance

**Files:** Create `src/commodities_quant/performance.py`, `tests/test_performance.py`.

**Interfaces:**
- `PERIODS_PER_YEAR = 252`; `PerformanceStats` frozen with fields `n_days, ann_return, ann_vol, sharpe, sortino,
  max_drawdown, calmar, hit_rate, skew, turnover, cost_drag`; `performance(result: BacktestResult | pd.Series) ->
  PerformanceStats`; `_stats(net, turnover, cost, start, xp) -> dict[str, array]` on `(P, T)` arrays (`start` = first
  row per run), used by `performance` (P = 1) and the sweep.
- Formulas: mean `m`, std `s` (ddof 1); `ann_return = 252 m`; `ann_vol = s sqrt(252)`; `sharpe = m / s sqrt(252)`;
  `sortino = 252 m / (sqrt(mean(min(r, 0)^2)) sqrt(252))`; `max_drawdown = max(peak - cum)` with `cum = cumsum(r)`,
  `peak = max(0, cummax(cum))`; `calmar = ann_return / max_drawdown`; `hit_rate = mean(r > 0)`; `skew` = pandas
  `Series.skew()` (adjusted Fisher-Pearson); `turnover`, `cost_drag` = 252 x mean daily value. A zero denominator → NaN.

- [ ] **Step 1: Tests**
  - `test_hand_numbers`: net `[0.01, -0.02, 0.03, 0.0]` (bare Series) → `ann_return 1.26`, `max_drawdown 0.02`,
    `calmar 63`, `hit_rate 0.5`, `sharpe == 0.005 / np.std(r, ddof=1) * sqrt(252)`, `skew == pd.Series(r).skew()`,
    `turnover` and `cost_drag` NaN.
  - `test_starts_at_first_held_row`: a result whose first 3 rows are flat → `n_days == T - 3`.
  - `test_degenerate_books` (part 2): all-flat result, a 1-day result → NaN fields, logged, no warnings.
  - `test_batched_matches_single`: `_stats` on 5 stacked nets == 5 `performance` calls (1e-12); on GPU when usable.
- [ ] **Steps 2-4:** FAIL → implement → PASS; gate. **Step 5:** Commit `feat(m3): performance statistics`.

### Task 7: Momentum sweep and benchmark

**Files:** Create `src/commodities_quant/sweep.py`, `scripts/bench_sweep.py`, `tests/test_sweep.py`.

**Interfaces:**
- `momentum_sweep(panel, lookbacks, skips=(21,), vol_windows=(60,), target=0.10, costs=None, device=None,
  max_bytes=2**30) -> DataFrame` with columns `lookback, skip, vol_window` + `PerformanceStats` fields, one row per
  valid combination in grid order; `SWEEP_GPU_PAYS: bool` (module constant set from the benchmark; `device=None`
  means `"auto"` if True else `"cpu"`).
- Positions on `xp`: per asset, own-row `rolling_sum`/`rolling_std` for all combinations at once (Task 2 kernels on
  `(P, T_i)`), scattered to `(P, T, N)`, carried with `carry_index`, `n_active` per row, then `_run` and `_stats`.

- [ ] **Step 1: Tests**
  - `test_sweep_matches_pandas_loop`: synthetic 6 assets x 1500 rows, lookbacks (21, 63), skips (0, 5), vol windows
    (20, 60), costs 2 bp → each row equals `performance(backtest(vol_target(ts_sign(momentum(...)), ...)))` within
    1e-9 relative (NaN equal); `device="cpu"`; and `device="gpu"` when `gpu_available()`.
  - `test_sweep_chunking_invariant` (Review Focus 4): `max_bytes=50_000` → same frame.
  - `test_invalid_combinations_skipped`: `skip >= lookback` combos absent, logged; all invalid → empty frame with columns.
- [ ] **Step 2-4:** FAIL → implement → PASS; gate.
- [ ] **Step 5: Benchmark** `uv run python scripts/bench_sweep.py` (N=20, T=5000, P=256, end to end, 1 warm-up, best
  of 3, CPU vs GPU); set `SWEEP_GPU_PAYS`; record the timings in the ledger and `docs/development.md` (Task 10).
- [ ] **Step 6:** Commit `feat(m3): gpu-batched momentum sweep`.

### Task 8: CLI

**Files:** Modify `src/commodities_quant/cli.py`, `config.py` (`Settings.backtest_path(name) ->
data_dir/backtests/<name>.parquet`); tests in `tests/test_cli.py`.

**Interfaces:**
- `backtest SIGNAL ASSET... [--lookback N] [--skip 21] [--target 0.10] [--vol-window 60] [--cost-bps 2.0] [--by month]
  [--min-years 3] [--depth 1] [--config] [--output]`: SIGNAL in `momentum | carry | value | seasonal`; `--lookback`
  default per signal (momentum 252, value 1260, carry 1); an ASSET is a spread name (case-insensitive) or a root;
  roots get `cost_bps * 1e-4`, spreads 0; positions `vol_target(ts_sign(score))`; writes the frame to
  `backtest_path(signal)`; prints the stats one per line and the date span.
- `sweep momentum ASSET... --lookbacks 63,126,252 [--skips 0,21] [--vol-windows 20,60] [--target] [--cost-bps]
  [--device] [--config] [--output]`: prints the table sorted by Sharpe; writes `backtest_path("momentum_sweep")`.
- Exit 2: unknown signal/asset, bad numbers, `skip >= lookback` everywhere; exit 1: no asset with data.

- [ ] **Step 1: Tests**: `test_backtest_command` (two seeded roots in tmp `data_dir` + `crush` legs → exit 0, file
  written, "sharpe" printed), `test_backtest_unknown_signal_and_asset_exit_2`, `test_backtest_no_data_exit_1`,
  `test_sweep_command` (writes, rows = valid combos), `test_backtest_spread_asset`.
- [ ] **Steps 2-4:** FAIL → implement → PASS; gate. **Step 5:** Commit `feat(m3): backtest and sweep commands`.

### Task 9: Notebook 04

**Files:** Create `notebooks/_build/04_signals_and_backtest.py`, `notebooks/04_signals_and_backtest.ipynb`; Makefile
`nb-04`, `notebooks: ... nb-04`.

- [ ] **Step 1:** Sections (What / Why / code / Takeaway): the panel (seed roots ZS, ZM, ZL, CL, HO + crush; holidays
  vs gaps); each signal on the seed with short lookbacks (stated as a demo) and on a seeded synthetic 20-asset,
  20-year panel with planted momentum; positions; backtest with and without costs, roll costs visible; the
  no-look-ahead demonstration; performance; the sweep CPU vs GPU with timings and a heat map; CLI; non-stop behaviour.
  Takeaways state only numbers the cells print.
- [ ] **Step 2:** `make nb-04` → 0 error outputs; `uv run pytest tests/test_notebooks.py -q` PASS.
- [ ] **Step 3:** Commit `feat(m3): signals and backtest notebook`.

### Task 10: Docs and checks

**Files:** `README.md`, `llms.txt`, `llms-full.txt`, `docs/architecture.md` (modules + decisions log: unit-pnl
space, traded mask, roll cost, GPU keep rule), `docs/roadmap.md` (M3 done), `docs/development.md` (benchmark result,
"Adding a signal").

- [ ] **Step 1:** Document every public symbol, the CLI and the decisions.
- [ ] **Step 2:** Wheel in a scratch venv (`commodities-quant backtest --help` works); Python 3.10 suite in a scratch
  `UV_PROJECT_ENVIRONMENT`; `make check` exit 0.
- [ ] **Step 3:** Commit `docs(m3): signals and backtesting`.

"""Generator of notebooks/04_signals_and_backtest.ipynb: signals, positions, backtests and sweeps (M3).

Run from the repo root::

    make nb-04
    uv run --group notebooks --all-extras python notebooks/_build/04_signals_and_backtest.py [--no-exec]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import ROOT, SETUP_CELL, build, code, md  # noqa: E402

CELLS = [
    md("""
    # Signals and backtesting

    Scores (carry, momentum, value, seasonality) become positions, positions become a point-in-time backtest with
    explicit roll costs, and a whole grid of momentum parameters runs at once on the GPU.

    | # | Section | Module(s) |
    |---|---|---|
    | 1 | The asset panel: roots and spreads, holidays vs gaps | `panel` |
    | 2 | Signals on the seed data | `signals` |
    | 3 | A synthetic 20-asset, 20-year book with planted trends | `panel`, `signals` |
    | 4 | Positions: sign, rank, volatility targeting | `signals.positions` |
    | 5 | Backtest: timing, costs, rolls | `backtest` |
    | 6 | No look-ahead | `backtest` |
    | 7 | Performance | `performance` |
    | 8 | The momentum sweep, CPU vs GPU | `sweep` |
    | 9 | The command line | `commodities-quant` |
    | 10 | Non-stop behaviour | everywhere |

    **Everything runs offline.** The seed covers one to two years, too short for 12-month momentum or 5-year value,
    so the seed cells use short lookbacks as a demonstration and the statistics use a seeded synthetic book.
    """),
    code(SETUP_CELL),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. The asset panel

    **What.** `asset_panel(frames)` takes continuous series of roots (`ret`, per unit of notional) and spread series
    (`pnl`, per package in the spread's unit) and aligns them on the union of their dates, with a `traded` mask.

    **Why.** A market holiday (no row: `traded` False) and a data gap (a row without a price: `traded` True, pnl NaN)
    look alike in a plain table but must be handled differently: a position is simply carried over a holiday, while a
    gap is counted and logged.
    """),
    code("""
    import time

    import numpy as np

    from commodities_quant.carry import roll_yield
    from commodities_quant.continuous import continuous_series
    from commodities_quant.instruments import load_instruments
    from commodities_quant.panel import asset_panel
    from commodities_quant.spreads import load_spreads, spread_series
    from commodities_quant.storage import load_history

    SPECS = load_instruments()
    HIST = {r: load_history(DATA / "curves" / f"{r.lower()}_curve_history.parquet") for r in ("ZS", "ZM", "ZL", "CL", "HO")}
    with captured_logs() as logs:
        frames = {r: continuous_series(h, SPECS[r]) for r, h in HIST.items()}
        frames["crush"] = spread_series(HIST, load_spreads()["crush"], depth=4)
        yields = {r: roll_yield(h, SPECS[r]) for r, h in HIST.items()}
    print(f"{len(logs)} log line(s) while building the series (gaps in the seed, see notebooks 02-03)")
    panel = asset_panel(frames)
    pd.DataFrame({"kind": pd.Series(dict(panel.kinds)), "traded rows": panel.traded.sum(),
                  "data gaps": (panel.traded & panel.pnl.isna()).sum(), "rolls": panel.rolled.sum()})
    """),
    md("""
    **Takeaway.** Roots are `return` assets and the crush a `price` asset; each keeps its own calendar inside one panel.
    The seed is uneven: most ZM, ZL and HO rows are gaps (a date with a curve but no usable front-month return), and
    CL has a few weeks only. Those gaps are reported, never filled.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. Signals on the seed data

    **What.** Each signal returns a date x asset score; every window counts the asset's **own** trading rows, and a
    score at `t` uses only data up to `t`.

    - `momentum(panel, lookback, skip)`: sum of unit pnl over the window ending `skip` rows before `t`;
    - `carry_signal(roll_yields, panel, window)`: the annualised roll yield of `carry.roll_yield`;
    - `value(panel, lookback, half_window)`: point-in-time cumulative pnl against its level `lookback` rows ago;
    - `seasonal_signal(panel, by, min_years)`: the mean of the next session's bucket over earlier years.
    """),
    code("""
    from commodities_quant.signals import carry_signal, momentum, seasonal_signal, value

    scores = {
        "momentum 63/5": momentum(panel, 63, 5),
        "carry (raw)": carry_signal(yields, panel),
        "value 120/10": value(panel, 120, 10),
        "seasonal (week, 1 year)": seasonal_signal(panel, by="week", min_years=1),
    }
    pd.DataFrame({name: s.ffill().iloc[-1] for name, s in scores.items()}).round(4)
    """),
    md("""
    **Takeaway.** Where the seed has too few valid returns for a window (ZM, ZL, CL, HO above), the score is NaN rather
    than a guess; the same holds for the crush's carry (a spread has no roll yield). The seasonal score needs a full
    earlier year, which only some series have.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. A synthetic book with planted trends

    **What.** 20 assets x 5000 sessions (about 20 years) of returns whose mean drifts slowly (a persistent trend) plus
    noise, seeded. Asset `A00` trades on its own calendar (every 17th weekday closed).

    **Why.** Momentum should find the planted trends; the seed is too short to show that honestly.
    """),
    code("""
    def synthetic_book(n_assets=20, n_days=5000, seed=7):
        rng = np.random.default_rng(seed)
        days = pd.bdate_range("2005-01-03", periods=n_days)
        out = {}
        for i in range(n_assets):
            drift = np.zeros(n_days)
            for t in range(1, n_days):
                drift[t] = 0.995 * drift[t - 1] + rng.normal(0, 0.00008)
            ret = drift + rng.normal(0, 0.01, n_days)
            keep = np.ones(n_days, dtype=bool)
            if i == 0:
                keep[::17] = False
            out[f"A{i:02d}"] = pd.DataFrame({"base_date": days[keep], "ret": ret[keep],
                                             "rolled": (np.arange(n_days) % 63 == 62)[keep]})
        return asset_panel(out)


    book = synthetic_book()
    print(book.pnl.shape, "| A00 closed on", int((~book.traded["A00"]).sum()), "rows")
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. Positions

    **What.** `ts_sign(score)`; `cs_rank(score, panel)` (ranks mapped to [-1, 1], demeaned; use `risk_adjust` first when
    roots and spreads are mixed); `vol_target(raw, panel, target, window)` scales each asset to `target` annual
    volatility, split equally among the assets active that day.

    **Why.** Equal risk per asset keeps one volatile market from dominating; the split counts an asset whose market
    is closed today, so another exchange's holiday never resizes a position.
    """),
    code("""
    from commodities_quant.signals import cs_rank, risk_adjust, ts_sign, vol_target

    mom = momentum(book, 252, 21)
    pos_ts = vol_target(ts_sign(mom), book, target=0.10, window=60)
    pos_cs = vol_target(cs_rank(risk_adjust(mom, book), book), book, target=0.10, window=60)
    pos_ts.iloc[[300, 2000, 4999], :5].round(3)
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. Backtest: timing, costs, rolls

    **What.** `backtest(positions, panel, costs)`: positions decided at the close of `t` earn `t+1`; costs are per
    unit traded in each asset's pnl unit; on a roll day the asset trades `|pos[t-1]| + |pos[t]|` (close the old
    contract, open the new one).
    """),
    code("""
    from commodities_quant.backtest import backtest

    costs = dict.fromkeys(book.pnl.columns, 2e-4)  # 2 bp of notional per unit traded
    res_free = backtest(pos_ts, book)
    res = backtest(pos_ts, book, costs)
    fig = go.Figure()
    for name, r in (("no costs", res_free), ("2 bp, rolls included", res)):
        fig.add_scatter(x=r.frame["base_date"], y=r.frame["net"].cumsum(), mode="lines", name=name)
    fig.update_layout(title="Synthetic book: time-series momentum 252/21, vol target 10 % per asset",
                      yaxis_title="cumulative net (fraction of capital)")
    show(fig)
    roll_days = book.rolled.any(axis=1).to_numpy()
    print(f"cost: {res.frame['cost'].sum():.4f} of capital over {len(res.frame)} rows; mean daily cost "
          f"{res.frame['cost'][roll_days].mean():.2e} on roll days vs {res.frame['cost'][~roll_days].mean():.2e} otherwise")
    """),
    md("""
    **Takeaway.** Most of the cost is paid on roll days (about 40 times the daily cost of other days above), when
    every position is closed in the old contract and opened in the new one.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. No look-ahead

    **What.** Replace every return after a cut with noise and run again: everything up to the cut must be identical.
    """),
    code("""
    cut = book.pnl.index[3000]
    noisy = book.pnl.copy()
    late = noisy.index > cut
    noisy.loc[late] = np.random.default_rng(1).normal(0, 0.05, noisy.loc[late].shape)
    from commodities_quant.panel import AssetPanel

    other = AssetPanel(noisy.where(book.traded), book.rolled, book.traded, book.kinds)
    again = backtest(vol_target(ts_sign(momentum(other, 252, 21)), other, 0.10, 60), other, costs)
    a = res.frame.set_index("base_date").loc[:cut]
    b = again.frame.set_index("base_date").loc[:cut]
    print("identical up to the cut:", a.equals(b), "| differs after:", not res.frame.equals(again.frame))
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 7. Performance

    **What.** `performance(result)`: annualised return and volatility, Sharpe, Sortino, max drawdown (on the
    cumulative sum: a fully collateralised book), Calmar, hit rate, skew, turnover and cost drag, from the first day a
    position is held.
    """),
    code("""
    from commodities_quant.performance import performance

    pd.DataFrame({"sign, no costs": performance(res_free).__dict__, "sign, 2 bp": performance(res).__dict__,
                  "rank, 2 bp": performance(backtest(pos_cs, book, costs)).__dict__}).round(4)
    """),
    md("""
    **Takeaway.** The realised volatility is below 10 % because the 20 synthetic assets are independent: each holds
    10 %/20 = 0.5 %, and 20 independent 0.5 % books add up to 0.5 % x sqrt(20) = 2.24 %, close to the 2.28 % above.
    The Sharpe ratios are high because the trends were planted; they say nothing about real markets.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 8. The momentum sweep, CPU vs GPU

    **What.** `momentum_sweep(panel, lookbacks, skips, vol_windows, ...)` runs every combination at once on `xp`,
    equal to looping the pandas path within 1e-9. The default device comes from a recorded benchmark
    (`scripts/bench_sweep.py`).
    """),
    code("""
    from commodities_quant import gpu_available
    from commodities_quant.sweep import momentum_sweep

    grid = dict(lookbacks=(21, 42, 63, 126, 189, 252, 378, 504), skips=(0, 5, 21), vol_windows=(20, 60))
    timings = {}
    for device in ("cpu", "gpu") if gpu_available() else ("cpu",):
        momentum_sweep(book, **grid, costs=costs, device=device)  # warm-up
        t0 = time.perf_counter()
        table = momentum_sweep(book, **grid, costs=costs, device=device)
        timings[device] = time.perf_counter() - t0
    print(f"{len(table)} combinations;", ", ".join(f"{d}: {s:.2f} s" for d, s in timings.items()))
    heat = table[table["vol_window"] == 60].pivot(index="skip", columns="lookback", values="sharpe")
    fig = go.Figure(go.Heatmap(z=heat.values, x=[str(c) for c in heat.columns], y=[str(i) for i in heat.index],
                               colorscale="RdBu", zmid=0, colorbar=dict(title="Sharpe")))
    fig.update_layout(title="Net Sharpe by lookback and skip (vol window 60, 2 bp)", xaxis_title="lookback (rows)",
                      yaxis_title="skip (rows)")
    show(fig, height=380)
    table.sort_values("sharpe", ascending=False).head(5).round(3)
    """),
    md("""
    **Takeaway.** The planted trends are slow (a drift with a half-life of about 140 sessions), and lookbacks of 126 to
    252 rows lead the table. Read a sweep as a map of robustness, not as a way to choose the best cell: the best cell
    of a grid is biased upwards.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 9. The command line

    **What.** `commodities-quant backtest SIGNAL ASSET...` builds the panel from the stored histories (roots) and the
    spread tables (spread names), runs vol-targeted sign positions and prints the statistics;
    `commodities-quant sweep momentum ASSET... --lookbacks ...` prints the table sorted by Sharpe.
    """),
    code("""
    import os
    import subprocess


    def cli(*args: str) -> None:
        run = subprocess.run(
            [sys.executable, "-c", "from commodities_quant.cli import main; main()", *args],
            capture_output=True, text=True, cwd=ROOT, env={**os.environ, "NO_COLOR": "1"},
        )
        print(scrub(f"$ commodities-quant {' '.join(args)}   (exit {run.returncode})"))
        print(scrub((run.stdout or run.stderr).strip()))
        print()


    cli("backtest", "momentum", "ZS", "ZM", "ZL", "CL", "HO", "--lookback", "63", "--skip", "5", "--vol-window", "20",
        "--output", str(TMP / "bt.parquet"))
    cli("sweep", "momentum", "ZS", "CL", "--lookbacks", "21,63", "--skips", "0,5", "--vol-windows", "20",
        "--output", str(TMP / "sw.parquet"))
    cli("backtest", "momentum", "QQ")
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 10. Non-stop behaviour

    **What.** A held asset without a price on a day its market traded contributes 0 and is counted in `n_missing`
    (logged); a market holiday is not a gap; NaN positions are flat. Only programming errors raise (an unknown asset
    in the positions, a negative cost, `skip >= lookback`).
    """),
    code("""
    from commodities_quant import ConfigError

    gappy = book.pnl.copy()
    gappy.iloc[4000:4005, 3] = np.nan
    with captured_logs() as logs:
        r = backtest(pos_ts, AssetPanel(gappy, book.rolled, book.traded, book.kinds), costs)
    print("\\n".join(logs))
    print("n_missing total:", int(r.frame["n_missing"].sum()), "| A00 holidays counted as gaps:",
          int(res.frame["n_missing"].sum()))
    for bad in (lambda: backtest(pos_ts.assign(ZZ=1.0), book), lambda: momentum(book, 21, 21)):
        try:
            bad()
        except ConfigError as exc:
            print("ConfigError:", exc)
    """),
    md("""
    **Takeaway.** Gaps are visible and counted, holidays cost nothing, and bad arguments stop before any work.
    """),
]


if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "04_signals_and_backtest.ipynb")

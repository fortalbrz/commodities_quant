"""Generator of notebooks/13_execution.ipynb: liquidity-aware costs, roll execution, limit locks, currency.

Run from the repo root::

    make nb-13
    uv run --group notebooks --all-extras python notebooks/_build/13_execution.py [--no-exec]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import ROOT, SETUP_CELL, build, code, md  # noqa: E402

HELPERS = '''
# --- Helpers: one look for every figure --------------------------------------------------------------------------
import numpy as np
import plotly.subplots as psub

pio.renderers.default = "plotly_mimetype+notebook_connected"
BLUE, ORANGE, GREEN, RED, GREY = COLORS[0], COLORS[1], COLORS[2], "#ec4647", "#8a8f98"
pio.templates["cq"].layout.legend.update(y=-0.25, yanchor="top")
pio.templates["cq"].layout.margin.b = 100
'''

WORLD = '''
# --- A synthetic world with a liquidity cycle: 6 contracts, a roll every 63 rows, thin volume before each roll ----
from commodities_quant.panel import asset_panel

NAMES = ["CL", "HO", "ZS", "ZC", "GC", "HG"]
N, T, ROLL_EVERY = len(NAMES), 2520, 63
DAYS = pd.bdate_range("2012-01-02", periods=T)
ROWS = np.arange(T)
SINCE_ROLL = ROWS % ROLL_EVERY
ROLL_FLAG = SINCE_ROLL == 0


def make_world(seed: int = 13):
    """Returns with a slow drift per asset (so trend signals have something to find) and volume with a roll dip."""
    rng = np.random.default_rng(seed)
    vol = rng.uniform(0.010, 0.020, N)
    drift = np.zeros((T, N))
    for t in range(1, T):
        drift[t] = 0.985 * drift[t - 1] + rng.normal(0, 0.0004 * np.sqrt(1 - 0.985**2) * np.sqrt(252) * 0.5, N)
    ret = rng.normal(size=(T, N)) * vol + 0.3 * drift
    level = rng.uniform(2e4, 2e5, N)
    noise = np.exp(0.25 * rng.normal(size=(T, N)))
    to_roll = (ROLL_EVERY - SINCE_ROLL) % ROLL_EVERY  # rows until the next roll row
    dip = np.where((to_roll <= 3) | (SINCE_ROLL == 0), 0.25, 1.0)[:, None]  # the held contract thins near expiry
    return ret, pd.DataFrame(level * noise * dip, index=DAYS, columns=NAMES)


RET, VOLUME = make_world()
PANEL = asset_panel({
    a: pd.DataFrame({"base_date": DAYS, "ret": RET[:, i], "rolled": ROLL_FLAG}) for i, a in enumerate(NAMES)
})
print(f"{N} contracts, {T} days, a roll every {ROLL_EVERY} rows; volume falls to 25 % in the 3 rows before each roll")
'''

CELLS = [
    md("""
    # Execution realism

    The backtest charges one flat cost per unit traded (2 bp by default; 3 bp below). Real costs depend on the day, on how the
    roll is executed, on days the market is locked at the limit, and, for the B3 contracts, on the currency. This
    notebook adds each effect, offline. The shipped histories hold only `last_price`, so volume, limits and FX are
    supplied as frames or numbers; with none of them given nothing changes.

    | # | Section | Function |
    |---|---|---|
    | 1 | A cost that follows liquidity | `execution_costs` |
    | 2 | Flat against liquidity-aware, by speed of the signal | `backtest(costs=frame)` |
    | 3 | Spreading the roll | `backtest(roll_days=, roll_cost=)` |
    | 4 | Limit-up and limit-down days | `limit_locked`, `lock_positions` |
    | 5 | BRL against USD | `fx_adjust` |
    | 6 | Through the backtest service | `services.backtest_run(roll_days=, limit_pct=, slip_sigma=)` |

    Titles say what the data is: **synthetic, seeded** (generated here, reproducible, planted effects, no trading
    claim) or **seed data** (the curves shipped in `data/`).
    """),
    code(SETUP_CELL),
    code(HELPERS),
    code(WORLD),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. A cost that follows liquidity  *(synthetic, seeded)*

    **Question.** A flat 3 bp cost is an average. What does it look like day by day?

    **Setup.** `execution_costs` returns a cost per unit traded for every date and asset:

    `cost = base * (reference volume / volume) ** alpha + slip_sigma * sigma`

    The first term makes thin days dearer and deep days cheaper (with `alpha = 0.5`, a quarter of the usual volume costs
    twice as much, bounded to between a quarter and four times the base). The reference volume is the expanding median
    of the volume so far, so nothing uses the future. The second term is the shortfall of trading at the close rather
    than at the settlement price, as a share of the trailing daily volatility.
    """),
    code("""
    from commodities_quant.execution import execution_costs

    BASE = {a: 3e-4 for a in NAMES}
    COST_FLAT = execution_costs(PANEL, BASE)
    COST_LIQ = execution_costs(PANEL, BASE, volume=VOLUME, slip_sigma=0.02)
    ratio = (COST_LIQ["CL"] / 2e-4).dropna()
    print(f"RESULT cost_mean_bp {COST_LIQ.stack().mean() * 1e4:.2f}")
    print(f"RESULT cost_max_bp {COST_LIQ.stack().max() * 1e4:.2f}")
    print(f"RESULT cost_roll_ratio {COST_LIQ.loc[ROLL_FLAG].mean().mean() / COST_LIQ.loc[SINCE_ROLL == 30].mean().mean():.2f}")
    COST_LIQ.describe().loc[["mean", "min", "max"]].mul(1e4).round(2)
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.12, specs=[[{}, {"secondary_y": True}]],
                             subplot_titles=("The volume multiplier", "One contract: volume and cost per unit traded"))
    r = np.logspace(-1.5, 1.5, 120)
    for alpha, col in ((0.0, GREY), (0.5, BLUE), (1.0, ORANGE)):
        fig.add_scatter(x=r, y=np.clip(r**alpha, 0.25, 4.0), name=f"alpha = {alpha}", mode="lines",
                        line=dict(color=col, width=3), row=1, col=1)
    fig.add_vline(x=1, line=dict(color="#191919", width=1, dash="dot"), row=1, col=1)
    win = slice(0, 190)
    v, c = VOLUME["CL"].iloc[win], COST_LIQ["CL"].iloc[win] * 1e4
    fig.add_bar(x=v.index, y=v.to_numpy(), name="volume", marker_color="#b9c3d1", showlegend=True, row=1, col=2)
    fig.add_scatter(x=c.index, y=c.to_numpy(), name="cost (bp)", mode="lines", line=dict(color=RED, width=2),
                    row=1, col=2, secondary_y=True)
    fig.update_yaxes(title_text="cost per unit traded (bp)", showgrid=False, row=1, col=2, secondary_y=True)
    fig.update_xaxes(title_text="usual volume / today's volume", type="log", row=1, col=1)
    fig.update_xaxes(title_text="Date", row=1, col=2)
    fig.update_yaxes(title_text="multiplier on the base cost", row=1, col=1)
    fig.update_yaxes(title_text="volume (contracts)", row=1, col=2, secondary_y=False)
    fig.update_layout(title="Cost as a function of liquidity: the base cost is multiplied on thin days, bounded at 4x (synthetic, seeded)")
    show(fig, 480)
    """),
    md("""
    **What to see.** On the left, the multiplier: `alpha = 0` is the flat model, `alpha = 1` is a cost inversely
    proportional to volume, and the clip keeps a day with no volume from costing infinity. On the right, one contract:
    the volume (bars) collapses in the rows before each roll and the cost per unit traded (red line) jumps with it. The
    average cost over the sample is the base plus the slippage term, but the days when the book *must* trade, the roll
    days, are the dear ones (printed above: the cost on a roll row against a mid-cycle row).
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. Flat against liquidity-aware, by speed of the signal  *(synthetic, seeded)*

    **Question.** Does the flat cost flatter some strategies more than others?

    **Setup.** Momentum with lookbacks from a week to a year, each vol-targeted per asset, run twice on the same
    positions: with the flat 3 bp and with the liquidity-aware frame. `backtest` accepts a date x asset cost frame
    wherever it took a number per asset.
    """),
    code("""
    from commodities_quant.backtest import backtest
    from commodities_quant.signals import momentum, ts_sign, vol_target

    rows = []
    for lb in (5, 10, 21, 63, 126, 252):
        pos = vol_target(ts_sign(momentum(PANEL, lb, 0)), PANEL, target=0.10, window=60)
        out = {}
        for label, cost in (("flat", COST_FLAT), ("liquidity-aware", COST_LIQ)):
            fr = backtest(pos, PANEL, cost).frame
            out[label] = fr["net"].mean() / fr["net"].std() * np.sqrt(252)
            out[f"{label} cost"] = fr["cost"].mean() * 252
        out["gross"] = fr["gross"].mean() / fr["gross"].std() * np.sqrt(252)
        out["turnover"] = fr["turnover"].mean() * 252
        rows.append({"lookback": lb, **out})
    SPEED = pd.DataFrame(rows).set_index("lookback")
    SPEED["Sharpe lost"] = SPEED["flat"] - SPEED["liquidity-aware"]
    print(f"RESULT lost_fast {SPEED.loc[5, 'Sharpe lost']:.2f}")
    print(f"RESULT lost_slow {SPEED.loc[252, 'Sharpe lost']:.2f}")
    print(f"RESULT cost_ratio_fast {SPEED.loc[5, 'liquidity-aware cost'] / SPEED.loc[5, 'flat cost']:.2f}")
    SPEED.round(3)
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                             subplot_titles=("Net Sharpe by lookback", "Annual cost (share of capital)"))
    labels = [str(i) for i in SPEED.index]
    fig.add_bar(x=labels, y=SPEED["flat"], name="flat 3 bp", marker_color=GREY, row=1, col=1)
    fig.add_bar(x=labels, y=SPEED["liquidity-aware"], name="liquidity-aware", marker_color=BLUE, row=1, col=1)
    fig.add_bar(x=labels, y=SPEED["flat cost"], name="flat 3 bp", marker_color=GREY, showlegend=False, row=1, col=2)
    fig.add_bar(x=labels, y=SPEED["liquidity-aware cost"], name="liquidity-aware", marker_color=BLUE, showlegend=False, row=1, col=2)
    fig.update_xaxes(title_text="momentum lookback (rows)", row=1, col=1)
    fig.update_xaxes(title_text="momentum lookback (rows)", row=1, col=2)
    fig.update_yaxes(title_text="annualised Sharpe", row=1, col=1)
    fig.update_yaxes(title_text="cost per year", tickformat=".1%", row=1, col=2)
    fig.update_layout(barmode="group", title="Fast signals pay the most for illiquidity: the flat cost flatters them (synthetic, seeded)")
    show(fig, 460)
    """),
    md("""
    **What to see.** Every strategy pays more under the liquidity-aware model, because the slippage term is added to
    every trade, but the fast ones pay the most: the week-lookback strategy pays about twice its flat-cost bill and its
    Sharpe falls by 0.36, the year-lookback one by 0.09 (printed above). The fast strategies trade on the thin days
    too. The best flat-cost strategy (lookback 63) stays the best, but a third of its Sharpe is gone. This is why
    speed should be judged against a realistic cost, not the flat one.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. Spreading the roll  *(synthetic, seeded)*

    **Question.** The roll closes the old contract and opens the next on one day, the day volume is thinnest. What if
    it were spread over several days?

    **Setup.** `backtest(roll_days=n)` executes each roll trade in `n` equal pieces on the roll row and the `n - 1` rows
    after it (causal: nothing is traded before the roll row). Turnover is unchanged; only the cost moves, because the
    cost differs by row. `roll_cost` scales the cost of the roll leg: a calendar spread trades one bid-ask instead of
    two. Here the liquidity returns after the roll, so later pieces are cheaper.
    """),
    code("""
    LONG = vol_target(pd.DataFrame(1.0, index=PANEL.pnl.index, columns=PANEL.pnl.columns), PANEL, target=0.10, window=60)
    rows = []
    for n in range(1, 9):
        for rc in (1.0, 0.5):
            fr = backtest(LONG, PANEL, COST_LIQ, roll_days=n, roll_cost=rc).frame
            rows.append({"roll_days": n, "roll_cost": rc, "cost per year": fr["cost"].mean() * 252,
                         "turnover per year": fr["turnover"].mean() * 252})
    ROLLS = pd.DataFrame(rows)
    one = ROLLS[(ROLLS.roll_days == 1) & (ROLLS.roll_cost == 1.0)]["cost per year"].item()
    best = ROLLS[ROLLS.roll_cost == 1.0]["cost per year"].min()
    spread_cost = ROLLS[(ROLLS.roll_days == 8) & (ROLLS.roll_cost == 0.5)]["cost per year"].item()
    print(f"RESULT roll_cost_one_day {one * 1e4:.1f}")
    print(f"RESULT roll_saving_spread {1 - best / one:.2f}")
    print(f"RESULT roll_saving_spread_and_calendar {1 - spread_cost / one:.2f}")
    print(f"RESULT turnover_same {ROLLS['turnover per year'].nunique() <= 2}")
    ROLLS.pivot(index="roll_days", columns="roll_cost", values="cost per year").mul(1e4).round(1)
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                             subplot_titles=("Annual cost against days to execute the roll", "Where the roll trades land"))
    for rc, col, name in ((1.0, BLUE, "outright legs"), (0.5, GREEN, "calendar spread (half the cost)")):
        d = ROLLS[ROLLS.roll_cost == rc]
        fig.add_scatter(x=d["roll_days"], y=d["cost per year"] * 1e4, name=name, mode="lines+markers",
                        line=dict(color=col, width=3), row=1, col=1)
    for n, col in ((1, RED), (4, BLUE)):
        fr = backtest(LONG, PANEL, COST_LIQ, roll_days=n).frame
        around = fr["turnover"].iloc[ROLL_EVERY * 10 - 3 : ROLL_EVERY * 10 + 8]
        fig.add_bar(x=list(range(-3, 8)), y=around.to_numpy(), name=f"{n} day(s)", marker_color=col, row=1, col=2)
    fig.update_xaxes(title_text="roll_days", row=1, col=1)
    fig.update_xaxes(title_text="rows from the roll row", row=1, col=2)
    fig.update_yaxes(title_text="cost per year (bp of capital)", row=1, col=1)
    fig.update_yaxes(title_text="units traded in the row", row=1, col=2)
    fig.update_layout(barmode="group", title="The roll is dear on the thinnest day: spreading it, and trading it as a spread, cuts the cost (synthetic, seeded)")
    show(fig, 460)
    """),
    md("""
    **What to see.** The roll is a fixed amount of trading that lands on the worst day. Spreading it over four or more
    days moves most of it to the days after the roll, when volume is back (right panel: one bar on the roll row against
    four smaller ones), and the annual cost falls by about a quarter (left, blue); trading the roll as a calendar
    spread halves what is left (green; about half the original bill in all). The totals traded are identical
    (printed). The saving depends on the liquidity profile assumed here, which is a planted pattern; with a flat cost
    there would be nothing to save.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. Limit-up and limit-down days  *(synthetic, seeded)*

    **Question.** A stop-out signal fires after a limit-down day. Can the position actually be closed?

    **Setup.** A market with a 5 % daily limit falls the limit three days running. `limit_locked(panel, limit)` marks
    the rows whose move reached the limit (within 1 %): no order fills there. `lock_positions` keeps the previous
    position on those rows, exactly as on a holiday, so the exit only executes on the first day the market is free.
    """),
    code("""
    from commodities_quant.execution import limit_locked, lock_positions

    rng = np.random.default_rng(4)
    n_days = 120
    idx = pd.bdate_range("2020-01-06", periods=n_days)
    r = rng.normal(0.0005, 0.008, n_days)
    CRASH = 80
    r[CRASH : CRASH + 3] = -0.05  # three limit-down days
    P1 = asset_panel({"CRASH": pd.DataFrame({"base_date": idx, "ret": r})})
    exit_signal = pd.DataFrame({"CRASH": np.where(np.arange(n_days) < CRASH, 1.0, 0.0)}, index=idx)  # flat after day 1
    LOCKED = limit_locked(P1, 0.05)
    free = backtest(exit_signal, P1).frame.set_index("base_date")["net"]
    stuck = backtest(lock_positions(exit_signal, LOCKED), P1).frame.set_index("base_date")["net"]
    eq_free, eq_stuck = (1 + free).cumprod(), (1 + stuck).cumprod()
    print(f"RESULT locked_days {int(LOCKED.sum().sum())}")
    print(f"RESULT final_free {eq_free.iloc[-1] - 1:.3f}")
    print(f"RESULT final_stuck {eq_stuck.iloc[-1] - 1:.3f}")
    """),
    code("""
    fig = go.Figure()
    fig.add_scatter(x=eq_stuck.index, y=eq_stuck.to_numpy(), name="exit blocked on limit days", mode="lines",
                    line=dict(color=RED, width=3))
    fig.add_scatter(x=eq_free.index, y=eq_free.to_numpy(), name="exit fills the day after the signal", mode="lines",
                    line=dict(color=GREEN, width=3))
    lk = LOCKED["CRASH"]
    for d in lk.index[lk]:
        fig.add_vrect(x0=d - pd.Timedelta(hours=12), x1=d + pd.Timedelta(hours=12), fillcolor=GREY, opacity=0.35, line_width=0)
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="equity (start = 1)")
    fig.update_layout(title="A stop that cannot fill: three limit-down days (grey) cost what the exit was meant to save (synthetic, seeded)")
    show(fig, 460)
    """),
    md("""
    **What to see.** The green line assumes the exit fills at the next close, the usual backtest convention. The red
    line is what happens when the market is locked: the first limit-down day cannot be traded, and neither can the
    next two, so the whole fall is taken. A backtest without this rule overstates the value of every stop in a
    trending, gap-prone market. The limit is a number you supply (it differs by contract and can widen after a
    limit day); there is no exchange table in the toolkit.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. BRL against USD  *(synthetic, seeded)*

    **Question.** A contract on B3 is quoted in reais. A fund reporting in dollars earns the local return *and* the
    currency move.

    **Setup.** `fx_adjust(panel, fx, currency)` converts the unit pnl of an asset quoted in another currency: a return
    becomes `(1 + r) * fx_t / fx_(t-1) - 1`, a price-unit pnl becomes `pnl * fx_t`, where `fx` is the price of one unit
    of the local currency in the base currency (USD per BRL). Below, a BRL contract with a steady local gain meets a
    real that weakens and then sells off.
    """),
    code("""
    from commodities_quant.execution import fx_adjust

    rng = np.random.default_rng(6)
    m = 750
    d2 = pd.bdate_range("2019-01-02", periods=m)
    local = rng.normal(0.0006, 0.010, m)
    fx_ret = rng.normal(-0.0002, 0.007, m)
    fx_ret[400:420] -= 0.012  # a currency sell-off
    FX = pd.Series(0.26 * np.cumprod(1 + fx_ret), index=d2)  # USD per BRL
    P2 = asset_panel({"BRL_CONTRACT": pd.DataFrame({"base_date": d2, "ret": local})})
    USD = fx_adjust(P2, {"BRL": FX}, {"BRL_CONTRACT": "BRL"})
    cum_local = (1 + P2.pnl["BRL_CONTRACT"].fillna(0)).cumprod()
    cum_usd = (1 + USD.pnl["BRL_CONTRACT"].fillna(0)).cumprod()
    print(f"RESULT brl_return {cum_local.iloc[-1] - 1:.3f}")
    print(f"RESULT usd_return {cum_usd.iloc[-1] - 1:.3f}")
    print(f"RESULT fx_drag {(FX.iloc[-1] / FX.iloc[0]) - 1:.3f}")
    """),
    code("""
    fig = psub.make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, row_heights=[0.65, 0.35],
                             subplot_titles=("Cumulative return of the contract", "USD per BRL"))
    fig.add_scatter(x=cum_local.index, y=cum_local.to_numpy(), name="in BRL", mode="lines", line=dict(color=GREEN, width=3), row=1, col=1)
    fig.add_scatter(x=cum_usd.index, y=cum_usd.to_numpy(), name="in USD", mode="lines", line=dict(color=BLUE, width=3), row=1, col=1)
    fig.add_scatter(x=FX.index, y=FX.to_numpy(), name="USD per BRL", mode="lines", line=dict(color=ORANGE, width=2), row=2, col=1)
    fig.update_yaxes(title_text="growth of 1", row=1, col=1)
    fig.update_yaxes(title_text="USD per BRL", row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_layout(title="The same contract in two currencies: a real that weakens takes the gain away (synthetic, seeded)")
    show(fig, 560)
    """),
    md("""
    **What to see.** The green line, the contract in reais, rises steadily. The blue line, the same position seen in
    dollars, gives back the gain: the real weakens through the sample and sells off sharply in the middle (lower
    panel). A signal tested on the local series says nothing about this; the conversion makes the currency a
    visible part of the result. Hedging the currency is not modelled.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. Through the backtest service  *(seed data)*

    The same options are arguments of `services.backtest_run`, the `backtest` command and `POST /v1/backtest`:

    ```bash
    commodities-quant backtest momentum ZS ZM ZL CL HO RB --roll-days 3 --roll-cost 0.5 --limit-pct 0.07 --slip-sigma 0.1
    ```

    Volume, quoted spreads and FX are data, so they stay library-only. The seed holds about a year of prices, so this
    is a smoke test of the plumbing, not a result.
    """),
    code("""
    from commodities_quant import services
    from commodities_quant.config import load_settings

    settings = load_settings()
    ROOTS = ["ZS", "ZM", "ZL", "CL", "HO", "RB"]
    runs = {}
    for label, kw in {"flat 2 bp": {}, "slip 0.1 sigma": {"slip_sigma": 0.1}, "roll over 3 days": {"roll_days": 3},
                      "roll as spread": {"roll_cost": 0.5}, "7 % limit": {"limit_pct": 0.07}}.items():
        run = services.backtest_run(settings, "momentum", ROOTS, lookback=42, vol_window=20, **kw)
        fr = run.result.frame
        runs[label] = {"days": len(fr), "cost per year": fr["cost"].mean() * 252, "net Sharpe": run.stats.sharpe,
                       "turnover": fr["turnover"].mean() * 252}
    SEED = pd.DataFrame(runs).T
    print(f"{len(SEED)} variants produced a result")
    print(f"RESULT seed_slip_costlier {SEED.loc['slip 0.1 sigma', 'cost per year'] > SEED.loc['flat 2 bp', 'cost per year']}")
    SEED.round(4)
    """),
    code("""
    fig = go.Figure(go.Bar(x=SEED.index, y=SEED["cost per year"] * 1e4, marker_color=[GREY if i == "flat 2 bp" else BLUE for i in SEED.index],
                           text=[f"{v * 1e4:.0f}" for v in SEED["cost per year"]], textposition="outside"))
    fig.update_xaxes(title_text="execution option")
    fig.update_yaxes(title_text="cost per year (bp of capital)")
    fig.update_layout(title="Six roots, momentum: annual cost by execution option (seed data, about a year)")
    show(fig, 420)
    """),
    md("""
    **What to see.** Slippage raises the cost; trading the roll as a spread lowers it. Spreading the roll over three
    days barely moves a flat-cost backtest (the total traded is the same), and the limit rule changes little because
    the seed has no limit-sized moves at 7 %. Each option is one argument away.
    """),
]

if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "13_execution.ipynb")

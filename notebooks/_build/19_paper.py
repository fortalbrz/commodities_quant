"""Generator of notebooks/19_paper.ipynb: the paper account against the backtest, its limits and its stop.

Run from the repo root::

    make nb-19
    uv run --group notebooks --all-extras python notebooks/_build/19_paper.py [--no-exec]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import ROOT, SETUP_CELL, build, code, md  # noqa: E402

HELPERS = '''
# --- Helpers: one look for every figure --------------------------------------------------------------------------
import datetime as dt
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from commodities_quant import services
from commodities_quant.backtest import backtest
from commodities_quant.config import load_settings
from commodities_quant.paper import Market, PaperRules, PaperState, simulate
from commodities_quant.panel import asset_panel

pio.renderers.default = "plotly_mimetype+notebook_connected"
BLUE, ORANGE, GREEN, RED, GREY = COLORS[0], COLORS[1], COLORS[2], "#ec4647", "#8a8f98"
pio.templates["cq"].layout.legend.update(y=-0.25, yanchor="top")
pio.templates["cq"].layout.margin.b = 100
settings = load_settings()
CAPITAL = 1_000_000.0
FREE = dict(cost_bps=0.0, slip_bps=0.0)
OPEN = dict(max_gross=1e6, max_product=1e6, max_drawdown=1.0)


def follow(markets, targets, **rules):
    """Run an account over every day of the targets."""
    money = PaperRules(**{"capital": CAPITAL, **rules})
    return simulate(PaperState(CAPITAL, CAPITAL), targets.index, markets, targets, money)
'''

CELLS = [
    md("""
    # A paper account next to its backtest

    A backtest answers "was the idea good?". A paper account answers "what would I hold tonight?": whole contracts, orders
    filled the next day, costs, limits and a stop. No order leaves the computer.

    | # | Section | Function |
    |---|---|---|
    | 1 | Without frictions both agree | `simulate`, `backtest` |
    | 2 | What each friction costs | `PaperRules` |
    | 3 | Limits and the drawdown stop | `PaperRules`, `services.paper_resume` |
    | 4 | An account on the shipped soybean curve | `services.paper_init`, `paper_run`, `paper_status` |

    Titles say what the data is: **synthetic, seeded** or **seed data**.
    """),
    code(SETUP_CELL),
    code(HELPERS),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. Without frictions both agree  *(synthetic, seeded)*

    **Question.** Is the simulator the same calculation as the backtest when nothing gets in the way?

    **Setup.** Two products with random prices, a signal that follows the last month, fractional contracts, no cost, no
    limit, and orders filled at the settlement that produced them. The daily returns must then be equal.
    """),
    code("""
    rng = np.random.default_rng(19)
    N = 750
    DAYS = pd.bdate_range("2023-01-02", periods=N, name="base_date")
    drift = 0.0012 * np.sign(np.sin(np.arange(N) / 40.0))[:, None] * np.array([1.0, -1.0])
    PRICE = pd.DataFrame(100 * np.exp(np.cumsum(drift + rng.normal(0, 0.012, (N, 2)), axis=0)), index=DAYS, columns=["AA", "BB"])
    RETURNS = PRICE.pct_change()
    PANEL = asset_panel({r: pd.DataFrame({"base_date": DAYS, "ret": RETURNS[r].to_numpy(), "rolled": False}) for r in PRICE})
    MARKETS = {r: Market(PRICE[[r]].set_axis([f"{r}Z26"], axis=1), [f"{r}Z26"] * N, 500.0) for r in PRICE}
    SIGNAL = 0.7 * np.sign(PRICE.pct_change(21))
    BACK = backtest(SIGNAL, PANEL).frame.set_index("base_date")["net"]
    IDEAL = follow(MARKETS, SIGNAL, fill="close", fractional=True, **FREE, **OPEN)
    curve = IDEAL.equity.set_index("base_date")["equity"]
    daily = curve / curve.shift(1).fillna(CAPITAL) - 1
    print(f"RESULT largest_daily_difference {(daily - BACK).abs().max():.2e}")
    fig = go.Figure()
    fig.add_scatter(x=DAYS, y=CAPITAL * (1 + BACK).cumprod() / 1e6, name="backtest", line=dict(color=GREY, width=6))
    fig.add_scatter(x=DAYS, y=curve / 1e6, name="paper account, no frictions", line=dict(color=BLUE, width=2))
    fig.update_layout(title="Without frictions the account is the backtest (synthetic, seeded)",
                      xaxis_title="date", yaxis_title="equity, US$ million")
    show(fig, 440)
    """),
    md("""
    The two lines are one. Every difference in the next section therefore comes from a friction that was switched on, not
    from another way of counting.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. What each friction costs  *(synthetic, seeded)*

    **Question.** How much of the result survives when orders are filled like a person could fill them?

    **Setup.** The same signal on 40 price paths, adding one friction at a time: the fill on the next day, then whole
    contracts, then 2 bp of cost and 1 bp of slippage. One path would mostly show luck, so each box holds the difference to
    the account without frictions on the same path.
    """),
    code("""
    STEPS = {
        "next-day fill": dict(fill="next", fractional=True, **FREE),
        "+ whole contracts": dict(fill="next", **FREE),
        "+ costs": dict(fill="next"),
    }
    PATHS = 40
    LOST = {name: [] for name in STEPS}
    for _ in range(PATHS):
        price = pd.DataFrame(100 * np.exp(np.cumsum(drift + rng.normal(0, 0.012, (N, 2)), axis=0)), index=DAYS, columns=["AA", "BB"])
        markets = {r: Market(price[[r]].set_axis([f"{r}Z26"], axis=1), [f"{r}Z26"] * N, 500.0) for r in price}
        signal = 0.7 * np.sign(price.pct_change(21))
        best = follow(markets, signal, fill="close", fractional=True, **FREE, **OPEN).state.equity
        for name, rules in STEPS.items():
            LOST[name].append(100 * (follow(markets, signal, **rules, **OPEN).state.equity / best - 1))
    LOST = pd.DataFrame(LOST)
    MEAN, ERROR = LOST.mean(), LOST.std() / PATHS**0.5
    COSTS = LOST["+ costs"] - LOST["+ whole contracts"]
    for name in STEPS:
        key = name.replace("+ ", "").replace(" ", "_").replace("-", "_")
        print(f"RESULT mean_{key} {MEAN[name]:.2f} +- {ERROR[name]:.2f}")
    print(f"RESULT costs_alone {COSTS.mean():.2f} +- {COSTS.std() / PATHS**0.5:.2f}")
    fig = go.Figure()
    for name, color in zip(STEPS, [BLUE, ORANGE, RED]):
        fig.add_box(y=LOST[name], name=name, marker_color=color, boxpoints="all", jitter=0.4)
    fig.add_hline(y=0, line_dash="dot", line_color=GREY)
    fig.update_layout(title="Three years with frictions against none, 40 paths (synthetic, seeded)", showlegend=False,
                      xaxis_title="frictions, added from left to right", yaxis_title="final equity against no frictions, %")
    show(fig, 440)
    """),
    md("""
    **What to see.** Filling a day later moves a path by some 17 % either way (one standard deviation), but not in one
    direction: the average is about one percent, less than its own error. Only the costs are certain, about 6 % of the equity in three years, because
    this signal turns over often. Whole contracts add nothing visible: a contract is about 5 % of the capital here. With a
    small account they matter most.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. Limits and the drawdown stop  *(synthetic, seeded)*

    **Question.** What happens when the signal asks for too much, and when it loses?

    **Setup.** A signal that always asks for three times the capital in each product, in a market that falls. The account
    allows 40 % per product, 2 times in all, and stops adding risk after a fall of 20 % from the peak.
    """),
    code("""
    rng = np.random.default_rng(3)
    fall = np.concatenate([np.full(120, 0.001), np.full(200, -0.004), np.full(180, 0.001)])
    M = len(fall)
    DATES = DAYS[:M]
    DOWN = pd.DataFrame({r: 100 * np.exp(np.cumsum(fall + rng.normal(0, 0.008, M))) for r in ("AA", "BB", "CC")}, index=DATES)
    THREE = {r: Market(DOWN[[r]].set_axis([f"{r}Z26"], axis=1), [f"{r}Z26"] * M, 50.0) for r in DOWN}
    GREEDY = pd.DataFrame(3.0, index=DATES, columns=list(DOWN))
    STOPPED = follow(THREE, GREEDY)
    EVER = follow(THREE, GREEDY, max_drawdown=1.0)
    eq = STOPPED.equity.set_index("base_date")
    held = STOPPED.positions.pivot(index="base_date", columns="root", values="quantity").reindex(DATES).fillna(0)
    first = eq.index[eq["halted"]][0]
    after = STOPPED.orders[STOPPED.orders["decided"] >= first]
    print(f"RESULT largest_gross {(eq['gross'] / eq['equity']).max():.3f}")
    print(f"RESULT largest_buy_after_stop {after['quantity'].clip(lower=0).sum():.0f}")
    print(f"RESULT fall_when_stopped {eq.loc[first, 'drawdown']:.3f}")
    print(f"RESULT largest_fall {eq['drawdown'].max():.3f}")
    print(f"RESULT largest_fall_without_stop {EVER.equity['drawdown'].max():.3f}")
    fig = go.Figure()
    fig.add_scatter(x=DATES, y=100 * eq["drawdown"], name="with the stop", line=dict(color=BLUE))
    fig.add_scatter(x=DATES, y=100 * EVER.equity["drawdown"].to_numpy(), name="without a stop", line=dict(color=RED))
    fig.add_hline(y=20, line_dash="dot", line_color=GREY)
    fig.update_layout(title="Fall from the peak, with and without the stop (synthetic, seeded)",
                      xaxis_title="date", yaxis_title="fall from the peak, %")
    show(fig, 440)
    """),
    code("""
    fig = go.Figure()
    for root, color in zip(held, [BLUE, ORANGE, GREEN]):
        fig.add_scatter(x=DATES, y=held[root], name=root, line=dict(color=color, shape="hv"))
    fig.add_vline(x=first.timestamp() * 1000, line_dash="dot", line_color=RED)
    fig.update_layout(title="Contracts held; after the dotted line none is added (synthetic, seeded)",
                      xaxis_title="date", yaxis_title="contracts")
    show(fig, 440)
    """),
    md("""
    **The stop is not a floor.** It forbids new risk; it does not sell what the signal still wants to hold. Here it changes
    almost nothing: the account falls 59 % with it and 59 % without it. To leave the market the signal has to change, or you
    close the account. `paper resume` lifts the stop and starts counting the fall again from today's equity.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. An account on the shipped soybean curve  *(seed data)*

    **Question.** What does the daily routine look like?

    **Setup.** `init` freezes the signal, the products and every parameter. `run` adds the stored days that the account has
    not seen: once a day, or once after a week, with the same result. The account lives in a temporary folder here; normally
    it is in `data/paper/<name>/`, which git ignores.

    ```bash
    commodities-quant paper init beans momentum ZS --lookback 126 --start 2025-01-02
    commodities-quant fetch ZS && commodities-quant paper run beans
    commodities-quant paper orders beans
    ```
    """),
    code("""
    with captured_logs(), tempfile.TemporaryDirectory() as folder:
        store = replace(settings, data_dir=Path(folder))
        curve_file = store.history_path("ZS")
        curve_file.parent.mkdir(parents=True)
        curve_file.write_bytes(settings.history_path("ZS").read_bytes())
        services.paper_init(store, "beans", "momentum", ["ZS"], dt.date(2025, 1, 2), {"lookback": 126})
        services.paper_run(store, "beans", end=dt.date(2026, 6, 30))
        second = services.paper_run(store, "beans")
        third = services.paper_run(store, "beans")
        STATUS = services.paper_status(store, "beans")
    fills = STATUS.ledgers["fills"]
    equity = STATUS.ledgers["equity"].set_index("base_date")
    print(f"RESULT days_added_the_second_time {second.days}")
    print(f"RESULT days_added_the_third_time {third.days}")
    print(f"RESULT largest_gross_seed {(equity['gross'] / equity['equity']).max():.3f}")
    print(f"RESULT whole_contracts {bool((fills['quantity'] % 1 == 0).all())}")
    display(fills.tail(6))
    fig = go.Figure()
    fig.add_scatter(x=equity.index, y=equity["equity"] / 1e6, name="equity", line=dict(color=BLUE))
    fig.update_layout(title="A paper account on soybeans, momentum of 126 days (seed data)",
                      xaxis_title="date", yaxis_title="equity, US$ million")
    show(fig, 440)
    """),
    md("""
    The third call adds nothing: every day is counted once. The position of a single product stays near 40 % of the equity
    or below, the limit per product; it can pass it for a day when the price moves before the next order. The curve is
    short and has one product. It shows the routine, not that the signal makes money.
    """),
]

if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "19_paper.ipynb")

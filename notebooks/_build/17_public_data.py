"""Generator of notebooks/17_public_data.ipynb: free public data kept point in time (CFTC positioning).

Run from the repo root::

    make nb-17
    uv run --group notebooks --all-extras python notebooks/_build/17_public_data.py [--no-exec]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import ROOT, SETUP_CELL, build, code, md  # noqa: E402

HELPERS = """
# --- Helpers: one look for every figure --------------------------------------------------------------------------
from dataclasses import replace

import numpy as np

from commodities_quant import services
from commodities_quant.config import load_settings
from commodities_quant.exogenous import cot_pressure, cot_signal
from commodities_quant.panel import asset_panel
from commodities_quant.public_data import cot_release_dates

pio.renderers.default = "plotly_mimetype+notebook_connected"
BLUE, ORANGE, GREEN, RED, GREY = COLORS[0], COLORS[1], COLORS[2], "#ec4647", "#8a8f98"
pio.templates["cq"].layout.legend.update(y=-0.25, yanchor="top")
pio.templates["cq"].layout.margin.b = 100
settings = load_settings()
"""

CELLS = [
    md("""
    # Public data, point in time

    `commodities-quant fetch-data` downloads free public data and keeps every value with the first day it could be used.
    This notebook runs offline on the small extract in `data/exogenous/`, so its numbers can be reproduced; run
    `commodities-quant fetch-data cot` to bring it up to date.

    | # | Section | Function |
    |---|---|---|
    | 1 | Who is long and who is short | `services.cot_frame`, `cot_pressure` |
    | 2 | When a report becomes known | `cot_release_dates` |
    | 3 | What a shutdown does to the signal | `cot_signal` |
    | 4 | The two signals on stored curves | `services.backtest_run`, `flip` |

    Titles say what the data is: **seed data** (the extract and the curves shipped in `data/`) or **synthetic, seeded**.
    """),
    code(SETUP_CELL),
    code(HELPERS),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. Who is long and who is short  *(seed data)*

    **Question.** How are soybean producers and money managers positioned?

    **Setup.** The Commitments of Traders report gives long and short futures positions by type of trader. **Hedging
    pressure** is producers and merchants, long minus short, over open interest; **speculative pressure** is the same for
    managed money. Products are matched by the CFTC contract code in `instruments.toml`, never by name.

    The CFTC first published this disaggregated report on 4 September 2009, for 22 major markets (the others followed on
    4 December), and computed the earlier weeks afterwards, so nobody could trade on the values before that date.
    """),
    code("""
    COT = services.cot_frame(settings)
    ZS = settings.instruments["ZS"].cftc
    P = cot_pressure(COT, ZS).set_index("report_date")
    print(f"{len(COT)} rows, {COT['code'].nunique()} markets, {COT['report_date'].min().date()} to {COT['report_date'].max().date()}")
    print(f"RESULT markets {COT['code'].nunique()}")
    print(f"RESULT reports {len(P)}")
    print(f"RESULT producers_net_short_share {(P['hedging'] < 0).mean():.2f}")
    print(f"RESULT correlation {P['hedging'].corr(P['speculative']):.2f}")
    fig = go.Figure()
    fig.add_scatter(x=P.index, y=P["hedging"], mode="lines", line=dict(color=BLUE, width=2), name="producers and merchants")
    fig.add_scatter(x=P.index, y=P["speculative"], mode="lines", line=dict(color=ORANGE, width=2), name="managed money")
    fig.add_hline(y=0, line=dict(color=GREY, width=1))
    fig.add_vline(x=pd.Timestamp("2009-09-04").timestamp() * 1000, line=dict(color=RED, width=2, dash="dash"),
                  annotation_text="first published")
    fig.update_xaxes(title_text="Report date")
    fig.update_yaxes(title_text="net position / open interest", tickformat=".0%")
    fig.update_layout(title="Soybeans: producers sell what money managers buy (seed data, CFTC)")
    show(fig, 460)
    """),
    md("""
    **What to see.** The two lines mirror each other: the printed correlation is strongly negative. The two signals
    therefore carry nearly the same information with opposite signs; using both is not diversification.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. When a report becomes known  *(seed data)*

    **Question.** How long after the report date can a backtest use the numbers?

    **Setup.** Until 8 December 2026 the report described Tuesday and came out on Friday at 15:30 Eastern. Since 14
    December 2026 there are two a week: Monday's positions on Wednesday and Wednesday's on Friday. Holidays move the
    release, and government shutdowns (2013, 2018-19, 2025) and an incident at a data processor (2023) delayed it for
    weeks. `cot_release_dates` holds the rule and the announced exceptions. A value counts from the day **after** the
    release, because 15:30 is after the settlement of most products.
    """),
    code("""
    lag = (COT[COT["code"] == ZS].set_index("report_date")["release_date"] - P.index).dt.days
    late = lag[lag > 8]
    print(f"usable after {lag.median():.0f} days as a rule; {len(late)} reports took more than 8, the worst {lag.max()}")
    print(f"RESULT median_lag {lag.median():.0f}")
    print(f"RESULT late_reports {len(late)}")
    print(f"RESULT worst_lag {lag.max()}")
    fig = go.Figure()
    fig.add_scatter(x=lag.index, y=lag, mode="markers", marker=dict(color=BLUE, size=5), name="reports")
    fig.add_scatter(x=late.index, y=late, mode="markers", marker=dict(color=RED, size=8), name="more than 8 days")
    fig.update_xaxes(title_text="Report date")
    fig.update_yaxes(title_text="calendar days until usable", rangemode="tozero")
    fig.update_layout(title="A fixed lag of four days is wrong exactly when the news stops (seed data, CFTC)")
    show(fig, 420)
    """),
    md("""
    **What to see.** Almost every report is usable four days after its date. The red points are the exceptions. A
    backtest with a fixed lag reads those reports weeks before anyone had them.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. What a shutdown does to the signal  *(seed data)*

    **Question.** What did a trader see in October and November 2025?

    **Setup.** `cot_signal` ranks each pressure among the last 156 weeks and centres it to [-1, 1]. It keeps a value for
    at most 21 days, then the score is missing and the asset leaves the book. The naive line uses the same data with a
    fixed four-day lag.
    """),
    code("""
    DAYS = pd.bdate_range("2025-08-01", "2026-02-27")
    FLAT = asset_panel({"ZS": pd.DataFrame({"base_date": DAYS, "ret": 0.0})})
    KNOWN = cot_signal(COT, FLAT, {"ZS": ZS})["ZS"]
    NAIVE = cot_signal(COT.drop(columns="release_date"), FLAT, {"ZS": ZS})["ZS"]
    print(f"RESULT days_without_signal {KNOWN.isna().sum()}")
    print(f"RESULT naive_days_without_signal {NAIVE.isna().sum()}")
    fig = go.Figure()
    fig.add_scatter(x=NAIVE.index, y=NAIVE, mode="lines", line=dict(color=RED, width=2, dash="dot", shape="hv"),
                    name="fixed four-day lag (look-ahead)")
    fig.add_scatter(x=KNOWN.index, y=KNOWN, mode="lines", line=dict(color=BLUE, width=3, shape="hv"),
                    name="what was known that day")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="hedging score", range=[-1.05, 1.05])
    fig.update_layout(title="During the 2025 shutdown the honest signal goes silent (seed data, CFTC)")
    show(fig, 440)
    """),
    md("""
    **What to see.** The blue line stops when the last report before the shutdown is 21 days old and comes back late,
    catching up in quick steps. The red line never stops: it trades on reports that did not exist yet.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. The two signals on stored curves  *(seed data)*

    **Question.** How do the signals run in the backtest, and which sign is right?

    **Setup.** `commodities-quant backtest hedging ZS ZM ZL CL HO RB` ranks the pressure and holds its sign, scaled to a
    volatility target. The literature disagrees on the direction, so `--flip` trades the opposite one. Costs are 2 basis
    points of notional per unit traded, paid either way.
    """),
    code("""
    ROOTS = ["ZS", "ZM", "ZL", "CL", "HO", "RB"]
    RUNS = {}
    with captured_logs():
        for name in ("hedging", "speculative"):
            for flip in (False, True):
                RUNS[f"{name}{', flipped' if flip else ''}"] = services.backtest_run(settings, name, ROOTS, flip=flip)
    TABLE = pd.DataFrame({k: {"Sharpe": r.stats.sharpe, "days": len(r.result.frame)} for k, r in RUNS.items()}).T
    print(f"RESULT backtest_days {int(TABLE['days'].max())}")
    base, flipped = RUNS["hedging"].result.frame, RUNS["hedging, flipped"].result.frame
    print(f"RESULT gross_mirror {np.abs(base['gross'] + flipped['gross']).max():.1e}")
    display(TABLE.round(2))
    fig = go.Figure()
    for (name, run), colour in zip(RUNS.items(), (BLUE, "#9cc3f0", ORANGE, "#f9c3a4"), strict=True):
        net = run.result.frame["net"].cumsum()
        fig.add_scatter(x=net.index, y=net, mode="lines", line=dict(color=colour, width=2), name=name)
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="cumulative net return", tickformat=".0%")
    fig.update_layout(title="Two years of curves cannot choose a sign (seed data)")
    show(fig, 460)
    """),
    md("""
    **What to see.** Before costs, each flipped line is the exact mirror of its original. The shipped curves cover about two
    years, far too little to choose a sign: picking the better line here would be selection on noise. With a longer
    history, test both signs through `commodities_quant.validation`, which charges for the number of tries.
    """),
]

if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "17_public_data.ipynb")

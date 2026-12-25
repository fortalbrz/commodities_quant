"""Generator of notebooks/17_public_data.ipynb: free public data kept point in time (CFTC positioning, weather, ENSO, EIA stocks).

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
    `commodities-quant fetch-data cot` (or `weather`, `enso`) to bring it up to date.

    | # | Section | Function |
    |---|---|---|
    | 1 | Who is long and who is short | `services.cot_frame`, `cot_pressure` |
    | 2 | When a report becomes known | `cot_release_dates` |
    | 3 | What a shutdown does to the signal | `cot_signal` |
    | 4 | The two signals on stored curves | `services.backtest_run`, `flip` |
    | 5 | Rain where Brazilian soybeans grow | `services.weather_run` |
    | 6 | El Nino, when it was known | `services.enso_frame` |
    | 7 | Oil and gas stocks against the season | `services.inventory_run` |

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

    **Setup.** `commodities-quant backtest hedging ZS` ranks the pressure and holds its sign, scaled to a
    volatility target. The literature disagrees on the direction, so `--flip` trades the opposite one. Costs are 2 basis
    points of notional per unit traded, paid either way. Only soybeans have enough returns in the shipped data to size a
    position; the other roots would stay flat.
    """),
    code("""
    ROOTS = ["ZS"]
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
        daily = run.result.frame
        fig.add_scatter(x=daily["base_date"], y=daily["net"].cumsum(), mode="lines", line=dict(color=colour, width=2), name=name)
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="cumulative net return", tickformat=".0%")
    fig.update_layout(title="Two years of curves cannot choose a sign (seed data)")
    show(fig, 460)
    """),
    md("""
    **What to see.** Before costs, each flipped line is the exact mirror of its original. The shipped curve covers about two
    years, far too little to choose a sign: picking the better line here would be selection on noise. With a longer
    history, test both signs through `commodities_quant.validation`, which charges for the number of tries.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. Rain where Brazilian soybeans grow  *(seed data)*

    **Question.** Is the current season wet or dry for the time of year?

    **Setup.** NASA POWER gives daily temperature and rain for any place, free and without a key. The group `br_soy`
    averages four places from Mato Grosso to Rio Grande do Sul; groups are data in `weather.toml` and can be changed in
    `config.toml`. The anomaly is the rain of the last 30 days minus the mean of the same 30 days in the ten years before.
    A day is usable three days later. NASA improves its first estimate some months afterwards, so the older history is
    today's version of the past, not what was visible then; from the first download on, both versions are kept.
    """),
    code("""
    SOY = services.weather_run(settings, "br_soy", window=30, years=10)
    rain = SOY.frame["rain_anomaly"].loc["2019-01-01":]
    print(f"RESULT places {len(SOY.group.points)}")
    print(f"RESULT first_day {SOY.frame.index[0].date()}")
    print(f"RESULT driest {rain.min():.0f}")
    print(f"RESULT driest_day {rain.idxmin().date()}")
    print(f"RESULT wettest {rain.max():.0f}")
    fig = go.Figure()
    fig.add_scatter(x=rain.index, y=rain.clip(lower=0), mode="lines", line=dict(width=0), fill="tozeroy",
                    fillcolor="rgba(37,125,224,0.6)", name="wetter than the ten years before")
    fig.add_scatter(x=rain.index, y=rain.clip(upper=0), mode="lines", line=dict(width=0), fill="tozeroy",
                    fillcolor="rgba(244,114,48,0.7)", name="drier")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="30-day rain anomaly (mm)")
    fig.update_layout(title="Brazilian soybean belt: rain against the ten years before (seed data, NASA POWER)")
    show(fig, 440)
    """),
    md("""
    **What to see.** Orange spells between October and February fall in the growing season and are the ones that matter
    for the crop; the same deficit in July is in the dry season. An average of four places hides regional droughts: list
    more places, or one group per state, to see them.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. El Nino, when it was known  *(seed data)*

    **Question.** From which day could a trader call an El Nino or a La Nina?

    **Setup.** NOAA's Oceanic Nino Index is a three-month mean, published early in the month after the season. An episode
    needs five seasons in a row beyond 0.5 degrees. The regime below changes on the day it was **known**, not when the
    episode is dated back to. NOAA recomputes the history when it moves the 30-year base period, so old values are
    today's version.
    """),
    code("""
    ENSO = services.enso_frame(settings)
    recent = ENSO[ENSO["season_end"] >= "1995-01-01"]
    start = (ENSO["regime"] != 0) & (ENSO["regime"].shift(fill_value=0) != ENSO["regime"])
    print(f"RESULT seasons {len(ENSO)}")
    print(f"RESULT latest_oni {ENSO['oni'].iloc[-1]:.2f}")
    print(f"RESULT episodes_since_1995 {int(start[recent.index].sum())}")
    fig = go.Figure()
    fig.add_bar(x=recent["available"], y=recent["regime"].clip(lower=0) * 3, marker_color="rgba(236,70,71,0.25)",
                name="El Nino confirmed", width=32 * 86400000)
    fig.add_bar(x=recent["available"], y=recent["regime"].clip(upper=0) * 3, marker_color="rgba(37,125,224,0.25)",
                name="La Nina confirmed", width=32 * 86400000)
    fig.add_scatter(x=recent["available"], y=recent["oni"], mode="lines", line=dict(color="#191919", width=2), name="index")
    fig.update_xaxes(title_text="Day the value was usable")
    fig.update_yaxes(title_text="Oceanic Nino Index (degrees C)", range=[-3, 3])
    fig.update_layout(title="An episode is confirmed months after it starts (seed data, NOAA)", barmode="relative", bargap=0)
    show(fig, 440)
    """),
    md("""
    **What to see.** The shaded spells begin well after the line crosses half a degree. The seasons overlap, one starting each
    month, so the fifth comes four months after the first. NOAA dates an episode from its first season: a backtest that
    uses that list knows about each episode at least four months too early.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 7. Oil and gas stocks against the season  *(synthetic, seeded)*

    **Question.** Are stocks low, once the season is taken out?

    **Setup.** `fetch-data eia` needs a free key in `EIA_API_KEY` (steps in `sdk_quick_start.md`, chapter 16), so this
    section does not download: it feeds invented numbers, in the format EIA documents, through the same code. The planted
    fact: gas stocks follow a yearly cycle and lose 300 bcf from July 2026 on. `inventory_run` compares each week with the same
    week of the five years before. The backtest signal `inventory` is minus that distance as a share of the mean: low stocks
    are positive.
    """),
    code("""
    from commodities_quant.public_data import EIA_SERIES, HttpClient

    WEEKS = pd.date_range("2015-01-02", "2026-12-18", freq="7D")
    rng = np.random.default_rng(17)
    CYCLE = 2700 - 900 * np.cos(2 * np.pi * (WEEKS.day_of_year.to_numpy() - 90) / 365.25)
    STOCKS = CYCLE + rng.normal(0, 40, len(WEEKS)) - 300.0 * (WEEKS >= "2026-07-01")


    class Recorded:
        \"\"\"Answers every request with the invented series, in the EIA format.\"\"\"

        status_code = 200

        def get(self, url, params=None, timeout=None):
            return self

        def json(self):
            rows = [{"period": str(w.date()), "value": f"{v:.0f}"} for w, v in zip(WEEKS, STOCKS, strict=True)]
            return {"response": {"total": str(len(rows)), "data": rows}}


    before = os.environ.get("EIA_API_KEY")
    os.environ["EIA_API_KEY"] = "invented"
    demo = replace(settings, data_dir=Path(tempfile.mkdtemp()))
    services.fetch_public(demo, "eia", client=HttpClient(session=Recorded()), today=dt.date(2026, 12, 25))
    os.environ.pop("EIA_API_KEY") if before is None else os.environ.__setitem__("EIA_API_KEY", before)
    STOCK = services.inventory_run(demo, years=5)
    gas = STOCK.history[STOCK.history["series"] == "gas"].set_index("week")
    last = STOCK.table.set_index("series").loc["gas"]
    print(f"gas on {last['week'].date()}: {last['level']:.0f} bcf, {last['anomaly_pct']:+.1f} % against the season")
    print(f"RESULT planted_loss {gas.loc['2026-07-15':, 'anomaly'].mean():.0f}")
    print(f"RESULT before_loss {gas.loc['2021-01-01':'2026-06-30', 'anomaly'].mean():.0f}")
    fig = go.Figure()
    shown = gas.loc["2023-01-01":]
    fig.add_scatter(x=shown.index, y=shown["level"] - shown["anomaly"], mode="lines", line=dict(color=GREY, width=2, dash="dash"),
                    name="same week, mean of five years")
    fig.add_scatter(x=shown.index, y=shown["level"], mode="lines", line=dict(color=BLUE, width=3), name="stocks")
    fig.update_xaxes(title_text="Week ending")
    fig.update_yaxes(title_text="working gas (bcf, invented)")
    fig.update_layout(title="The seasonal mean shows the missing gas (synthetic, seeded)")
    show(fig, 440)
    """),
    md("""
    **What to see.** The blue line falls below the dashed one from July 2026: the printed mean distance recovers the planted
    300 bcf, and before July it is close to zero. In the backtest each week counts from the day after its release:
    Wednesday for petroleum and Thursday for gas, later after a holiday.
    """),
]

if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "17_public_data.ipynb")

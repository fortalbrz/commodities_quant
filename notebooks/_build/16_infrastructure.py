"""Generator of notebooks/16_infrastructure.ipynb: revised fundamentals read point in time, survivorship-aware universe.

Run from the repo root::

    make nb-16
    uv run --group notebooks --all-extras python notebooks/_build/16_infrastructure.py [--no-exec]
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

CELLS = [
    md("""
    # Data infrastructure: revisions and survivorship

    Two ways a backtest quietly sees the future, and the tools that close them. Both work on files you bring (nothing is
    downloaded; paid providers and live trading are not part of this toolkit).

    | # | Section | Function |
    |---|---|---|
    | 1 | A figure that is revised after its release | `load_vintages`, `pit_series`, `lookahead_gap` |
    | 2 | How wrong is the first estimate? | `revision_stats` |
    | 3 | What the look-ahead is worth in a backtest | `as_of`, `first_release`, `final_values` |
    | 4 | Who was tradable when | `load_universe`, `membership`, `apply_membership` |
    | 5 | What survivors-only hides | `survivorship_bias` |
    | 6 | On the shipped histories | `services.universe_run`, `services.vintage_run` |

    Titles say what the data is: **synthetic, seeded** (generated here, reproducible, planted effects, no trading
    claim) or **seed data** (the curves shipped in `data/`).
    """),
    code(SETUP_CELL),
    code(HELPERS),
    code('''
    from commodities_quant.universe import (
        apply_membership, load_universe, members, membership, survivors, survivorship_bias,
    )
    from commodities_quant.vintages import (
        as_of, final_values, first_release, load_vintages, lookahead_gap, pit_series, revision_stats,
    )
    '''),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. A figure that is revised after its release  *(synthetic, seeded)*

    **Question.** A monthly stocks estimate is published about two weeks after the month ends, revised six weeks later
    and settled four months later. A database shows only the settled value. What did a trader see on each day?

    **Setup.** A vintage table has one row per publication: the period (`observed`), the day it was published
    (`vintage`) and the `value`. Here the true stocks follow a random walk; the first estimate is on average two units
    low and noisy, the second is closer, the last is almost exact. `pit_series` gives, for every day, the newest period
    published by then with its latest revision known by then. `lookahead_gap` sets it against the two naive reads.
    """),
    code("""
    rng = np.random.default_rng(16)
    N_OBS = 120
    OBS = pd.date_range("2014-01-31", periods=N_OBS, freq="ME")
    TRUE = 100 + np.cumsum(rng.normal(0, 4, N_OBS))
    rows = []
    for k, d in enumerate(OBS):
        rows += [
            (d, d + pd.Timedelta(days=15), TRUE[k] - 2.0 + rng.normal(0, 3.0)),  # first estimate: low and noisy
            (d, d + pd.Timedelta(days=45), TRUE[k] + rng.normal(0, 1.5)),  # second estimate
            (d, d + pd.Timedelta(days=120), TRUE[k] + rng.normal(0, 0.3)),  # settled
        ]
    TABLE = pd.DataFrame(rows, columns=["observed", "vintage", "value"])
    V = load_vintages(TABLE)
    DAYS = pd.bdate_range("2014-03-03", "2024-01-31")
    GAP = lookahead_gap(V, DAYS)
    stats = revision_stats(V)
    print(f"{len(V)} publications of {N_OBS} periods; the table is {TABLE['value'].shape[0]} rows")
    print(f"RESULT publications {len(V)}")
    print(f"RESULT mean_abs_gap {GAP['gap'].abs().mean():.2f}")
    print(f"RESULT first_release_bias {(first_release(V) - final_values(V)).mean():+.2f}")
    """),
    code("""
    win = slice("2019-01-01", "2020-12-31")
    g = GAP.loc[win]
    fv, fr = final_values(V), first_release(V)
    fig = go.Figure()
    fig.add_scatter(x=fv.loc[win].index, y=fv.loc[win], mode="lines+markers", line=dict(color="#191919", width=2),
                    marker=dict(size=7), name="settled value (a database today)")
    fig.add_scatter(x=fr.loc[win].index, y=fr.loc[win], mode="markers", marker=dict(color=RED, size=9, symbol="x"),
                    name="first estimate")
    fig.add_scatter(x=g.index, y=g["pit"], mode="lines", line=dict(color=BLUE, width=3, shape="hv"),
                    name="what was known that day (point in time)")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="stocks (million units)")
    fig.update_layout(title="The point-in-time series steps on each release and again on each revision (synthetic, seeded)")
    show(fig, 460)
    """),
    md("""
    **What to see.** The black line is what a database shows today, plotted at the end of each month. The blue line is
    what a trader saw: it lags the black one by the publication delay and follows the red crosses (the first
    estimates), which mostly sit below the black line. A backtest that reads the black line on the day the red cross was published has
    seen the future; the average size of that error over all days and the bias of the first estimate are printed.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. How wrong is the first estimate?  *(synthetic, seeded)*

    **Question.** Is the first estimate just noisy, or is it also biased in a direction?

    **Setup.** `revision_stats` takes, for every period published more than once, the last value minus the first. The
    mean says which way, the standard deviation how much, and the t statistic whether the bias is more than noise.
    """),
    code("""
    rev = stats.table["revision"]
    print(f"{stats.n} periods revised: mean {stats.mean:+.2f}, sd {stats.std:.2f}, up {stats.up_share:.0%}, t = {stats.t_stat:.1f}")
    print(f"RESULT revision_mean {stats.mean:+.2f}")
    print(f"RESULT revision_t {stats.t_stat:.1f}")
    print(f"RESULT revision_up_share {stats.up_share:.2f}")
    fig = go.Figure()
    fig.add_histogram(x=rev, nbinsx=30, marker_color=BLUE, opacity=0.85, name="revisions")
    fig.add_vline(x=0, line=dict(color=GREY, width=2, dash="dash"))
    fig.add_vline(x=stats.mean, line=dict(color=RED, width=3), annotation_text=f"mean {stats.mean:+.1f}, t = {stats.t_stat:.0f}")
    fig.update_xaxes(title_text="last value minus first estimate (million units)")
    fig.update_yaxes(title_text="number of periods")
    fig.update_layout(title="Revisions are not centred on zero: first estimates run low (synthetic, seeded)")
    show(fig, 420)
    """),
    md("""
    **What to see.** The histogram sits to the right of the grey zero line: the red line is the mean revision, and
    about four periods in five were revised up (share printed). A signal built on the first estimate has a built-in bias that the settled
    data hides. With real data the same table says whether a source is worth trusting on release day.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. What the look-ahead is worth in a backtest  *(synthetic, seeded)*

    **Question.** How much better does a strategy look when it is run on the settled values?

    **Setup.** A price that reacts to the *true* change of the latest period (the market sees the truth) drifts with
    the sign of that change after each release. Two traders read the same table: one at each release day (the first
    estimate against the previous period as known then, `as_of`), the other from the settled database (`final_values`
    changes), which knows the true sign. Both trade the next day.
    """),
    code("""
    release = V.sort_values(["observed", "vintage"]).drop_duplicates("observed", keep="first").set_index("observed")["vintage"]
    PX_DAYS = pd.bdate_range("2014-03-03", "2024-01-31")
    sign_true = pd.Series(np.sign(np.diff(TRUE, prepend=TRUE[0])), index=OBS)
    sig_pit, sig_naive = {}, {}
    fv_all = final_values(V)
    for k in range(1, N_OBS):
        day = release.iloc[k]
        prev = as_of(V, day).get(OBS[k - 1], np.nan)  # the previous period, as revised by then
        sig_pit[day] = float(np.sign(fr.iloc[k] - prev))
        sig_naive[day] = float(np.sign(fv_all.iloc[k] - fv_all.iloc[k - 1]))
    def daily(sig):
        return pd.Series(sig).reindex(PX_DAYS).ffill().shift(1).fillna(0.0)  # trade the session after the release
    market = pd.Series(np.sign(sign_true).to_numpy(), index=release.to_numpy()).reindex(PX_DAYS).ffill().fillna(0.0)
    r = 0.0008 * market + np.random.default_rng(17).normal(0, 0.01, len(PX_DAYS))  # the market knows the truth
    pnl = pd.DataFrame({"naive (settled values)": daily(sig_naive) * r, "point in time (first estimates)": daily(sig_pit) * r})
    sharpe = pnl.mean() / pnl.std() * np.sqrt(252)
    hit = {"naive": np.mean([sig_naive[d] == sign_true.iloc[i + 1] for i, d in enumerate(list(sig_naive))]),
           "pit": np.mean([sig_pit[d] == sign_true.iloc[i + 1] for i, d in enumerate(list(sig_pit))])}
    print(f"RESULT sharpe_naive {sharpe.iloc[0]:.2f}")
    print(f"RESULT sharpe_pit {sharpe.iloc[1]:.2f}")
    print(f"RESULT hit_naive {hit['naive']:.2f}")
    print(f"RESULT hit_pit {hit['pit']:.2f}")
    fig = go.Figure()
    for col, colour in zip(pnl.columns, (RED, BLUE), strict=True):
        fig.add_scatter(x=pnl.index, y=pnl[col].cumsum() * 100, mode="lines", line=dict(color=colour, width=3),
                        name=f"{col}: Sharpe {sharpe[col]:.2f}")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="cumulative return (% of capital, no costs)")
    fig.update_layout(title="The same strategy on settled values and on what was known at the time (synthetic, seeded)")
    show(fig, 460)
    """),
    md("""
    **What to see.** The red line reads the settled database, so its signal almost always has the right sign (hit rate
    printed) and it earns the most. The blue line reads the first estimate on the release day, wrong about one release
    in four (hit rate printed), and it earns less. Both trade the same prices; only the blue is something a trader could
    have done. The gap between the two Sharpe ratios is what the settled data
    adds, and it is not available in advance. The effect is planted in this synthetic market.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. Who was tradable when  *(synthetic, seeded)*

    **Question.** Twelve roots over ten years; some were delisted, one was listed late, one came back. Which were
    tradable on each day?

    **Setup.** A universe table has one row per listing spell. `membership` turns it into a date by root grid: a root is
    tradable from its listing plus one session (a listing is not anticipated) until the day before its delisting.
    `apply_membership` zeroes the positions of roots outside the grid, so a delisted root keeps its history but can
    no longer be traded.
    """),
    code("""
    ROOTS = ["CL", "HO", "RB", "NG", "ZS", "ZM", "ZL", "ZC", "ZW", "KC", "SB", "CT"]
    UNI = load_universe(pd.DataFrame({
        "root": ROOTS + ["ZW"],
        "listed": [None] * 8 + ["2016-03-01", None, None, None, "2019-06-03"],
        "delisted": [None, None, None, "2017-09-29", None, None, "2019-12-31", None, "2018-02-28", "2020-06-30", None, "2021-11-30", None],
        "reason": ["", "", "", "illiquid", "", "", "merged", "", "delisted, later relisted", "stopped trading", "", "merged", ""],
    }))
    UDAYS = pd.bdate_range("2014-01-02", "2023-12-29")
    MEM = membership(UNI, UDAYS, lag=1)
    print(f"{len(UNI)} listing spells of {UNI['root'].nunique()} roots; tradable on 2018-01-02: {', '.join(members(UNI, '2018-01-02'))}")
    print(f"RESULT roots_start {int(MEM.iloc[0].sum())}")
    print(f"RESULT roots_end {int(MEM.iloc[-1].sum())}")
    print(f"RESULT roots_peak {int(MEM.sum(axis=1).max())}")
    print(f"RESULT survivors_end {len(survivors(UNI, '2023-12-29'))}")
    W = pd.DataFrame(1.0, index=UDAYS, columns=ROOTS)
    print(f"RESULT masked_cells {int((apply_membership(W, MEM) == 0).to_numpy().sum())}")
    """),
    code("""
    month = MEM.astype(float).resample("ME").mean()
    fig = go.Figure(go.Heatmap(z=month.T.to_numpy(), x=month.index, y=list(month.columns), colorscale=[[0, "#e9edf2"], [1, BLUE]],
                               zmin=0, zmax=1, showscale=False, xgap=0, ygap=2))
    fig.update_xaxes(title_text="Month")
    fig.update_yaxes(title_text="root", autorange="reversed")
    fig.update_layout(title="Blue: tradable. A root can leave, come back or join late (synthetic, seeded)")
    show(fig, 460)
    """),
    md("""
    **What to see.** Each row is a root, each column a month; blue means the root is tradable. NG leaves in 2017, ZL in
    2019, KC in 2020, CT in 2021; ZW joins in 2016, is gone in 2018 and returns in 2019. A universe of the
    roots that exist today would show all twelve as blue everywhere. The counts at the start, the peak and the end are
    printed.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. What survivors-only hides  *(synthetic, seeded)*

    **Question.** If the study uses only the roots that are still listed, how much better does the past look?

    **Setup.** `survivorship_bias` takes the equal-weight return of the roots tradable on each day (point in time) and
    of the survivors only (those still listed at the end), and sums each over every calendar year. In this synthetic
    history the roots that were delisted lost money before they went; the survivors did not.
    """),
    code("""
    rngu = np.random.default_rng(23)
    RET = pd.DataFrame(rngu.normal(0.0003, 0.012, (len(UDAYS), len(ROOTS))), index=UDAYS, columns=ROOTS)
    for root, d in (("NG", "2017-09-29"), ("ZL", "2019-12-31"), ("KC", "2020-06-30"), ("CT", "2021-11-30")):
        RET.loc[:d, root] -= 0.0012  # the roots that stopped trading bled before they went
    BIAS = survivorship_bias(RET, UNI, lag=1)
    tbl = BIAS.table
    print(f"RESULT mean_bias {BIAS.mean_bias * 100:.1f}")
    print(f"RESULT worst_year_bias {tbl['bias'].max() * 100:.1f}")
    print(f"RESULT no_delisting_bias {survivorship_bias(RET, load_universe(pd.DataFrame({'root': ROOTS, 'listed': [None] * 12, 'delisted': [None] * 12}))).table['bias'].abs().max():.1f}")
    (tbl * 100).round(1)
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.14,
                             subplot_titles=("Equal-weight return by year", "The overstatement of survivors only"))
    fig.add_bar(x=tbl.index.astype(str), y=tbl["pit"] * 100, name="roots tradable at the time", marker_color=BLUE, row=1, col=1)
    fig.add_bar(x=tbl.index.astype(str), y=tbl["survivor"] * 100, name="roots still listed today", marker_color=ORANGE, row=1, col=1)
    fig.add_bar(x=tbl.index.astype(str), y=tbl["bias"] * 100, name="survivors minus tradable", marker_color=RED, row=1, col=2)
    fig.update_xaxes(title_text="year", row=1, col=1)
    fig.update_yaxes(title_text="sum of daily mean returns (%)", row=1, col=1)
    fig.update_xaxes(title_text="year", row=1, col=2)
    fig.update_yaxes(title_text="difference (percentage points)", row=1, col=2)
    fig.update_layout(title="Survivors look better in the years a delisted root was still trading (synthetic, seeded)", barmode="group")
    show(fig, 480)
    """),
    md("""
    **What to see.** Left: the orange bars (survivors only) are above the blue ones in the years the bleeding roots
    were alive. Right: the gap, in percentage points a year. The mean is printed; with a universe where nothing was ever
    delisted the gap is exactly zero (also printed, the last RESULT line of the cell). The size here is planted;
    on real data the table of delistings says how much it is.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. On the shipped histories  *(seed data)*

    **Question.** Does the plumbing work end to end on stored curves?

    **Setup.** `services.universe_run` reads a universe file and, with `roots`, builds the front returns of stored roots
    to measure the bias. The universe below is **illustrative**: it says that the soybean meal contract stopped trading on
    1 October 2026 and soybean oil was listed on 1 June 2026. Those two statements are made up for the demonstration; they are not
    exchange facts. The command line is `commodities-quant universe FILE --roots ZS --roots ZM`.
    """),
    code("""
    from commodities_quant import services
    from commodities_quant.config import load_settings

    settings = load_settings()
    SEED_UNI = pd.DataFrame({"root": ["ZS", "ZM", "ZL"], "listed": [None, None, "2026-06-01"],
                             "delisted": [None, "2026-10-01", None], "reason": ["", "illustrative", "illustrative"]})
    with captured_logs() as log:
        RUN = services.universe_run(SEED_UNI, settings=settings, roots=["ZS", "ZM", "ZL"], when="2026-11-01", lag=1)
    SEED_DAYS = pd.bdate_range("2026-04-01", "2026-12-04")
    SEED_MEM = membership(RUN.universe, SEED_DAYS, lag=1)
    print(f"tradable on {RUN.when.date()}: {', '.join(RUN.members)}; still listed: {', '.join(RUN.survivors)}")
    print(f"RESULT seed_members {len(RUN.members)}")
    print(f"RESULT seed_bias_years {len(RUN.bias.table)}")
    display((RUN.bias.table * 100).round(2))
    """),
    code("""
    fig = go.Figure(go.Heatmap(z=SEED_MEM.astype(float).T.to_numpy(), x=SEED_MEM.index, y=list(SEED_MEM.columns),
                               colorscale=[[0, "#e9edf2"], [1, BLUE]], zmin=0, zmax=1, showscale=False))
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="root", autorange="reversed")
    fig.update_layout(title="An illustrative universe on the shipped roots: ZM stops trading, ZL starts (seed data)")
    show(fig, 360)
    """),
    md("""
    **What to see.** ZS is tradable throughout, ZM stops on 1 October, ZL starts on 1 June and is tradable from the next
    session. The table above the figure is the survivorship bias over the shipped window (a year and a half of data, so two calendar-year
    rows): a plumbing check, not a result. Vintage files are read the same way by `services.vintage_run` or
    `commodities-quant vintages FILE --as-of DATE`.
    """),
]

if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "16_infrastructure.ipynb")

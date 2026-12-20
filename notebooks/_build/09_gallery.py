"""Generator of notebooks/09_gallery.ipynb: a gallery of visual analyses built from the public SDK.

Run from the repo root::

    make nb-09
    uv run --group notebooks --all-extras python notebooks/_build/09_gallery.py [--no-exec]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import ROOT, SETUP_CELL, build, code, md  # noqa: E402

HELPERS = '''
# --- Gallery helpers: one look for every figure -----------------------------------------------------------------
import numpy as np
import plotly.subplots as psub

# Figures are stored as plotly JSON (re-rendered by JupyterLab / VS Code) and as connected HTML.
pio.renderers.default = "plotly_mimetype+notebook_connected"

#: Signed quantities (returns, correlations, lags): blue (negative) - white - orange (positive); never red-green.
SIGNED = [[0.0, "#257de0"], [0.5, "#ffffff"], [1.0, "#f47230"]]
#: Magnitudes (Sharpe, volatility, counts).
SEQ = "Blues"
GREY = "#8a8f98"


def fig_base(title: str, xtitle: str | None = None, ytitle: str | None = None) -> go.Figure:
    """An empty figure with a finding-style title and titled axes."""
    fig = go.Figure()
    fig.update_layout(title=dict(text=title), xaxis_title=xtitle, yaxis_title=ytitle, hovermode="x unified")
    return fig
'''

CELLS = [
    md("""
    # Gallery: the toolkit in pictures

    Fourteen figures, each a small analysis built from public SDK calls, so you can see what the package produces
    and copy a recipe. Every title says what the data is: **seed data** (the curves shipped in `data/`, one to two
    years) or **synthetic, seeded** (generated here, reproducible, no trading claim).

    | # | Section | Figures |
    |---|---|---|
    | 1 | Curves and carry | term structures, soybean roll yield |
    | 2 | Spreads and seasonality | crush margin with a seasonal band, month x year heatmap |
    | 3 | Signals and backtest | equity, drawdown and Sharpe, parameter sweep, contribution |
    | 4 | Relationships | lead-lag matrix, a cointegrated pair |
    | 5 | Options and risk | volatility surface and smile, VaR and ES |
    | 6 | Deseasonalization | seasonal and adjusted series, curve PCA |
    """),
    code(SETUP_CELL),
    code(HELPERS),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. Curves and carry  *(seed data)*

    **Question.** Is the market paying to hold the physical (backwardation) or charging for it (contango), and how
    does that change as the curve rolls forward?

    **Reading the figures.** In the term structures each line is one date: it slopes down in backwardation and up
    in contango, and the labels on four of the curves give their month and the front-to-second-month slope. The second figure shows the annualised roll
    yield (`roll_yield`: positive when the near contract trades above the far one) of soybeans, with the B3 contract
    on top. Most roots in the seed have gaps in their prices: only soybeans have a usable roll yield for most days.
    """),
    code("""
    from commodities_quant.carry import roll_yield
    from commodities_quant.instruments import load_instruments
    from commodities_quant.storage import load_history

    SPECS = load_instruments()
    ROOTS = ["ZS", "ZM", "ZL", "CL", "HO", "RB", "SOY", "SJC"]
    with captured_logs():
        HIST = {r: load_history(DATA / "curves" / f"{r.lower()}_curve_history.parquet") for r in ROOTS}
        YIELDS = {r: roll_yield(h, SPECS[r]) for r, h in HIST.items()}
    pd.DataFrame({r: [h["base_date"].min().date(), h["base_date"].max().date(), h["contract"].nunique()]
                  for r, h in HIST.items()}, index=["first date", "last date", "contracts"]).T
    """),
    code("""
    # (a) Term structure of two markets at six dates.
    fig = psub.make_subplots(rows=1, cols=2, subplot_titles=("CL (crude oil)", "ZS (soybeans)"), horizontal_spacing=0.09)
    for col, root in ((1, "CL"), (2, "ZS")):
        h = HIST[root]
        listed = h.groupby("base_date")["contract"].nunique()
        dates = pd.Series(listed.index[listed >= 6])  # a date with fewer than six contracts is not a curve
        picks = dates.iloc[np.linspace(0, len(dates) - 1, 6).round().astype(int)]
        for i, d in enumerate(picks):
            curve = h[h["base_date"] == d].sort_values("maturity").head(10)
            slope = curve["last_price"].iloc[1] / curve["last_price"].iloc[0] - 1 if len(curve) > 1 else float("nan")
            shade = 0.25 + 0.75 * i / 5  # older dates fade
            fig.add_trace(go.Scatter(
                x=curve["maturity"], y=curve["last_price"], mode="lines+markers", name=f"{d:%Y-%m-%d} ({slope:+.1%})",
                legendgroup=root, line=dict(width=2.2, color=f"rgba(37,125,224,{shade:.2f})"),
                customdata=curve["contract"], showlegend=False,
                hovertemplate="%{customdata} (%{x|%b %Y})<br>%{y:,.2f}<extra>" + f"{d:%Y-%m-%d}" + "</extra>",
            ), row=1, col=col)
            if i in (0, 5):  # label the oldest and the latest curve at their last point
                fig.add_annotation(x=curve["maturity"].iloc[-1], y=curve["last_price"].iloc[-1],
                                   text=f"{d:%b %Y}: {'contango' if slope > 0 else 'backwardation'} {slope:+.1%}",
                                   showarrow=False, xanchor="right", yshift=12 if i else -12, font=dict(size=11),
                                   xref=f"x{'' if col == 1 else 2}", yref=f"y{'' if col == 1 else 2}")
    fig.update_xaxes(title_text="Contract maturity")
    fig.update_yaxes(title_text=f"Price ({SPECS['CL'].unit})", row=1, col=1)
    fig.update_yaxes(title_text=f"Price ({SPECS['ZS'].unit})", row=1, col=2)
    fig.update_layout(title="Term structures at six dates, darker is more recent (seed data)", hovermode="closest")
    show(fig, 460)
    """),
    code("""
    # (b) Soybean roll yield (annualised): positive = backwardation, carry earned by holding the near contract.
    zs_y = YIELDS["ZS"].set_index("base_date")["roll_yield"]
    sjc_y = YIELDS["SJC"].set_index("base_date")["roll_yield"]
    fig = fig_base("Soybean roll yield: contango most of the year, backwardation around the crop changeover "
                   "(seed data)", "Date", "Annualised roll yield")
    for sign, name, color in ((1, "ZS backwardation", "rgba(244,114,48,0.55)"), (-1, "ZS contango", "rgba(37,125,224,0.45)")):
        part = zs_y.clip(lower=0) if sign > 0 else zs_y.clip(upper=0)  # NaN stays NaN: no fake zero line
        fig.add_scatter(x=part.index, y=part, fill="tozeroy", fillcolor=color, line=dict(width=0), name=name,
                        hovertemplate="%{x|%Y-%m-%d}: %{y:.1%}<extra>" + name + "</extra>")
    fig.add_scatter(x=sjc_y.index, y=sjc_y, mode="lines", line=dict(width=1.6, color="#191919"),
                    name=f"B3 SJC (correlation {zs_y.corr(sjc_y):.2f})",
                    hovertemplate="%{x|%Y-%m-%d}: %{y:.1%}<extra>B3 SJC</extra>")
    fig.update_yaxes(tickformat=".0%", zeroline=True, zerolinecolor=GREY)
    show(fig, 440)
    """),
    md("""
    **What to see.** Soybean futures are in contango for most of the sample (the roll yield is negative in 84 % of
    weeks, median -6.6 % a year) and turn positive around the old-crop / new-crop changeover (June and July 2025,
    May and July 2026), when the near contract is the scarce one. B3's contract follows CBOT closely (correlation
    0.93 on the days both have a value). CL, HO, RB, ZM and ZL have only 4 to 6 usable weeks in the seed, because
    most of their daily price pairs are missing; they are left out rather than filled.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. Spreads and seasonality  *(synthetic, seeded)*

    **Question.** Does a spread follow the calendar, and how much of the pattern is stable enough to trade?

    **Why synthetic.** Seasonality needs many years; the seed has one or two. These series plant a known pattern
    (seed 7) so that the figure can be checked against the truth.

    **Reading the figures.** The first shows a soybean-crush-like margin year by year: each thin line is one year
    rebased to its first day (`seasonal_paths`), the band is the middle half of the years, and the latest year is
    in orange. The second lays the monthly sums as a year x month grid (`seasonal_profile`: the bars in the row
    underneath are the mean of each month across years).
    """),
    code("""
    from commodities_quant.seasonality import seasonal_paths, seasonal_profile

    rng_m = np.random.default_rng(7)
    days_m = pd.bdate_range("2010-01-01", "2024-12-31")
    doy = days_m.day_of_year.to_numpy()
    noise = np.zeros(len(days_m))
    for t in range(1, len(days_m)):  # a slow AR(1) wander so that years differ
        noise[t] = 0.985 * noise[t - 1] + rng_m.normal(0, 0.12)
    # A margin that is lowest in late January and highest in late July (USD per bushel), plus the wander.
    margin = pd.Series(1.6 + 0.9 * np.sin(2 * np.pi * (doy - 120) / 365.25) + noise, index=days_m, name="margin")
    margin_paths = seasonal_paths(margin, by="dayofyear")
    print(f"{margin_paths.shape[1]} years x {margin_paths.shape[0]} day-of-year buckets")
    # Monthly increments for (d), drawn here so that no figure cell advances a shared random generator.
    month_gain = np.where(days_m.month == 1, 0.02, np.where(days_m.month == 7, -0.01, 0.0))  # planted seasonal
    n_in_month = pd.Series(1, index=days_m).groupby([days_m.year, days_m.month]).transform("size").to_numpy()
    increments = pd.Series(month_gain / n_in_month + rng_m.normal(0, 0.003, len(days_m)), index=days_m)
    """),
    code("""
    # (c) The seasonal path of a crush-like margin, year by year.
    paths_w = margin_paths.ffill()  # carry a path over the days a year has no row (holidays)
    last_year = paths_w.columns[-1]
    past = paths_w.drop(columns=last_year)
    q25, q50, q75 = (past.quantile(q, axis=1) for q in (0.25, 0.5, 0.75))
    fig = fig_base(f"Crush margin by day of year: {past.shape[1]} earlier years and {last_year} (synthetic, seeded)",
                   "Day of year", "Margin change since 1 January (USD / bu)")
    for yr in past.columns:
        fig.add_scatter(x=paths_w.index, y=past[yr], mode="lines", line=dict(width=0.8, color="rgba(138,143,152,0.35)"),
                        hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=q75.index, y=q75, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=q25.index, y=q25, mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(37,125,224,0.22)", name="middle half of the years", hoverinfo="skip")
    fig.add_scatter(x=q50.index, y=q50, mode="lines", line=dict(width=3, color=COLORS[0]), name="median path")
    fig.add_scatter(x=paths_w.index, y=paths_w[last_year], mode="lines", line=dict(width=2.5, color=COLORS[1]),
                    name=str(last_year))
    fig.update_layout(hovermode="x")
    show(fig, 460)
    """),
    code("""
    # (d) Monthly sums as a year x month grid with the seasonal profile on the margin.
    grid = increments.groupby([increments.index.year, increments.index.month]).sum().unstack() * 100
    profile = seasonal_profile(increments, by="month")
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    bound = float(np.nanquantile(np.abs(grid.to_numpy()), 0.98))
    fig = psub.make_subplots(rows=2, cols=1, row_heights=[0.8, 0.2], shared_xaxes=True, vertical_spacing=0.05)
    fig.add_trace(go.Heatmap(z=grid.to_numpy(), x=names, y=grid.index, colorscale=SIGNED, zmid=0, zmin=-bound,
                             zmax=bound, colorbar=dict(title="Monthly<br>sum (%)", len=0.75, y=0.62),
                             hovertemplate="%{x} %{y}: %{z:.2f} %<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Bar(x=names, y=profile["mean"] * 100, marker_color=COLORS[0], name="mean across years",
                         showlegend=False, hovertemplate="%{x}: %{y:.2f} % (mean of 15 years)<extra></extra>"),
                  row=2, col=1)
    fig.update_yaxes(title_text="Year", row=1, col=1)
    fig.update_yaxes(title_text="Mean (%)", row=2, col=1)
    fig.update_xaxes(title_text="Month", row=2, col=1)
    fig.update_layout(title="Monthly returns by year, and their mean: the planted January and July effects stand "
                            "out (synthetic, seeded)", hovermode="closest")
    show(fig, 480)
    """),
    md("""
    **What to see.** The median path climbs from a January low to a peak in mid-August and gives most of it back by
    December; the latest year follows that shape but wanders from it, because a seasonal is a tendency, not a promise.
    In the grid the January column is positive in 14 of 15 years and July negative in 12 of 15, the planted +2 % and
    -1 % showing through the noise.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. Signals and backtest  *(synthetic, seeded)*

    **Question.** Do slow trends pay, how much do roll costs take, how deep and how long are the losses, and how
    fragile is the choice of parameters?

    **Why synthetic.** A momentum signal needs a year of history per asset and a backtest needs many years. The book
    is 20 independent assets x 20 years whose returns carry a *planted* slow trend, so a working signal must find
    something; the Sharpe ratios below say nothing about real markets.

    **Reading the figures.** Equity lines are cumulative net return as a fraction of capital. The second figure is
    the loss from the previous peak (top) and the one-year Sharpe ratio (bottom) of the time-series strategy. The
    heatmap is the whole parameter grid at once (`momentum_sweep`), the best cell starred. The last figure splits
    the profit by asset.
    """),
    code("""
    from commodities_quant.backtest import backtest
    from commodities_quant.panel import asset_panel
    from commodities_quant.performance import performance
    from commodities_quant.signals import cs_rank, momentum, risk_adjust, ts_sign, vol_target
    from commodities_quant.sweep import momentum_sweep


    def synthetic_book(n_assets=20, n_days=5000, seed=7):
        \"\"\"Assets whose mean return drifts slowly (a persistent planted trend) plus noise; A00 has its own holidays.\"\"\"
        rng = np.random.default_rng(seed)
        bdays = pd.bdate_range("2005-01-03", periods=n_days)
        out = {}
        for i in range(n_assets):
            drift = np.zeros(n_days)
            for t in range(1, n_days):
                drift[t] = 0.995 * drift[t - 1] + rng.normal(0, 0.00008)
            ret = drift + rng.normal(0, 0.01, n_days)
            keep = np.ones(n_days, dtype=bool)
            if i == 0:
                keep[::17] = False
            out[f"A{i:02d}"] = pd.DataFrame({"base_date": bdays[keep], "ret": ret[keep],
                                             "rolled": (np.arange(n_days) % 63 == 62)[keep]})
        return asset_panel(out)


    book = synthetic_book()
    costs = dict.fromkeys(book.pnl.columns, 2e-4)  # 2 bp of notional per unit traded, rolls included
    mom = momentum(book, 252, 21)
    pos = {"time-series": vol_target(ts_sign(mom), book, target=0.10, window=60),
           "cross-sectional": vol_target(cs_rank(risk_adjust(mom, book), book), book, target=0.10, window=60)}
    runs = {(name, kind): backtest(p, book, costs if kind == "net" else None)
            for name, p in pos.items() for kind in ("gross", "net")}
    pd.DataFrame({f"{n} ({k})": performance(r).__dict__ for (n, k), r in runs.items()}).loc[
        ["ann_return", "ann_vol", "sharpe", "max_drawdown", "cost_drag"]].round(3)
    """),
    code("""
    # (e) Equity curves: two ways of turning the same score into positions, before and after costs.
    fig = fig_base("Momentum 252/21 on a 20-asset book: cumulative net return (synthetic, seeded)", "Date",
                   "Cumulative net return (fraction of capital)")
    styles = {("time-series", "gross"): (COLORS[0], "dot"), ("time-series", "net"): (COLORS[0], "solid"),
              ("cross-sectional", "gross"): (COLORS[1], "dot"), ("cross-sectional", "net"): (COLORS[1], "solid")}
    for key, r in runs.items():
        color, dash = styles[key]
        sharpe = performance(r).sharpe
        weekly_equity = r.frame.set_index("base_date")["net"].cumsum().resample("W-FRI").last().dropna()  # weekly: small file
        fig.add_scatter(x=weekly_equity.index, y=weekly_equity, mode="lines",
                        name=f"{key[0]}, {key[1]} (Sharpe {sharpe:.2f})", line=dict(color=color, dash=dash, width=2.4))
    show(fig, 470)
    """),
    code("""
    # (f) The price of that return: time under water and the instability of the Sharpe ratio.
    net = runs[("time-series", "net")].frame.set_index("base_date")["net"]
    equity = net.cumsum()
    underwater = equity - equity.cummax()
    roll_sharpe = net.rolling(252).mean() / net.rolling(252).std() * np.sqrt(252)
    fig = psub.make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.5, 0.5], vertical_spacing=0.07)
    uw_w, rs_w = underwater.resample("W-FRI").min().dropna(), roll_sharpe.resample("W-FRI").last().dropna()  # weekly: small file
    fig.add_trace(go.Scatter(x=uw_w.index, y=uw_w, fill="tozeroy", line=dict(width=1, color=COLORS[1]),
                             fillcolor="rgba(244,114,48,0.35)", name="drawdown", showlegend=False,
                             hovertemplate="%{x|%Y-%m-%d}: %{y:.1%}<extra>drawdown</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=rs_w.index, y=rs_w, line=dict(width=1.6, color=COLORS[0]),
                             name="1-year Sharpe", showlegend=False,
                             hovertemplate="%{x|%Y-%m-%d}: %{y:.2f}<extra>1-year Sharpe</extra>"), row=2, col=1)
    fig.add_hline(y=0, line=dict(color=GREY, width=1, dash="dot"), row=2, col=1)
    fig.update_yaxes(title_text="Below peak (fraction of capital)", tickformat=".0%", row=1, col=1)
    fig.update_yaxes(title_text="Sharpe, 252-day window", row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_layout(title=f"Time-series momentum: worst loss {underwater.min():.1%} and a one-year Sharpe that "
                            f"ranges from {roll_sharpe.min():.1f} to {roll_sharpe.max():.1f} (synthetic, seeded)",
                      hovermode="x unified")
    show(fig, 520)
    """),
    code("""
    # (g) The whole parameter grid at once, and the cell a data miner would pick.
    sweep = momentum_sweep(book, lookbacks=(21, 42, 63, 126, 189, 252, 378, 504), skips=(0, 5, 10, 21, 42, 63),
                           vol_windows=(60,), costs=costs)
    heat = sweep.pivot(index="skip", columns="lookback", values="sharpe")
    best = sweep.loc[sweep["sharpe"].idxmax()]
    fig = go.Figure(go.Heatmap(z=heat.to_numpy(), x=[str(c) for c in heat.columns], y=[str(i) for i in heat.index],
                               colorscale=SEQ, colorbar=dict(title="Net Sharpe"),
                               hovertemplate="lookback %{x}, skip %{y}<br>Sharpe %{z:.2f}<extra></extra>"))
    fig.add_scatter(x=[str(int(best["lookback"]))], y=[str(int(best["skip"]))], mode="markers",
                    marker=dict(symbol="star", size=16, color=COLORS[1], line=dict(width=1, color="white")),
                    name=f"best: {best['sharpe']:.2f}")
    fig.update_layout(title=f"Net Sharpe over {len(sweep)} parameter sets: Sharpe peaks at 126 to 252 sessions (synthetic, seeded)",
                      xaxis_title="Lookback (sessions)", yaxis_title="Skip (sessions)")
    show(fig, 420)
    """),
    code("""
    # (h) Who made the money: pnl of each asset in the time-series run (position held x unit pnl).
    r = runs[("time-series", "net")]
    contrib = (r.held * book.pnl).sum().sort_values()
    fig = go.Figure(go.Bar(x=contrib.values, y=contrib.index, orientation="h",
                           marker_color=[COLORS[0] if v >= 0 else COLORS[1] for v in contrib.values],
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(title=f"Profit by asset: {int((contrib > 0).sum())} of {len(contrib)} assets made money "
                            "(synthetic, seeded)", xaxis_title="Total gross pnl (fraction of capital)",
                      yaxis_title="Asset")
    show(fig, 520)
    """),
    md("""
    **What to see.** Both ways of building positions earn the planted trend. The cross-sectional book has the higher
    Sharpe (2.6 against 2.2 net) but earns less (3.6 % a year against 5.1 %) with steadier years; the dotted gross
    lines sit above the solid net lines by the cost of the rolls, 0.2 to 0.3 % a year. The drawdown panel shows the
    flat spells that one Sharpe ratio hides, and the one-year Sharpe swings widely around its average. In the
    heatmap the best cell (126 sessions, no skip, 2.72) is no better than its neighbours: read the grid as a map of
    robustness, not a recommendation; blank cells are combinations where the skip is as long as the lookback.
    All 20 assets made money, from 1.5 % to 16.6 % of capital over the 20 years, because every one has a drift.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. Relationships  *(synthetic, seeded)*

    **Question.** Which markets move first, and when two prices are tied together, how do you trade the gap?

    **Why synthetic.** The planted structure is the answer key: crude leads its products, the oilseed complex has
    its own order, and two series are tied by a hedge ratio that changes halfway through.

    **Reading the figures.** The matrix reads "row leads column by k sessions" and shows only pairs whose Šidák
    p-value is below 1 % (blank = no evidence). The pair figure has the z-score of the spread on top (a trade
    candidate when it leaves the ±2 band) and, below, the hedge ratio: truth, the Kalman filter that adapts, and one
    ratio fitted on the whole sample.
    """),
    code("""
    from commodities_quant.cointegration import hedge_ratio, kalman_hedge
    from commodities_quant.leadlag import lead_lag_matrix


    def ar1(rng, n, phi):
        e, out = rng.standard_normal(n), np.zeros(n)
        for t in range(1, n):
            out[t] = phi * out[t - 1] + e[t]
        return out


    rng = np.random.default_rng(3)
    n = 1500
    oil, soy = ar1(rng, n + 6, 0.3), ar1(rng, n + 6, 0.3)  # two common drivers; row t of a series uses driver[t + 6 - lag]
    noise = lambda: rng.standard_normal(n)  # noqa: E731
    returns = pd.DataFrame({
        "CL": oil[6:] + noise() * 0.6,
        "HO": 0.8 * oil[5:-1] + noise(),  # follows CL by 1 session
        "RB": 0.8 * oil[5:-1] + noise(),
        "ZL": 0.5 * oil[3:-3] + 0.7 * soy[4:-2] + noise(),  # follows CL by 3 and ZS by 2
        "ZS": soy[6:] + noise() * 0.6,
        "ZM": 0.8 * soy[4:-2] + noise(),  # follows ZS by 2
        "SB": noise(),
        "NG": noise(),
    }, index=pd.bdate_range("2015-01-01", periods=n))
    ll = lead_lag_matrix(returns, max_lag=6)
    print(f"{returns.shape[1]} series x {len(returns)} sessions; common rows used: {ll.n}")
    """),
    code("""
    # (i) Who leads whom: best lag per pair, kept where it is significant.
    shown = ll.best_lag.where(ll.pvalue < 0.01)
    labels = shown.map(lambda v: "" if pd.isna(v) else ("0" if v == 0 else f"{v:+.0f}"))
    hover = ll.best_corr.round(3).astype(str) + " (p " + ll.pvalue.map("{:.1e}".format) + ")"
    fig = go.Figure(go.Heatmap(
        z=shown.to_numpy(), x=list(shown.columns), y=list(shown.index), colorscale=SIGNED, zmid=0, zmin=-4, zmax=4,
        text=labels.to_numpy(), texttemplate="%{text}", customdata=hover.to_numpy(), hoverongaps=False,
        colorbar=dict(title="Sessions<br>row leads column"),
        hovertemplate="%{y} leads %{x} by %{z} sessions<br>corr %{customdata}<extra></extra>"))
    fig.update_layout(title="Lead-lag matrix: crude leads its products, soybeans lead meal and oil (synthetic, seeded)",
                      xaxis_title="Follower (column)", yaxis_title="Leader (row)", yaxis_autorange="reversed")
    show(fig, 480)
    """),
    code("""
    # (j) A pair tied by a hedge ratio that changes halfway: z-score of the spread, and three views of the ratio.
    rng = np.random.default_rng(4)
    m = 1000
    x_lv = np.cumsum(rng.standard_normal(m))
    beta_true = np.where(np.arange(m) < m // 2, 1.0, 1.5)
    idx = pd.bdate_range("2019-01-01", periods=m)
    y_ser = pd.Series(beta_true * x_lv + 0.5 * rng.standard_normal(m), index=idx)
    x_ser = pd.Series(x_lv, index=idx)
    kal = kalman_hedge(y_ser, x_ser, delta=1e-4)
    ols = hedge_ratio(y_ser, x_ser, method="ols")
    z = kal["zscore"]
    out = z[z.abs() > 2]
    fig = psub.make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.5, 0.5], vertical_spacing=0.08)
    fig.add_trace(go.Scatter(x=z.index, y=z, mode="lines", line=dict(width=1.2, color=COLORS[0]), showlegend=False,
                             hovertemplate="%{x|%Y-%m-%d}: z %{y:.2f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=out.index, y=out, mode="markers", marker=dict(color=COLORS[1], size=5),
                             name="|z| > 2", showlegend=False, hovertemplate="%{x|%Y-%m-%d}: z %{y:.2f}<extra></extra>"),
                  row=1, col=1)
    for level in (-2, 2):
        fig.add_hline(y=level, line=dict(color=GREY, width=1, dash="dot"), row=1, col=1)
    fig.add_trace(go.Scatter(x=idx, y=beta_true, name="true ratio", line=dict(color=GREY, dash="dot", width=2)),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=idx, y=kal["beta"], name="Kalman (adapts)", line=dict(color=COLORS[0], width=2.4)),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=idx, y=np.full(m, ols.beta.iloc[0]), name=f"one OLS fit ({ols.beta.iloc[0]:.2f})",
                             line=dict(color=COLORS[1], width=2.4, dash="dash")), row=2, col=1)
    fig.update_yaxes(title_text="Spread z-score", row=1, col=1)
    fig.update_yaxes(title_text="Hedge ratio (beta)", row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_layout(title="A pair whose hedge ratio breaks: the Kalman filter follows it, one OLS fit does not "
                            "(synthetic, seeded)", hovermode="x unified")
    show(fig, 560)
    """),
    md("""
    **What to see.** Every planted link appears with the right sign and lag (CL leads HO and RB by 1 session and ZL
    by 3, ZS leads ZM and ZL by 2) and the independent series (SB, NG) stay blank. Two extra cells are indirect
    echoes of a shared driver, not causal links: HO and RB lead ZL by 2 (they follow crude), and ZL and ZM move
    together (lag 0, same soybean driver). In the pair, one regression over the whole sample gives 1.07, close to the
    first half's 1.0 and far from the second's 1.5, so a fixed hedge leaves the spread drifting after the break; the
    filter is at 1.39 a hundred sessions after it and 1.51 by the end.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. Options and risk  *(synthetic, seeded)*

    **Question.** What does the volatility surface of a futures option look like, and how bad can a book of futures
    and options get in a day?

    **Why synthetic.** The surface is built from Black-76 prices with a planted smile, so the SDK has to recover it;
    the risk book is two roots with a seeded fat-tailed (Student-t) history, so the tails are known to be heavy.

    **Reading the figures.** On the left, the implied volatility by log-moneyness `k = ln(K/F)` and time to expiry;
    on the right the smile of each expiry, quotes as dots and the interpolated surface as lines. The risk figure
    has the one-day P&L of the book on the left, with the 99 % VaR of three methods and the historical ES as
    vertical lines, and on the right a 20-day bootstrap fan of cumulative P&L.
    """),
    code("""
    from commodities_quant.options import black76_price, implied_vols
    from commodities_quant.risk import book as risk_book, historical_var, monte_carlo_var, parametric_var, revalue
    from commodities_quant.surface import vol_surface

    DATE = pd.Timestamp("2026-12-08")
    EXPIRIES = {"ZSF27": (pd.Timestamp("2026-12-24"), 1050.0), "ZSH27": (pd.Timestamp("2027-02-19"), 1065.0),
                "ZSK27": (pd.Timestamp("2027-04-23"), 1075.0)}
    ATM = {"ZSF27": 0.24, "ZSH27": 0.22, "ZSK27": 0.21}


    def smile(k, atm, skew=-0.08, curve=0.35):
        return atm + skew * k + curve * k**2


    rows = []
    for contract, (expiry, fwd) in EXPIRIES.items():
        t = (expiry - DATE).days / 365
        for strike in np.round(fwd * np.exp(np.linspace(-0.25, 0.25, 11)), 1):
            vol = smile(np.log(strike / fwd), ATM[contract])
            for kind in ("C", "P"):
                rows.append((DATE, "ZS", contract, expiry, strike, kind,
                             float(black76_price(fwd, strike, t, vol, is_call=kind == "C")), fwd))
    quotes = pd.DataFrame(rows, columns=["base_date", "underlying", "contract", "expiry", "strike", "kind", "price",
                                         "forward"])
    surf = vol_surface(implied_vols(quotes))
    print(f"{len(quotes)} quotes -> {len(surf.expiries)} expiries; arbitrage violations: {len(surf.arbitrage())}")
    """),
    code("""
    # (k) The implied-volatility surface and its smiles.
    kk = np.linspace(-0.25, 0.25, 51)
    tt = np.linspace(float(surf.t.min()), float(surf.t.max()), 30)
    zz = np.array([surf.vol(kk, t) for t in tt])  # rows: expiry, columns: moneyness
    fig = psub.make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "xy"}]], column_widths=[0.55, 0.45],
                             horizontal_spacing=0.04)
    fig.add_trace(go.Surface(x=kk, y=tt, z=zz, colorscale=SEQ, showscale=False,
                             hovertemplate="k %{x:.2f}, t %{y:.2f} y<br>vol %{z:.1%}<extra></extra>"), row=1, col=1)
    for i, (e, t_e, ks, vs) in enumerate(zip(surf.expiries, surf.t, surf.ks, surf.vols, strict=True)):
        label = f"{e:%b %Y}, t = {t_e:.2f} y"
        fig.add_trace(go.Scatter(x=kk, y=surf.vol(kk, float(t_e)), mode="lines", line=dict(color=COLORS[i], width=2.4),
                                 name=label, legendgroup=label), row=1, col=2)
        fig.add_trace(go.Scatter(x=ks, y=vs, mode="markers", marker=dict(color=COLORS[i], size=7), name=label,
                                 legendgroup=label, showlegend=False), row=1, col=2)
    fig.update_scenes(xaxis_title="k", yaxis_title="Expiry (y)", zaxis_title="Implied vol",
                      zaxis_tickformat=".0%")
    fig.update_xaxes(title_text="k = ln(K / F)", row=1, col=2)
    fig.update_yaxes(title_text="Implied vol", tickformat=".0%", row=1, col=2)
    fig.update_layout(title="Implied-volatility surface of ZS options and the smile of each expiry (synthetic, seeded)",
                      hovermode="closest", legend=dict(orientation="h", y=-0.08, yanchor="top"))
    show(fig, 520)
    """),
    code("""
    # (l) One-day P&L of a futures-and-options book, three VaRs, and a 20-day bootstrap fan.
    rng = np.random.default_rng(42)
    hist_days = pd.bdate_range(end="2026-12-08", periods=2000)
    z = rng.standard_t(4, size=(2000, 2)) / np.sqrt(2.0)
    z[:, 1] = 0.4 * z[:, 0] + np.sqrt(1 - 0.4**2) * z[:, 1]
    hist = pd.DataFrame(z * [0.012, 0.02], index=hist_days, columns=["A", "B"])  # daily log returns, Student-t(4)
    exp1, exp2 = hist_days[-1] + pd.Timedelta(days=45), hist_days[-1] + pd.Timedelta(days=120)
    two = risk_book(pd.DataFrame({
        "underlying": ["A", "A", "A", "B", "B"], "kind": ["F", "C", "P", "F", "C"],
        "strike": [np.nan, 10.5, 9.5, np.nan, 75.0], "expiry": [pd.NaT, exp1, exp2, pd.NaT, exp1],
        "quantity": [50_000.0, -100_000.0, 40_000.0, -2_000.0, 3_000.0], "forward": [10.0, 10.0, 10.0, 70.0, 70.0],
        "vol": [np.nan, 0.25, 0.28, np.nan, 0.35],
    }), hist_days[-1], {"A": "US$/bu", "B": "US$/bbl"})
    pnl = np.asarray(revalue(two, hist.to_numpy(), 1, np))  # the book revalued on every historical day
    var = {"historical": historical_var(two, hist, 0.99, 1, 2000), "parametric": parametric_var(two, hist, 0.99, 1, 2000),
           "Monte Carlo": monte_carlo_var(two, hist, 0.99, 1, 2000, n_paths=200_000, device="cpu")}
    # Bootstrap fan: 1,000 paths of 20 days, each day drawn with replacement from the 2,000 historical daily P&Ls.
    draws = np.random.default_rng(7).integers(0, len(pnl), size=(1000, 20))
    fan_paths = np.cumsum(pnl[draws], axis=1)
    band = {q: np.quantile(fan_paths, q, axis=0) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    fig = psub.make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.09,
                             subplot_titles=("One-day P&L (2,000 historical days)", "20-day bootstrap of cumulative P&L"))
    fig.add_trace(go.Histogram(x=pnl, nbinsx=80, marker_color="rgba(37,125,224,0.55)", showlegend=False,
                               hovertemplate="P&L %{x:,.0f}<br>%{y} days<extra></extra>", name="days"), row=1, col=1)
    ymax = float(np.histogram(pnl, bins=80)[0].max())
    lines = [(f"{name} VaR {res.var:,.0f}", res.var, color, "solid")
             for (name, res), color in zip(var.items(), (COLORS[1], COLORS[2], COLORS[6]), strict=True)]
    lines.append((f"historical ES {var['historical'].es:,.0f}", var["historical"].es, COLORS[7], "dash"))
    for label, loss, color, dash in lines:  # one legend entry per risk line: they are too close to label in place
        fig.add_trace(go.Scatter(x=[-loss, -loss], y=[0, ymax], mode="lines", line=dict(color=color, width=2.6, dash=dash),
                                 name=label, hovertemplate=label + "<extra></extra>"), row=1, col=1)
    fig.add_annotation(x=-12000, y=ymax * 0.12, ax=45, ay=0, xref="x", yref="y", showarrow=True, arrowhead=2,
                       text=f"worst day {pnl.min():,.0f}", xanchor="left", font=dict(size=11), bgcolor="white")
    fig.update_xaxes(range=[-12000, 10000], row=1, col=1)  # the body of the distribution; the worst day is off the edge
    day = np.arange(1, 21)
    fig.add_trace(go.Scatter(x=day, y=band[0.95], line=dict(width=0), hoverinfo="skip", showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=day, y=band[0.05], line=dict(width=0), fill="tonexty", fillcolor="rgba(37,125,224,0.18)",
                             name="5-95 %", hoverinfo="skip", showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=day, y=band[0.75], line=dict(width=0), hoverinfo="skip", showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=day, y=band[0.25], line=dict(width=0), fill="tonexty", fillcolor="rgba(37,125,224,0.32)",
                             name="25-75 %", hoverinfo="skip", showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=day, y=band[0.5], line=dict(color=COLORS[0], width=2.6), name="median",
                             showlegend=False, hovertemplate="day %{x}: %{y:,.0f}<extra>median</extra>"), row=1, col=2)
    fig.update_xaxes(title_text="P&L of one day (USD)", row=1, col=1)
    fig.update_yaxes(title_text="Days", row=1, col=1)
    fig.update_xaxes(title_text="Days ahead", row=1, col=2)
    fig.update_yaxes(title_text="Cumulative P&L (USD)", row=1, col=2)
    fig.update_layout(title="Risk of a short-option book: 99 % VaR by three methods and a bootstrap fan "
                            "(synthetic, seeded)", hovermode="closest", legend=dict(orientation="h", y=-0.22, yanchor="top"))
    show(fig, 540)
    print({k: (round(v.var), round(v.es)) for k, v in var.items()})
    """),
    md("""
    **What to see.** The surface is a skewed smile (the planted one): about 28 % at the low-strike wing, 24 % at the
    money and 24 % at the high-strike wing for the nearest expiry, and the nearest expiry is the most expensive. In
    the risk figure the three one-day VaRs (2,900 to 3,400 USD) sit close together while the historical ES (5,500)
    lies far beyond them, because the Student-t history has fatter tails than a normal: the worst day lost 31,500 USD
    against a best day of 8,800. The bootstrap fan opens with the horizon and its median drifts up, as the short
    options earn their time decay; its 5-95 % band is wide (about -9,300 to +11,700 after 20 days) and hides the
    long left tail that the histogram shows.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. Deseasonalization  *(synthetic, seeded)*

    **Question.** What is left of a price once its calendar pattern is removed, and does the curve's shape change
    when the premium of each delivery month is taken out?

    **Why synthetic.** Both patterns are planted, so the figures can be checked against the truth: a random walk with
    two harmonics (and holes in the data), and a corn-like curve with a premium by delivery month.

    **Reading the figures.** The first has three rows: the series as observed, the fitted seasonal against the
    truth, and the series with the seasonal removed. The second shows the loadings of the first three principal
    components of the curve (level, slope, curvature) before (dotted) and after (solid) removing the premium.
    """),
    code("""
    from commodities_quant.contracts import listed_contracts, parse_code
    from commodities_quant.curve_seasonality import seasonal_pca, seasonal_premium
    from commodities_quant.deseasonalize import harmonic_seasonal, seasonal_at
    from commodities_quant.instruments import load_instruments

    rng = np.random.default_rng(1)
    bdays = pd.bdate_range("2015-01-01", periods=6 * 261)
    u = (bdays - pd.Timestamp("2000-01-01")).days.to_numpy() / 365.25
    truth = 0.05 * np.cos(2 * np.pi * u) + 0.03 * np.sin(4 * np.pi * u)
    walk = np.cumsum(0.002 * rng.standard_normal(len(bdays)))
    series = pd.Series(4.0 + walk + truth, index=bdays, name="x")
    keep = (rng.random(len(bdays)) > 0.10) & ~((bdays.year == 2017) & (bdays.month == 3))  # holes, a missing March
    gappy = series[keep]
    sfit = harmonic_seasonal(gappy.to_frame())
    print(f"{len(gappy)} of {len(bdays)} days kept; harmonics chosen by BIC: {int(sfit.harmonics['x'])}")
    """),
    code("""
    # (m) A series, its fitted seasonal against the truth, and the adjusted series.
    seasonal = seasonal_at(sfit, gappy.index)["x"]
    adjusted = gappy - seasonal
    truth_s = pd.Series(truth, index=bdays)[keep]
    fig = psub.make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                             subplot_titles=("Observed (log price)", "Seasonal: fitted against the truth",
                                             "Adjusted = observed - seasonal"))
    fig.add_trace(go.Scatter(x=gappy.index, y=gappy, line=dict(width=1.2, color=COLORS[0]), name="observed",
                             showlegend=False, connectgaps=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=truth_s.index, y=truth_s, line=dict(width=3, color=GREY, dash="dot"), name="truth"),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=seasonal.index, y=seasonal, line=dict(width=1.6, color=COLORS[1]), name="fitted"),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=adjusted.index, y=adjusted, line=dict(width=1.2, color=COLORS[2]), name="adjusted",
                             showlegend=False), row=3, col=1)
    fig.update_yaxes(title_text="Log price", row=1, col=1)
    fig.update_yaxes(title_text="Seasonal (log)", row=2, col=1)
    fig.update_yaxes(title_text="Log price", row=3, col=1)
    fig.update_xaxes(title_text="Date", row=3, col=1)
    fig.update_layout(title="A seasonal hidden in a random walk, found in calendar time despite holes "
                            "(synthetic, seeded)", hovermode="x unified")
    show(fig, 640)
    """),
    code("""
    # (n) Curve PCA: loadings before (dotted) and after (solid) removing the delivery-month premium.
    ZC = load_instruments()["ZC"]
    PLANTED = {3: 0.02, 5: 0.03, 7: 0.01, 9: -0.04, 12: -0.02}  # premium by delivery month (log)


    def simulate_curve(spec, years=4, premium=None, seed=0, noise=0.002, start="2019-01-02"):
        \"\"\"Stored-format history with a planted premium by delivery month (every contract with 0 < tau <= 2).\"\"\"
        premium, g = premium or {}, np.random.default_rng(seed)
        dates = pd.bdate_range(start, periods=261 * years)
        level = 4.6 + np.cumsum(0.01 * g.standard_normal(len(dates)))
        slope = 0.05 + np.cumsum(0.002 * g.standard_normal(len(dates)))
        out = []
        for i, day in enumerate(dates):
            for code in listed_contracts(day.date(), 3 * len(spec.months), spec):
                maturity = pd.Timestamp(spec.maturity(code))
                tau = (maturity - day).days / 365.25
                if 0 < tau <= 2.0:
                    log_price = (level[i] + slope[i] * tau + premium.get(parse_code(code).month, 0.0)
                                 + noise * g.standard_normal())
                    out.append((day, code, maturity, float(np.exp(log_price))))
        return pd.DataFrame(out, columns=["base_date", "contract", "maturity", "last_price"])


    corn = simulate_curve(ZC, premium=PLANTED, seed=0)
    premium_fit = seasonal_premium(corn, ZC)
    pca = seasonal_pca(corn, ZC, premium_fit.premium)
    names = {0: "level", 1: "slope", 2: "curvature"}
    fig = psub.make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.04, subplot_titles=[
        f"{names[i]}: {pca.explained_raw.iloc[i]:.1%} raw, {pca.explained_adjusted.iloc[i]:.1%} adjusted"
        for i in range(3)])
    for i in range(3):
        col = pca.loadings_raw.columns[i]
        sign = np.sign(pca.loadings_adjusted[col].iloc[0] * pca.loadings_raw[col].iloc[0]) or 1.0  # align the signs
        fig.add_trace(go.Scatter(x=pca.tenors, y=sign * pca.loadings_raw[col], mode="lines+markers",
                                 line=dict(color=COLORS[1], dash="dot", width=2.2), name="raw",
                                 showlegend=i == 0, legendgroup="raw"), row=1, col=i + 1)
        fig.add_trace(go.Scatter(x=pca.tenors, y=pca.loadings_adjusted[col], mode="lines+markers",
                                 line=dict(color=COLORS[0], width=2.6), name="deseasonalized",
                                 showlegend=i == 0, legendgroup="adj"), row=1, col=i + 1)
    fig.update_xaxes(title_text="Tenor (years)")
    fig.update_yaxes(title_text="Loading", row=1, col=1)
    fig.update_layout(title="Curve PCA: removing the delivery-month premium trims the curvature factor "
                            "(synthetic, seeded)", hovermode="x unified")
    show(fig, 440)
    print(pd.DataFrame({"raw": pca.explained_raw, "deseasonalized": pca.explained_adjusted}).head(3).round(4))
    """),
    md("""
    **What to see.** The fitted seasonal follows the planted curve through the missing March and the random holes,
    and the adjusted series is the random walk without the yearly wave. In the curve, the first two components
    barely move (94.9 % to 95.3 % and 1.6 % for the second), while the third (curvature) gives up part of its share,
    1.06 % to 0.90 %, once the delivery-month premium is removed, because a fixed tenor picks the premium up as it rolls through the delivery months.
    """),
]


if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "09_gallery.ipynb")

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
    | 1 | Curves and carry | term structures, roll-yield heatmap |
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
    in contango, and the legend gives the front-to-second-month slope. The heatmap shows the annualised roll
    yield (`roll_yield`: positive when the near contract trades above the far one) for every root and week.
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
        dates = pd.Series(sorted(h["base_date"].unique()))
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
    # (b) Annualised roll yield, roots x weeks (positive = backwardation, carry earned by holding the near contract).
    weekly = pd.DataFrame({r: y.set_index("base_date")["roll_yield"].resample("W").mean() for r, y in YIELDS.items()}).T
    weekly = weekly.dropna(how="all")  # a root with no usable pair of prices (SOY in the seed) has no row to show
    bound = float(np.nanquantile(np.abs(weekly.to_numpy()), 0.95))
    fig = go.Figure(go.Heatmap(
        z=weekly.to_numpy(), x=weekly.columns, y=weekly.index, colorscale=SIGNED, zmid=0, zmin=-bound, zmax=bound,
        colorbar=dict(title="Annualised<br>roll yield", tickformat=".0%"), hoverongaps=False,
        hovertemplate="%{y} week of %{x|%Y-%m-%d}<br>%{z:.1%}<extra></extra>"))
    fig.update_layout(title="Roll yield by market and week: where carry is paid (seed data)", xaxis_title="Week",
                      yaxis_title="Root", yaxis_autorange="reversed")
    show(fig, 400)
    """),
    md("""
    **What to see.** Crude oil (median roll yield about +15 % a year) and heating oil are in backwardation in every
    week of the sample, so holding the near contract earned carry. Soybean oil and soybeans sit in contango most
    weeks (negative), and soybean meal hovers near zero. Blank cells are weeks without a usable pair of prices
    (reported, never filled); a root with none at all (SOY in the seed) is left out.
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
    in orange. The second lays the monthly sums as a year x month grid (`seasonal_profile`: the bars on the right
    are the mean across years).
    """),
    code("""
    from commodities_quant.seasonality import seasonal_paths, seasonal_profile

    rng = np.random.default_rng(7)
    days = pd.bdate_range("2010-01-01", "2024-12-31")
    doy = days.day_of_year.to_numpy()
    noise = np.zeros(len(days))
    for t in range(1, len(days)):  # a slow AR(1) wander so that years differ
        noise[t] = 0.985 * noise[t - 1] + rng.normal(0, 0.12)
    # A margin that is lowest in late January and highest in late July (USD per bushel), plus the wander.
    margin = pd.Series(1.6 + 0.9 * np.sin(2 * np.pi * (doy - 120) / 365.25) + noise, index=days, name="margin")
    paths = seasonal_paths(margin, by="dayofyear")
    print(f"{paths.shape[1]} years x {paths.shape[0]} day-of-year buckets")
    """),
    code("""
    # (c) The seasonal path of a crush-like margin, year by year.
    paths_w = paths.ffill()  # carry a path over the days a year has no row (holidays)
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
    month_gain = np.where(days.month == 1, 0.02, np.where(days.month == 7, -0.01, 0.0))  # planted seasonal
    n_in_month = pd.Series(1, index=days).groupby([days.year, days.month]).transform("size").to_numpy()
    increments = pd.Series(month_gain / n_in_month + rng.normal(0, 0.003, len(days)), index=days)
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
]


if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "09_gallery.ipynb")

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
]


if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "09_gallery.ipynb")

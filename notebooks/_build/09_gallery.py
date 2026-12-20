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
]


if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "09_gallery.ipynb")

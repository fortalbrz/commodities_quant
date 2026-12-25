"""Export figures of the executed notebooks to PNG files in ``docs/img`` (for the README and the SDK quick start).

Each notebook already stores its plotly figures in the ``.ipynb``; this renders the chosen ones with headless Chrome
or Edge (no kaleido needed). Chrome is searched in the usual places; set ``CHROME`` to override.

Run from the repo root after ``make notebooks``: ``uv run --group notebooks python scripts/export_doc_figures.py``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat
import plotly.graph_objects as go
import plotly.io as pio

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
WIDTH = 1100
PLOTLY = "application/vnd.plotly.v1+json"

#: output name -> (notebook, index of the figure among the notebook's plotly outputs)
FIGURES = {
    "validation_noise_vs_trend": ("10_validation", 0),
    "validation_pbo": ("10_validation", 5),
    "signals_curve_factors": ("11_commodity_signals", 0),
    "signals_trend_ensemble": ("11_commodity_signals", 3),
    "signals_hmm_regime": ("11_commodity_signals", 5),
    "portfolio_shrinkage": ("12_portfolio", 0),
    "portfolio_risk_parity_hrp": ("12_portfolio", 1),
    "portfolio_vol_target": ("12_portfolio", 2),
    "portfolio_no_trade_band": ("12_portfolio", 3),
    "execution_liquidity_cost": ("13_execution", 0),
    "execution_roll_spreading": ("13_execution", 2),
    "options_bachelier": ("14_option_models", 0),
    "options_american_put": ("14_option_models", 1),
    "options_svi_smiles": ("14_option_models", 2),
    "options_hedged_pnl": ("14_option_models", 4),
    "risk_filtered_var": ("15_risk_models", 0),
    "risk_var_backtest": ("15_risk_models", 1),
    "risk_evt_tail": ("15_risk_models", 2),
    "risk_contributions": ("15_risk_models", 4),
    "risk_student_t": ("15_risk_models", 6),
    "infra_point_in_time": ("16_infrastructure", 0),
    "infra_naive_vs_pit": ("16_infrastructure", 2),
    "infra_universe_membership": ("16_infrastructure", 3),
    "infra_survivorship_bias": ("16_infrastructure", 4),
    "public_cot_shutdown": ("17_public_data", 2),
    "public_br_soy_rain": ("17_public_data", 4),
    "models_regime_out_of_sample": ("18_regimes_and_ml", 0),
    "paper_frictions": ("19_paper", 1),
}


def _browser() -> str:
    env = os.environ.get("CHROME")
    candidates = [env] if env else []
    candidates += [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chrome"),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    raise SystemExit("no Chrome or Edge found; set CHROME to its path")


def _figures(notebook: str) -> list[dict]:
    nb = nbformat.read(ROOT / "notebooks" / f"{notebook}.ipynb", as_version=4)
    return [
        o["data"][PLOTLY] for c in nb.cells if c.cell_type == "code" for o in c.outputs if PLOTLY in o.get("data", {})
    ]


def main() -> None:
    """Render every figure of :data:`FIGURES` to ``docs/img/<name>.png``."""
    browser = _browser()
    OUT.mkdir(exist_ok=True)
    cache: dict[str, list[dict]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, (notebook, index) in FIGURES.items():
            figs = cache.setdefault(notebook, _figures(notebook))
            fig = go.Figure(figs[index])
            height = int(fig.layout.height or 450)
            fig.update_layout(width=WIDTH, height=height, margin={"t": 70})
            page = Path(tmp) / f"{name}.html"
            page.write_text(
                "<html><body style='margin:0;background:#fff'>"
                + pio.to_html(fig, full_html=False, include_plotlyjs=True)
                + "</body></html>",
                encoding="utf-8",
            )
            target = OUT / f"{name}.png"
            subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
                [browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=8000",
                 f"--user-data-dir={Path(tmp) / 'profile'}", f"--window-size={WIDTH},{height + 20}",
                 f"--screenshot={target}", page.as_uri()],
                check=True, capture_output=True, timeout=120,
            )  # fmt: skip
            sys.stdout.write(f"{target.relative_to(ROOT)}  {target.stat().st_size // 1024} KB\n")


if __name__ == "__main__":
    sys.exit(main())

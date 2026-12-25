"""The option-models notebook (14): titled, tagged plotly figures and the numbers its text states."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

PATH = Path(__file__).resolve().parents[1] / "notebooks" / "14_option_models.ipynb"
PLOTLY = "application/vnd.plotly.v1+json"
N_FIGURES = 9


def _outputs(nb):
    return [(c, o) for c in nb.cells if c.cell_type == "code" for o in c.outputs]


def _figures(nb) -> list[dict]:
    return [
        o["data"][PLOTLY]
        for _, o in _outputs(nb)
        if o.output_type in {"display_data", "execute_result"} and PLOTLY in o.get("data", {})
    ]


def _title(fig: dict) -> str:
    title = fig.get("layout", {}).get("title", {})
    return (title.get("text") if isinstance(title, dict) else title) or ""


def _has_axis_title(fig: dict) -> bool:
    layout = fig.get("layout", {})
    axes = [v for k, v in layout.items() if k.startswith(("xaxis", "yaxis")) and isinstance(v, dict)]
    return any((a.get("title") or {}).get("text") for a in axes)


def _results(nb) -> dict[str, str]:
    out: dict[str, str] = {}
    for _, o in _outputs(nb):
        for line in str(o.get("text", "")).splitlines():
            if line.startswith("RESULT "):
                key, _, value = line[7:].partition(" ")
                out[key.rstrip(":")] = value
    return out


@pytest.fixture(scope="module")
def nb():
    assert PATH.exists(), "run `make nb-14`"
    return nbformat.read(PATH, as_version=4)


def test_figures_titled_tagged_with_axis_titles(nb) -> None:
    figs = _figures(nb)
    assert len(figs) >= N_FIGURES
    for fig in figs:
        title = _title(fig)
        assert title.strip()
        assert "synthetic, seeded" in title or "seed data" in title.lower(), title
        assert _has_axis_title(fig), title


def test_no_errors_and_no_private_paths(nb) -> None:
    text = "".join(str(o.get("text", "")) + str(o.get("data", {}).get("text/plain", "")) for _, o in _outputs(nb))
    assert all(o.output_type != "error" for _, o in _outputs(nb))
    assert not re.search(r"[A-Za-z]:\\\\|/Users/|/home/", text)


def test_numbers_the_text_states(nb) -> None:
    r = _results(nb)
    assert float(r["black_nan_share"]) == 1.0  # Black-76 cannot price a negative forward
    assert float(r["iv_roundtrip_err"]) < 1e-8
    assert float(r["lognormal_vol_at_5"]) > 3.0
    assert 0.1 < float(r["lognormal_vol_at_100"]) < 0.2
    assert float(r["premium_zero_rate"]) == 0.0
    assert float(r["premium_max_5pct"]) > 5.0
    assert float(r["baw_tree_gap_pct_strike"]) < 0.1
    assert float(r["fit_rmse_vol_max"]) < 0.005
    assert r["butterfly_all_ok"] == "True"
    assert float(r["calendar_clean"]) == 0.0
    assert float(r["bad_slice_min_g"]) < -0.01
    assert float(r["calendar_violation"]) < -0.001
    assert float(r["good_slices_min_g"]) > 0.0
    assert float(r["final_pnl_real30"]) > 0.0
    assert float(r["zero_cross_vol"]) == pytest.approx(0.20, abs=0.03)
    assert float(r["residual_share"]) < 0.15
    assert float(r["vrp_mean"]) > 0.0
    assert float(r["vrp_top_minus_bottom"]) > 0.05
    assert float(r["corr_signal_vrp"]) > 0.3
    assert float(r["bjs_above_tree_max"]) < 0.01  # a lower bound, up to the tree's own error
    assert float(r["bjs_shortfall_half_year"]) == pytest.approx(0.3, abs=0.05)
    assert float(r["bjs_shortfall_three_years"]) == pytest.approx(0.5, abs=0.06)
    assert float(r["baw_excess_three_years"]) == pytest.approx(0.3, abs=0.05)
    for years, documented in (("0.5", 0.16), ("1.0", 0.21), ("3.0", 0.73)):  # the limits in the docs of bjs_price
        assert 0.05 < float(r[f"bjs_near_worst_{years}y"]) < documented
    assert float(r["bjs_near_worst_3.0y"]) == pytest.approx(0.7, abs=0.05)
    assert float(r["sabr_narrow_rho"]) == pytest.approx(0.5, abs=1e-3)
    assert float(r["sabr_narrow_nu"]) == pytest.approx(0.6, abs=1e-3)
    assert r["sabr_short_ok"] == "True"
    assert r["sabr_long_ok"] == "False"
    assert float(r["sabr_long_min_g"]) < -0.1
    assert float(r["sabr_long_fails_below"]) == pytest.approx(45.0, abs=1.0)
    assert float(r["sabr_rmse_max"]) < 0.005

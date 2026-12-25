"""The risk-models notebook (15): titled, tagged plotly figures and the numbers its text states."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

PATH = Path(__file__).resolve().parents[1] / "notebooks" / "15_risk_models.ipynb"
PLOTLY = "application/vnd.plotly.v1+json"
N_FIGURES = 8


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
    assert PATH.exists(), "run `make nb-15`"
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
    assert float(r["kurtosis"]) > 6  # fat tails
    assert 0.9 < float(r["garch_persistence"]) < 1.0
    assert float(r["var_range_fhs"]) > 3 * float(
        r["var_range_historical"]
    )  # the filtered VaR moves, the window one does not
    assert abs(float(r["exceptions_fhs"]) - float(r["expected_exceptions"])) < 12
    assert float(r["kupiec_fhs"]) > 0.05
    assert float(r["indep_fhs"]) > 0.05
    assert float(r["indep_historical"]) < 0.05  # the window VaR is exceeded in runs
    assert float(r["kupiec_normal"]) < 0.05
    assert float(r["kupiec_ewma"]) < 0.05
    assert float(r["err999_normal"]) < -0.3  # the normal is far too low at 99.9 %
    assert float(r["med_err999_EVT"]) < float(r["med_err999_historical"])
    assert float(r["med_err9995_EVT"]) < float(r["med_err9995_historical"])
    assert 0.0 < float(r["evt_xi"]) < 0.6
    assert float(r["window_pnl"].replace(",", "")) < 0
    assert float(r["window_worst_day"].replace(",", "")) < 0
    assert float(r["shock_pnl"].replace(",", "")) < 0
    assert r["covid_is_nan"] == "True"
    assert float(r["covid_covered_days"]) == 0
    assert float(r["rc_sum_error"]) < 1e-10
    assert float(r["energy_risk_share"]) > float(r["energy_weight"]) + 0.2
    assert 0.5 < float(r["factor_r2"]) < 0.99
    assert float(r["factor_r2_insample"]) > float(r["factor_r2"])
    assert float(r["factor_shares_add"]) == pytest.approx(1.0)
    assert float(r["seed_returns"]) > 300
    assert float(r["seed_methods"]) == 4
    assert float(r["seed_backtests"]) >= 1
    assert 3.5 < float(r["t_nu"]) < 7.0  # planted: 5
    assert float(r["t_loglik_gain"]) > 50
    assert float(r["kupiec_garch_t"]) > 0.05
    assert float(r["exc_garch_t"]) < float(r["exc_normal"])
    assert float(r["reactive_alpha"]) > 0.45  # planted: 0.60
    assert float(r["ccc_vol_ratio_CL"]) > 1.5
    assert float(r["ccc_corr_error"]) < 0.1
    assert float(r["ccc_min_eigenvalue"]) > 0

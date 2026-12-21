"""The portfolio notebook (12): titled, tagged plotly figures and the numbers its text states."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

PATH = Path(__file__).resolve().parents[1] / "notebooks" / "12_portfolio.ipynb"
PLOTLY = "application/vnd.plotly.v1+json"
N_FIGURES = 7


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
    assert PATH.exists(), "run `make nb-12`"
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
    assert float(r["shrink_T60"]) == pytest.approx(0.14, abs=0.02)
    assert float(r["shrink_T1000"]) < 0.02
    assert 0.35 < float(r["gmv_excess_sample_T40"]) < 0.55  # "about 45 % more risk"
    assert 0.05 < float(r["gmv_excess_lw_T40"]) < 0.15  # "about 10 % more"
    assert float(r["rp_asset_risk_spread"]) < 1e-3
    assert float(r["energy_risk_hrp"]) < float(r["energy_risk_risk_parity"]) < float(r["energy_risk_inverse_vol"])
    assert [float(x) for x in r["vol_per_asset"].split()] == pytest.approx([0.044, 0.061], abs=0.002)
    assert [float(x) for x in r["vol_risk"].split()] == pytest.approx([0.105, 0.103], abs=0.005)
    assert [float(x) for x in r["vol_HRP"].split()] == pytest.approx([0.105, 0.103], abs=0.005)
    assert float(r["net_sharpe_best"]) > float(r["net_sharpe_no_band"]) + 0.1
    assert float(r["turnover_cut"]) > 0.5
    assert float(r["max_gross_after"]) <= float(r["gross_cap"]) + 1e-9
    assert float(r["binding_share"]) == pytest.approx(0.10, abs=0.02)
    assert float(r["sharpe_small"]) > 0.1 > float(r["sharpe_large"])
    assert 200 < float(r["capacity_half"]) < 300  # "near 250 million"

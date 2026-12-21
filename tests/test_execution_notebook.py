"""The execution notebook (13): titled, tagged plotly figures and the numbers its text states."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

PATH = Path(__file__).resolve().parents[1] / "notebooks" / "13_execution.ipynb"
PLOTLY = "application/vnd.plotly.v1+json"
N_FIGURES = 6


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
    assert PATH.exists(), "run `make nb-13`"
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
    assert float(r["cost_roll_ratio"]) > 1.3  # the roll row costs more than a mid-cycle row
    assert float(r["cost_max_bp"]) > 2 * float(r["cost_mean_bp"]) * 0.9
    assert float(r["lost_fast"]) > 3 * float(r["lost_slow"])  # fast signals lose most
    assert float(r["cost_ratio_fast"]) > 1.5
    assert float(r["roll_saving_spread"]) == pytest.approx(0.23, abs=0.05)
    assert float(r["roll_saving_spread_and_calendar"]) == pytest.approx(0.52, abs=0.05)
    assert r["turnover_same"] == "True"
    assert float(r["locked_days"]) == 3
    assert float(r["final_stuck"]) < float(r["final_free"]) - 0.05
    assert float(r["brl_return"]) > 0.25 > float(r["usd_return"]) > 0
    assert float(r["fx_drag"]) < -0.1
    assert r["seed_slip_costlier"] == "True"

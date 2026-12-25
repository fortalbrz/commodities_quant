"""The paper account notebook (19): titled, tagged plotly figures and the numbers its text states."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

PATH = Path(__file__).resolve().parents[1] / "notebooks" / "19_paper.ipynb"
PLOTLY = "application/vnd.plotly.v1+json"
N_FIGURES = 5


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
    assert PATH.exists(), "run `make nb-19`"
    return nbformat.read(PATH, as_version=4)


def test_figures_titled_tagged_with_axis_titles(nb) -> None:
    figs = _figures(nb)
    assert len(figs) >= N_FIGURES
    for fig in figs:
        title = _title(fig)
        assert title.strip()
        assert "synthetic, seeded" in title or "seed data" in title.lower(), title
        assert _has_axis_title(fig), title


def test_date_axes_hold_dates(nb) -> None:
    for fig in _figures(nb):
        if "date" in fig["layout"]["xaxis"]["title"]["text"].lower():
            first = fig["data"][0]["x"]
            assert isinstance(first, list), _title(fig)
            assert str(first[0])[:2] in {"19", "20"}, _title(fig)


def test_no_errors_and_no_private_paths(nb) -> None:
    text = "".join(str(o.get("text", "")) + str(o.get("data", {}).get("text/plain", "")) for _, o in _outputs(nb))
    assert all(o.output_type != "error" for _, o in _outputs(nb))
    assert not re.search(r"[A-Za-z]:\\\\|/Users/|/home/", text)


def test_numbers_the_text_states(nb) -> None:
    r = _results(nb)
    assert float(r["largest_daily_difference"]) < 1e-12
    mean, _, error = r["mean_next_day_fill"].partition(" +- ")
    assert abs(float(mean)) < 1.5 < float(error)  # "less than its own error"
    assert float(r["costs_alone"].split()[0]) == pytest.approx(-6, abs=0.5)
    assert float(r["largest_gross"]) < 1.25  # three products at 40 %
    assert float(r["largest_buy_after_stop"]) == 0
    assert float(r["fall_when_stopped"]) >= 0.2
    assert 0 <= float(r["largest_fall_without_stop"]) - float(r["largest_fall"]) < 0.03  # "almost nothing"
    assert float(r["days_added_the_second_time"]) > 50
    assert float(r["days_added_the_third_time"]) == 0
    assert float(r["largest_gross_seed"]) < 0.45
    assert r["whole_contracts"] == "True"

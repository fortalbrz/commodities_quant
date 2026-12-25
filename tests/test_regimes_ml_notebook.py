"""The regimes and ML notebook (18): titled, tagged plotly figures and the numbers its text states."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

PATH = Path(__file__).resolve().parents[1] / "notebooks" / "18_regimes_and_ml.ipynb"
PLOTLY = "application/vnd.plotly.v1+json"
N_FIGURES = 4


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
    assert PATH.exists(), "run `make nb-18`"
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
    assert float(r["fit_rows"]) == 756
    assert float(r["right_out_of_sample"]) > 0.9
    assert float(r["stressed_volatility"]) == pytest.approx(0.03, rel=0.15)
    assert float(r["false_alarms"]) == 2  # "twice in 600 days"
    assert 0 <= float(r["delay_rows"]) <= 25  # "within about a month"
    assert abs(float(r["ic_returns_only"])) < 0.06
    assert float(r["ic_with_driver"]) > 0.15
    assert float(r["first_prediction_row"]) == 756
    assert float(r["seed_fit_rows"]) == 250
    assert float(r["seed_predictions"]) > 50

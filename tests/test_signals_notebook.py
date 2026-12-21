"""The commodity-signals notebook (11): titled, tagged plotly figures and the numbers its text states."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

PATH = Path(__file__).resolve().parents[1] / "notebooks" / "11_commodity_signals.ipynb"
PLOTLY = "application/vnd.plotly.v1+json"
N_FIGURES = 11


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


@pytest.fixture(scope="module")
def nb():
    assert PATH.exists(), "run `make nb-11`"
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


def test_stated_numbers_hold(nb) -> None:
    """The text says: the HMM is right >90 % out of sample, CUSUM is quiet before a shift, ML IC is positive vs ~0."""
    text = "\n".join(str(o.get("data", {}).get("text/plain", "")) + str(o.get("text", "")) for _, o in _outputs(nb))
    hit = re.search(r"filtered state is the true one: (\d+\.\d)%", text)
    assert hit is not None
    assert float(hit.group(1)) > 90.0
    assert "alarms before the shift: 0" in text
    titles = " ".join(_title(f) for f in _figures(nb))
    ic = re.search(r"IC (-?\d\.\d+) in the trend world and (-?\d\.\d+) in noise", titles)
    assert ic is not None
    assert float(ic.group(1)) > 0.05
    assert abs(float(ic.group(2))) < 0.03
    assert "2 of 5 signals produce a result" in titles  # the thin seed: skewness, idio_vol and trend honestly empty


def test_notebook_stays_small(nb) -> None:
    assert PATH.stat().st_size < 8_000_000

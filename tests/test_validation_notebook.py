"""The validation notebook (10): titled, tagged plotly figures and the verdicts its text states."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

PATH = Path(__file__).resolve().parents[1] / "notebooks" / "10_validation.ipynb"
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
    assert PATH.exists(), "run `make nb-10`"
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


def test_stated_verdicts_hold(nb) -> None:
    """The text says: noise is not robust, the trend world is; the short seed sample is not robust either."""
    text = "\n".join(str(o.get("data", {}).get("text/plain", "")) + str(o.get("text", "")) for _, o in _outputs(nb))
    verdicts = re.findall(r"verdict\s+(\w+)\s+(\w+)", text)
    assert verdicts == [("overfit", "robust")], verdicts
    assert "-> verdict: overfit" in text  # the seed data


def test_notebook_stays_small(nb) -> None:
    assert PATH.stat().st_size < 8_000_000

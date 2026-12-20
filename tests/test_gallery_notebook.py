"""The gallery notebook (09): fourteen titled, tagged plotly figures; the generator lives in ``notebooks/_build``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

PATH = Path(__file__).resolve().parents[1] / "notebooks" / "09_gallery.ipynb"
PLOTLY = "application/vnd.plotly.v1+json"
N_FIGURES = 14


def _figures(nb) -> list[dict]:
    """The plotly JSON of every figure output of the code cells, in order."""
    return [
        o["data"][PLOTLY]
        for c in nb.cells
        if c.cell_type == "code"
        for o in c.outputs
        if o.output_type in {"display_data", "execute_result"} and PLOTLY in o.get("data", {})
    ]


def _title(fig: dict) -> str:
    title = fig.get("layout", {}).get("title", {})
    return (title.get("text") if isinstance(title, dict) else title) or ""


def _has_axis_title(fig: dict) -> bool:
    layout = fig.get("layout", {})
    axes = [v for k, v in layout.items() if k.startswith(("xaxis", "yaxis")) and isinstance(v, dict)]
    for scene in (v for k, v in layout.items() if k.startswith("scene") and isinstance(v, dict)):
        axes += [v for k, v in scene.items() if k.endswith("axis") and isinstance(v, dict)]
    if any((a.get("title") or {}).get("text") for a in axes):
        return True
    return any(
        ((t.get("colorbar") or {}).get("title") or {}).get("text") for t in fig.get("data", []) if isinstance(t, dict)
    )


@pytest.fixture(scope="module")
def figures() -> list[dict]:
    assert PATH.exists(), "run `make nb-09`"
    return _figures(nbformat.read(PATH, as_version=4))


def test_has_fourteen_figures(figures) -> None:
    assert len(figures) >= N_FIGURES


def test_every_figure_titled_with_a_titled_axis(figures) -> None:
    for fig in figures:
        assert _title(fig).strip(), fig.get("layout", {}).keys()
        assert _has_axis_title(fig), _title(fig)


def test_data_tags(figures) -> None:
    titles = [_title(f).lower() for f in figures]
    assert all("seed data" in t or "synthetic" in t for t in titles), titles
    assert all("seed data" in t for t in titles[:2]), titles[:2]


def test_figure_json_is_small(figures) -> None:
    assert all(len(json.dumps(f)) < 1_000_000 for f in figures)


def _exec(src: str, ns: dict, name: str) -> list[str]:
    """Run one code cell in ``ns`` and return the figures it showed, as JSON."""
    import plotly.graph_objects as go

    shown: list[str] = []
    original = go.Figure.show
    go.Figure.show = lambda self, *a, **k: shown.append(self.to_json())
    try:
        exec(compile(src, name, "exec"), ns)  # ruff: ignore[exec] - our own notebook, run as a notebook would
    finally:
        go.Figure.show = original
    return shown


def test_each_cell_can_be_rerun_after_run_all() -> None:
    """After Run All, one cell run again alone gives the same figures.

    No section may overwrite a name another section relies on, or draw from a generator another cell advanced.
    """
    nb = nbformat.read(PATH, as_version=4)
    cells = [c.source for c in nb.cells if c.cell_type == "code"]
    ns: dict = {"__name__": "__main__"}
    first = [_exec(src, ns, f"<cell {i}>") for i, src in enumerate(cells)]
    assert sum(map(len, first)) >= N_FIGURES
    for i, src in enumerate(cells):
        again = _exec(src, dict(ns), f"<cell {i} again>")  # a copy of the end state of Run All, one cell at a time
        assert again == first[i], f"cell {i} gives a different result when run again after Run All"

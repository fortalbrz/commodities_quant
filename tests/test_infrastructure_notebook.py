"""The infrastructure notebook (16): titled, tagged plotly figures and the numbers its text states."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

PATH = Path(__file__).resolve().parents[1] / "notebooks" / "16_infrastructure.ipynb"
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
    assert PATH.exists(), "run `make nb-16`"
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
    assert float(r["first_release_bias"]) < -1.0  # first estimates run low
    assert float(r["mean_abs_gap"]) > 1.0  # the look-ahead of reading settled values
    assert float(r["revision_mean"]) > 1.0
    assert float(r["revision_t"]) > 4.0
    assert float(r["revision_up_share"]) > 0.6
    assert float(r["sharpe_naive"]) > float(r["sharpe_pit"]) > 0.0
    assert float(r["hit_naive"]) > float(r["hit_pit"])
    assert float(r["hit_naive"]) > 0.9
    assert float(r["roots_start"]) < float(r["roots_peak"]) > float(r["roots_end"])  # joiners and leavers
    assert float(r["survivors_end"]) == float(r["roots_end"])
    assert float(r["masked_cells"]) > 0
    assert float(r["mean_bias"]) > 2.0  # percentage points a year
    assert float(r["worst_year_bias"]) > float(r["mean_bias"])
    assert float(r["no_delisting_bias"]) == 0.0
    assert float(r["seed_members"]) == 2
    assert float(r["seed_bias_years"]) >= 1

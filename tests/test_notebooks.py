"""Static checks of the committed, executed notebooks (the generators live in ``notebooks/_build``)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))
MAX_BYTES = 8 * 1024 * 1024
#: Strings that would leak a local machine path into a committed notebook.
PRIVATE = re.compile(r"[A-Za-z]:\\\\Users\\\\|[A-Za-z]:/Users/|/users/|/home/", re.IGNORECASE)

pytestmark = pytest.mark.skipif(not NOTEBOOKS, reason="no notebook committed yet")


@pytest.fixture(params=NOTEBOOKS, ids=[p.name for p in NOTEBOOKS])
def notebook(request: pytest.FixtureRequest) -> tuple[Path, object]:
    path: Path = request.param
    return path, nbformat.read(path, as_version=4)


def _code_cells(nb) -> list:
    return [c for c in nb.cells if c.cell_type == "code"]


def test_valid_and_executed(notebook) -> None:
    path, nb = notebook
    nbformat.validate(nb)
    cells = _code_cells(nb)
    assert cells, path.name
    assert all(c.execution_count is not None for c in cells), f"{path.name} has unexecuted cells"


def test_no_error_outputs(notebook) -> None:
    path, nb = notebook
    errors = [o for c in _code_cells(nb) for o in c.outputs if o.output_type == "error"]
    assert not errors, f"{path.name}: {[e.get('ename') for e in errors]}"


def test_size_and_setup_cell(notebook) -> None:
    path, nb = notebook
    assert path.stat().st_size < MAX_BYTES
    assert "find_root" in _code_cells(nb)[0].source


def test_no_private_paths(notebook) -> None:
    path, _ = notebook
    match = PRIVATE.search(path.read_text(encoding="utf-8"))
    assert match is None, f"{path.name} contains a local path near {match.group(0)!r}"

"""Shared helpers for the notebook generators in this folder.

A generator lists cells with :func:`md` and :func:`code` (the first code cell is :data:`SETUP_CELL`) and calls
:func:`build`, which writes the ``.ipynb`` and, unless ``--no-exec`` is given, executes it headless with nbclient in the
repository root so the outputs are stored in the file. Every feature ships a notebook (AGENTS.md).

Run from the repo root: ``make nb-01`` or ``uv run --group notebooks python notebooks/_build/01_data_layer.py``.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat import NotebookNode

ROOT = Path(__file__).resolve().parents[2]

#: First code cell of every notebook: project root, offline/live switch, plotly template, log capture, scratch dir.
SETUP_CELL = r'''
# --- Setup: project root, imports, plotly template, offline/live switch, log capture, scratch dir ---------------
import contextlib
import datetime as dt
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio


def find_root(start: Path | None = None) -> Path:
    """Repo root: the nearest parent holding pyproject.toml and src/commodities_quant (from notebooks/ or the root)."""
    here = Path(start or Path.cwd()).resolve()
    for p in (here, *here.parents):
        if (p / "pyproject.toml").is_file() and (p / "src" / "commodities_quant").is_dir():
            return p
    raise RuntimeError(f"repo root not found above {here}")


ROOT = find_root()
DATA, FIX = ROOT / "data", ROOT / "tests" / "fixtures"
try:
    import commodities_quant  # installed (editable) in the project venv
except ImportError:  # fallback: run straight from a checkout
    sys.path.insert(0, str(ROOT / "src"))
    import commodities_quant

# Live cells (real HTTP) stay OFF unless NOTEBOOK_LIVE=1 is exported before starting Jupyter / VS Code.
LIVE = os.environ.get("NOTEBOOK_LIVE", "").lower() in {"1", "true", "yes"}

try:
    pio.renderers.default = os.environ.get("COMMODITIES_QUANT_NB_RENDERER", "notebook_connected")
except ValueError:
    pio.renderers.default = "json"

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
pio.templates["cq"] = go.layout.Template(
    layout=dict(
        colorway=COLORS,
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color="#191919"),
        title=dict(x=0.0, xanchor="left", font=dict(size=18)),
        margin=dict(l=70, r=30, t=80, b=55),
        hoverlabel=dict(font_size=12, bgcolor="white"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0.0),
    )
)
pio.templates.default = "plotly_white+cq"
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)


def show(fig: go.Figure, height: int = 480) -> None:
    """Render a figure with the notebook defaults (fixed height, no plotly logo)."""
    fig.update_layout(height=height)
    fig.show(config={"displaylogo": False, "responsive": True})


def scrub(text: str) -> str:
    """Hide machine-specific paths in printed output (scratch dir -> <tmp>, repo -> <repo>; case-insensitive)."""
    for path, tag in ((TMP, "<tmp>"), (ROOT, "<repo>")):
        for variant in (str(path).replace("\\", "\\\\"), str(path), path.as_posix()):
            text = re.sub(re.escape(variant), tag, text, flags=re.IGNORECASE)
    return text


@contextlib.contextmanager
def captured_logs(level: int = logging.INFO):
    """Collect the log lines of the ``commodities_quant`` logger tree so a cell can print them next to its result."""
    lines: list[str] = []

    class _Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(scrub(f"{record.levelname:<7} {record.name}: {record.getMessage()}"))

    lg = logging.getLogger("commodities_quant")
    handler, old = _Handler(level), (lg.level, lg.propagate)
    lg.addHandler(handler)
    lg.setLevel(level)
    lg.propagate = False
    try:
        yield lines
    finally:
        lg.removeHandler(handler)
        lg.setLevel(old[0])
        lg.propagate = old[1]


# The package is a library: it only emits log records. Cells collect them with captured_logs().
logging.getLogger("commodities_quant").addHandler(logging.NullHandler())

# Everything this notebook WRITES goes here, never into data/.
TMP = Path(tempfile.mkdtemp(prefix="cq_nb_"))
print(f"package    : {Path(commodities_quant.__file__).parent.relative_to(ROOT)} {commodities_quant.__version__}")
print(f"scratch dir: <tmp>/{TMP.name}  (fresh on every run)")
print(f"LIVE       : {LIVE}  (set NOTEBOOK_LIVE=1 to enable the guarded network cells)")
'''


def md(text: str) -> NotebookNode:
    """A markdown cell (dedented, stripped).

    Args:
        text: Markdown source.

    Returns:
        The cell.
    """
    return nbformat.v4.new_markdown_cell(textwrap.dedent(text).strip("\n"))


def code(src: str) -> NotebookNode:
    """A code cell (dedented, stripped).

    Args:
        src: Python source.

    Returns:
        The cell.
    """
    return nbformat.v4.new_code_cell(textwrap.dedent(src).strip("\n"))


def build(cells: list[NotebookNode], path: Path, *, execute: bool = True, timeout: int = 300) -> Path:
    """Write the notebook (nbformat v4, kernel ``python3``), executing it first in the repository root.

    ``--no-exec`` on the command line skips execution.

    Args:
        cells: Cells in order; the first code cell should be :data:`SETUP_CELL`.
        path: Destination ``.ipynb``.
        execute: Execute before saving.
        timeout: Per-cell timeout in seconds.

    Returns:
        ``path``.
    """
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells = list(cells)
    for i, cell in enumerate(nb.cells):
        cell["id"] = f"c{i:03d}"
    if execute and "--no-exec" not in sys.argv[1:]:
        NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.validate(nb)
    nbformat.write(nb, path)
    errors = sum(1 for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error")
    sys.stdout.write(f"{path.name}: {len(nb.cells)} cells, {path.stat().st_size / 1e6:.2f} MB, {errors} error outputs\n")
    return path

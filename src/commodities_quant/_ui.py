"""Rich output of the command line: console, tables, message styles and a spinner (private; used by ``cli.py``).

On a terminal output is coloured and tables are boxed. Anywhere else (a pipe, a file, a test runner) it is plain:
no escape codes, Markdown tables, and a :data:`PIPE_WIDTH`-column page so nothing is wrapped or truncated.
Data and user text is always printed as :class:`rich.text.Text`, never parsed as Rich markup.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import math
from collections.abc import Generator, Mapping
from typing import Any

import numpy as np
import pandas as pd
from rich import box
from rich.console import Console, RenderableType
from rich.table import Table
from rich.text import Text

#: Page width used when the output is not a terminal (wide enough that no table or line is wrapped).
PIPE_WIDTH = 200
#: Style of each kind of message.
STYLES = {"ok": "green", "warn": "yellow", "problem": "bold red", "info": "", "error": "bold red"}


def console(stderr: bool = False) -> Console:
    """A console on stdout (or stderr) for this call; the streams are looked up now, so test runners are honoured.

    Args:
        stderr: Write to stderr.

    Returns:
        The console: the terminal's width on a terminal, :data:`PIPE_WIDTH` elsewhere.
    """
    con = Console(stderr=stderr, highlight=False, soft_wrap=True)
    if not con.is_terminal:
        con = Console(stderr=stderr, highlight=False, soft_wrap=True, width=PIPE_WIDTH)
    return con


def _cell(value: Any, floatfmt: str) -> str:
    """One value as table text: ``nan`` for missing, dates without a midnight time, floats with ``floatfmt``."""
    if value is None or value is pd.NaT:
        return "nan"
    if isinstance(value, (pd.Timestamp, dt.datetime)):
        stamp = pd.Timestamp(value)
        return str(stamp.date()) if stamp == stamp.normalize() else str(stamp)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return "nan" if math.isnan(value) else floatfmt.format(value)
    return str(value)


def table(frame: pd.DataFrame, title: str | None = None, floatfmt: str = "{:.4g}") -> Table:
    """A frame as a Rich table (index left out; reset it first to keep it).

    Args:
        frame: Rows to show.
        title: Optional title above the table.
        floatfmt: Format of float cells.

    Returns:
        The table: numeric columns right-aligned, text left-aligned.
    """
    boxed = console().is_terminal
    out = Table(
        title=title,
        box=box.SIMPLE_HEAD if boxed else box.MARKDOWN,
        header_style="bold cyan" if boxed else "",
        title_style="bold" if boxed else "",
        show_edge=not boxed,
    )
    for name in frame.columns:
        numeric = pd.api.types.is_numeric_dtype(frame[name]) and not pd.api.types.is_bool_dtype(frame[name])
        out.add_column(str(name), justify="right" if numeric else "left", overflow="fold")
    for row in frame.itertuples(index=False, name=None):
        out.add_row(*(Text(_cell(v, floatfmt)) for v in row))
    return out


def kv_table(mapping: Mapping[str, Any], title: str | None = None, floatfmt: str = "{:.4g}") -> Table:
    """Key / value pairs as a two-column table (e.g. performance statistics).

    Args:
        mapping: Names and values.
        title: Optional title above the table.
        floatfmt: Format of float values.

    Returns:
        The table.
    """
    frame = pd.DataFrame({"statistic": list(mapping), "value": [_cell(v, floatfmt) for v in mapping.values()]})
    out = table(frame, title=title, floatfmt=floatfmt)
    out.columns[1].justify = "right"
    return out


def show(renderable: RenderableType) -> None:
    """Print a renderable (a table) on stdout.

    Args:
        renderable: What to print.
    """
    console().print(renderable, soft_wrap=False)  # soft wrap collapses tables; the page width keeps them whole


def _say(kind: str, message: str, stderr: bool = False) -> None:
    console(stderr).print(Text(message, style=STYLES[kind]))


def ok(message: str) -> None:
    """A success line (``wrote ...``, ``fetched ...``) on stdout, green.

    Args:
        message: The text, printed as is.
    """
    _say("ok", message)


def warn(message: str) -> None:
    """A warning line (failed sessions, skipped assets, notes) on stdout, yellow.

    Args:
        message: The text, printed as is.
    """
    _say("warn", message)


def problem(message: str) -> None:
    """A line explaining why nothing was done (exit 1) on stdout, red.

    Args:
        message: The text, printed as is.
    """
    _say("problem", message)


def info(message: str) -> None:
    """A plain line on stdout.

    Args:
        message: The text, printed as is.
    """
    _say("info", message)


def error(message: str) -> None:
    """An argument or configuration error (exit 2) on stderr: ``error: <message>``, red.

    Args:
        message: The text, printed as is.
    """
    _say("error", f"error: {message}", stderr=True)


@contextlib.contextmanager
def status(message: str) -> Generator[None, None, None]:
    """A spinner with ``message`` on stderr while the block runs; nothing when stderr is not a terminal.

    Args:
        message: What is being done.

    Yields:
        Nothing.
    """
    con = console(stderr=True)
    if not con.is_terminal:
        yield
        return
    with con.status(Text(message), spinner="line"):
        yield

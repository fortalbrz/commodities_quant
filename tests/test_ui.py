"""Rich output helpers of the command line (``_ui``)."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rich")
from rich.console import Console

from commodities_quant import _ui


def _render(renderable, width: int = 200) -> str:
    out = io.StringIO()
    Console(file=out, width=width, color_system=None, legacy_windows=False).print(renderable)
    return out.getvalue()


def test_table_cells() -> None:
    frame = pd.DataFrame(
        {
            "base_date": pd.to_datetime(["2026-12-07", "2026-12-08 10:30"], format="ISO8601"),
            "contract": ["ZSF27", None],
            "price": [1254.75, np.nan],
            "n": np.array([3, 40], dtype=np.int64),
            "when": [pd.NaT, pd.Timestamp("2027-01-14")],
        }
    )
    table = _ui.table(frame, title="ZS")
    text = _render(table)
    assert "2026-12-07 " in text
    assert "2026-12-08 10:30:00" in text
    assert "1255" in text  # default float format {:.4g}
    assert text.count("nan") == 3  # missing price, missing contract, NaT
    assert "2027-01-14" in text
    justify = {c.header: c.justify for c in table.columns}
    assert justify["price"] == justify["n"] == "right"
    assert justify["contract"] == "left"
    assert "1254.75" in _render(_ui.table(frame, floatfmt="{:.2f}"))


def test_markup_is_not_interpreted(capsys) -> None:
    text = _render(_ui.table(pd.DataFrame({"name": ["[bold]x[/bold]", "[api]"]})))
    assert "[bold]x[/bold]" in text
    assert "[api]" in text
    for say in (_ui.ok, _ui.warn, _ui.problem, _ui.info):
        say("install [api] then [red]go[/red]")
    _ui.error("needs the [api] extra")
    captured = capsys.readouterr()
    assert captured.out.count("install [api] then [red]go[/red]") == 4
    assert "error: needs the [api] extra" in captured.err


def test_wide_table_not_truncated(capsys) -> None:
    legs = "-1 bu ZS, +44 lb ZM, +11 lb ZL, " * 2  # a row of ~120 columns: wider than 80, narrower than the page
    _ui.show(_ui.table(pd.DataFrame({"name": ["crush"], "legs": [legs], "title": ["Board crush " * 3]})))
    out = capsys.readouterr().out
    assert legs.strip() in out
    assert "..." not in out
    assert "\u2026" not in out


def test_console_width_when_not_a_terminal() -> None:
    assert _ui.console().width == _ui.PIPE_WIDTH == 200
    assert _ui.console(stderr=True).width == 200


def test_messages_plain_when_piped(capsys) -> None:
    _ui.ok("wrote 3 rows to " + "x" * 250)
    _ui.show(_ui.kv_table({"sharpe": 0.123456, "n_days": 354, "note": None}, title="stats"))
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "wrote 3 rows to " + "x" * 250 in out  # never wrapped
    assert "0.1235" in out
    assert "354" in out


def test_status_noop_when_not_a_terminal(capsys) -> None:
    with _ui.status("working"):
        print("inside")  # ruff: ignore[print] - the block writes to stdout
    captured = capsys.readouterr()
    assert captured.out == "inside\n"
    assert "working" not in captured.err


def test_ascii_only_output(capsys) -> None:
    _ui.show(_ui.table(pd.DataFrame({"a": [1.0], "b": ["x"]})))
    _ui.warn("careful")
    assert capsys.readouterr().out.isascii()


def test_terminal_output_is_styled(monkeypatch) -> None:
    out = io.StringIO()
    monkeypatch.setattr(_ui, "console", lambda stderr=False: Console(file=out, force_terminal=True, width=100,
                                                                     color_system="standard"))  # fmt: skip
    monkeypatch.setattr(_ui, "_tty", lambda con: True)
    with _ui.status("working"):
        _ui.ok("wrote 1 row")
    _ui.show(_ui.table(pd.DataFrame({"a": [1.5]})))
    text = out.getvalue()
    assert "\x1b[" in text  # coloured
    assert "wrote 1 row" in text


def test_table_wider_than_the_page_not_folded(capsys) -> None:
    frame = pd.DataFrame({f"long_column_name_{i}": [-0.0053214567] for i in range(14)})
    _ui.show(_ui.table(frame))
    lines = capsys.readouterr().out.splitlines()
    assert any("long_column_name_13" in line for line in lines)  # one header line, nothing folded
    assert sum("-0.005321" in line for line in lines) == 1


def test_log_and_spinner_share_the_stderr_console() -> None:
    handler = _ui.log_handler()
    assert handler.console is _ui.stderr_console()


def test_error_without_prefix(capsys) -> None:
    _ui.error("needs the api extra", prefix=False)
    assert capsys.readouterr().err.strip() == "needs the api extra"


def test_force_color_keeps_the_pipe_layout(monkeypatch, capsys) -> None:
    monkeypatch.setenv("FORCE_COLOR", "1")  # Jupyter kernels export it to every subprocess
    _ui._STDERR.clear()
    assert _ui.console().width == _ui.PIPE_WIDTH
    frame = pd.DataFrame({f"long_column_name_{i}": [-0.0053214567] for i in range(14)})
    _ui.show(_ui.table(frame))
    with _ui.status("working"):
        pass
    captured = capsys.readouterr()
    assert sum("long_column_name_13" in line for line in captured.out.splitlines()) == 1
    assert "working" not in captured.err
    _ui._STDERR.clear()


def test_nullable_dtype_missing_values_render_as_nan() -> None:  # post-merge review of cli-rich
    frame = pd.DataFrame({"x": pd.array([1.5, pd.NA], dtype="Float64"), "n": pd.array([pd.NA, 2], dtype="Int64")})
    text = _render(_ui.table(frame))
    assert text.count("nan") == 2
    assert "<NA>" not in text

"""Tests for the command-line shell."""

import pytest
from typer.testing import CliRunner

from commodities_quant import __version__
from commodities_quant.cli import app, main

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == f"commodities-quant {__version__}"


def test_no_arguments_prints_help() -> None:
    result = runner.invoke(app, [])
    assert result.exit_code == 0
    assert "--version" in result.stdout


def test_main_runs_the_app(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["commodities-quant", "--version"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0

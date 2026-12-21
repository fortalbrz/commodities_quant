"""Services and commands for vintages and the survivorship-aware universe."""

from __future__ import annotations

import pandas as pd
import pytest
from typer.testing import CliRunner

from commodities_quant import ConfigError, services
from commodities_quant.cli import app

runner = CliRunner()


@pytest.fixture
def cfg(seeded, tmp_path):
    return tmp_path / "config.toml"


@pytest.fixture
def vint_file(tmp_path):
    path = tmp_path / "stocks.csv"
    pd.DataFrame(
        {
            "observed": ["2020-01-31", "2020-01-31", "2020-02-29", "2020-02-29"],
            "vintage": ["2020-02-15", "2020-03-15", "2020-03-15", "2020-04-15"],
            "value": [100.0, 104.0, 110.0, 108.0],
        }
    ).to_csv(path, index=False)
    return path


@pytest.fixture
def uni_file(tmp_path):
    path = tmp_path / "universe.csv"
    pd.DataFrame(
        {
            "root": ["ZS", "ZM", "ZL"],
            "listed": [None, None, "2026-06-01"],
            "delisted": [None, "2026-10-01", None],
            "reason": ["", "stopped trading", ""],
        }
    ).to_csv(path, index=False)
    return path


def test_vintage_run_reads_as_of_a_day_and_summarises_revisions(vint_file) -> None:
    run = services.vintage_run(vint_file, when="2020-03-20")
    assert run.known.tolist() == [104.0, 110.0]
    assert run.stats.n == 2
    assert run.when == pd.Timestamp("2020-03-20")
    assert services.vintage_run(vint_file).when == pd.Timestamp("2020-04-15")  # default: the latest vintage
    with pytest.raises(ConfigError):
        services.vintage_run(vint_file.with_name("missing.csv"))


def test_universe_run_lists_members_survivors_and_the_bias_on_stored_roots(seeded, uni_file) -> None:
    run = services.universe_run(uni_file, settings=seeded, roots=["ZS", "ZM", "ZL"], when="2026-11-01")
    assert run.members == ["ZL", "ZS"]
    assert run.survivors == ["ZL", "ZS"]
    assert run.bias is not None
    assert not run.bias.table.empty
    plain = services.universe_run(uni_file, when="2026-05-01")
    assert plain.members == ["ZM", "ZS"]  # ZL is not listed yet
    assert plain.bias is None
    with pytest.raises(ConfigError, match="settings"):
        services.universe_run(uni_file, roots=["ZS"])


def test_commands(cfg, vint_file, uni_file) -> None:
    out = runner.invoke(app, ["vintages", str(vint_file), "--as-of", "2020-03-20"])
    assert out.exit_code == 0, out.output
    assert "104" in out.output
    assert "revision" in out.output.lower()
    out = runner.invoke(
        app,
        ["universe", str(uni_file), "--as-of", "2026-11-01", "--roots", "ZS", "--roots", "ZM", "--config", str(cfg)],
    )
    assert out.exit_code == 0, out.output
    assert "ZS" in out.output
    assert runner.invoke(app, ["vintages", "nothing.csv"]).exit_code == 2
    assert runner.invoke(app, ["universe", "nothing.csv"]).exit_code == 2

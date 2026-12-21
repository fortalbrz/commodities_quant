"""Portfolio sizing, no-trade bands and gross limit through the backtest service, CLI and HTTP route."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from commodities_quant import ConfigError, api, services
from commodities_quant.cli import app

runner = CliRunner()
ARGS = {"lookback": 42, "vol_window": 20, "cov_window": 40}


@pytest.fixture
def cfg(seeded, tmp_path):
    return tmp_path / "config.toml"


@pytest.fixture
def client(seeded) -> TestClient:
    return TestClient(api.create_app(seeded), raise_server_exceptions=False)


def test_default_sizing_is_unchanged(seeded) -> None:
    base = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], **ARGS)
    explicit = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], sizing="per_asset", buffer=0.0, **ARGS)
    assert base.result is not None
    assert explicit.result is not None
    pd.testing.assert_frame_equal(base.result.frame, explicit.result.frame)


@pytest.mark.parametrize("sizing", ["equal", "inverse_vol", "risk_parity", "hrp"])
def test_portfolio_sizing_runs_and_differs_from_per_asset(seeded, sizing) -> None:
    base = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], **ARGS)
    run = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], sizing=sizing, **ARGS)
    assert base.result is not None
    assert run.result is not None
    assert run.stats is not None
    assert run.result.frame["net"].notna().any()
    assert not np.allclose(run.result.frame["gross"].fillna(0), base.result.frame["gross"].fillna(0))


def test_buffer_cuts_turnover_and_gross_limit_binds(seeded) -> None:
    free = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], sizing="risk_parity", **ARGS)
    held = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], sizing="risk_parity", buffer=0.3, **ARGS)
    capped = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], sizing="risk_parity", max_gross=0.5, **ARGS)
    assert free.result is not None
    assert held.result is not None
    assert capped.result is not None
    assert held.result.frame["turnover"].sum() < free.result.frame["turnover"].sum()
    assert capped.result.held.abs().sum(axis=1).max() <= 0.5 + 1e-9


def test_argument_errors(seeded) -> None:
    with pytest.raises(ConfigError, match="sizing"):
        services.backtest_run(seeded, "momentum", ["ZS"], sizing="kelly")
    with pytest.raises(ConfigError, match="band"):
        services.backtest_run(seeded, "momentum", ["ZS"], buffer=1.5)
    with pytest.raises(ConfigError, match="max_gross"):
        services.backtest_run(seeded, "momentum", ["ZS"], max_gross=-1.0)


def test_cli_and_api_accept_the_portfolio_options(seeded, cfg, client) -> None:
    out = runner.invoke(
        app,
        ["backtest", "momentum", "ZS", "ZC", "--lookback", "42", "--vol-window", "20", "--cov-window", "40",
         "--sizing", "hrp", "--buffer", "0.2", "--max-gross", "3", "--config", str(cfg)],
    )  # fmt: skip
    assert out.exit_code == 0, out.output
    bad = runner.invoke(app, ["backtest", "momentum", "ZS", "--sizing", "kelly", "--config", str(cfg)])
    assert bad.exit_code == 2
    ok = client.post(
        "/v1/backtest",
        json={"signal": "momentum", "assets": ["ZS", "ZC"], "sizing": "hrp", "buffer": 0.2, "max_gross": 3.0, **ARGS},
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["stats"] is not None
    assert (
        client.post("/v1/backtest", json={"signal": "momentum", "assets": ["ZS"], "sizing": "kelly"}).status_code == 422
    )

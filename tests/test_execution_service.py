"""Roll spreading, limit locks and slippage through the backtest service, CLI and HTTP route."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from commodities_quant import ConfigError, api, services
from commodities_quant.cli import app

runner = CliRunner()
ARGS = {"lookback": 42, "vol_window": 20}


@pytest.fixture
def cfg(seeded, tmp_path):
    return tmp_path / "config.toml"


@pytest.fixture
def client(seeded) -> TestClient:
    return TestClient(api.create_app(seeded), raise_server_exceptions=False)


def test_defaults_are_unchanged(seeded) -> None:
    base = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], **ARGS)
    same = services.backtest_run(
        seeded, "momentum", ["ZS", "ZC"], roll_days=1, roll_cost=1.0, limit_pct=None, slip_sigma=0.0, **ARGS
    )
    assert base.result is not None
    assert same.result is not None
    assert base.result.frame.equals(same.result.frame)


def test_slippage_and_roll_cost_change_the_cost_not_the_gross(seeded) -> None:
    base = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], **ARGS)
    slip = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], slip_sigma=0.2, **ARGS)
    cheap = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], roll_cost=0.0, **ARGS)
    assert base.result is not None
    assert slip.result is not None
    assert cheap.result is not None
    np.testing.assert_allclose(slip.result.frame["gross"], base.result.frame["gross"])
    assert slip.result.frame["cost"].sum() > base.result.frame["cost"].sum()
    assert cheap.result.frame["cost"].sum() <= base.result.frame["cost"].sum()


def test_limit_pct_locks_positions_on_limit_days(seeded) -> None:
    base = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], **ARGS)
    tight = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], limit_pct=0.001, **ARGS)  # nearly every day locks
    assert base.result is not None
    assert tight.result is not None
    assert tight.result.frame["turnover"].sum() < base.result.frame["turnover"].sum()


def test_argument_errors(seeded) -> None:
    with pytest.raises(ConfigError, match="roll_days"):
        services.backtest_run(seeded, "momentum", ["ZS"], roll_days=0)
    with pytest.raises(ConfigError, match="limit"):
        services.backtest_run(seeded, "momentum", ["ZS"], limit_pct=-0.05)
    with pytest.raises(ConfigError, match="slip"):
        services.backtest_run(seeded, "momentum", ["ZS"], slip_sigma=-1.0)


def test_cli_and_api_accept_the_execution_options(seeded, cfg, client) -> None:
    out = runner.invoke(
        app,
        ["backtest", "momentum", "ZS", "ZC", "--lookback", "42", "--vol-window", "20", "--roll-days", "3",
         "--roll-cost", "0.5", "--limit-pct", "0.07", "--slip-sigma", "0.1", "--config", str(cfg)],
    )  # fmt: skip
    assert out.exit_code == 0, out.output
    ok = client.post(
        "/v1/backtest",
        json={"signal": "momentum", "assets": ["ZS", "ZC"], "roll_days": 3, "roll_cost": 0.5, "limit_pct": 0.07,
              "slip_sigma": 0.1, **ARGS},
    )  # fmt: skip
    assert ok.status_code == 200, ok.text
    assert client.post("/v1/backtest", json={"signal": "momentum", "assets": ["ZS"], "roll_days": 0}).status_code == 422

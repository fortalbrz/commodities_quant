"""The price-derived commodity factors through the backtest service, CLI and HTTP route."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from commodities_quant import ConfigError, api, services
from commodities_quant.backtest import backtest
from commodities_quant.cli import app
from commodities_quant.continuous import continuous_series
from commodities_quant.panel import asset_panel
from commodities_quant.signals import idio_vol, skewness, trend_ensemble, ts_sign, vol_target
from commodities_quant.storage import load_history

runner = CliRunner()


@pytest.fixture
def cfg(seeded, tmp_path):
    return tmp_path / "config.toml"


@pytest.fixture
def client(seeded) -> TestClient:
    return TestClient(api.create_app(seeded), raise_server_exceptions=False)


def _panel(seeded):
    return asset_panel(
        {r: continuous_series(load_history(seeded.history_path(r)), seeded.spec(r)) for r in ("ZS", "ZC")}
    )


def _expected(seeded, score_fn, vol_window: int = 20):
    panel = _panel(seeded)
    pos = vol_target(ts_sign(score_fn(panel)), panel, target=0.10, window=vol_window)
    return backtest(pos, panel, {"ZS": 2e-4, "ZC": 2e-4})


@pytest.mark.parametrize(
    ("name", "score_fn"),
    [
        ("skewness", lambda p: skewness(p, 21)),
        ("idio_vol", lambda p: idio_vol(p, 21)),
        ("trend", lambda p: trend_ensemble(p).forecast),
    ],
)
def test_backtest_run_runs_the_new_signals_like_the_library(seeded, name, score_fn) -> None:
    run = services.backtest_run(seeded, name, ["ZS", "ZC"], lookback=21, vol_window=20)
    assert run.result is not None
    pd.testing.assert_frame_equal(run.result.frame, _expected(seeded, score_fn).frame)


def test_new_signals_are_listed_and_unknown_ones_still_fail(seeded) -> None:
    assert {"skewness", "idio_vol", "trend"} <= set(services.SIGNALS)
    with pytest.raises(ConfigError, match="trend"):
        services.backtest_run(seeded, "nope", ["ZS"])


def test_cli_backtest_accepts_the_new_signals(seeded, cfg) -> None:
    out = runner.invoke(
        app, ["backtest", "skewness", "ZS", "ZC", "--lookback", "21", "--vol-window", "20", "--config", str(cfg)]
    )
    assert out.exit_code == 0, out.output
    bad = runner.invoke(app, ["backtest", "nope", "ZS", "--config", str(cfg)])
    assert bad.exit_code == 2
    assert "idio_vol" in bad.output


def test_api_backtest_accepts_the_new_signals(client) -> None:
    ok = client.post(
        "/v1/backtest", json={"signal": "idio_vol", "assets": ["ZS", "ZC"], "lookback": 21, "vol_window": 20}
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["signal"] == "idio_vol"

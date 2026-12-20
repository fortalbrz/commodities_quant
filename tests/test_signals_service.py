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
from commodities_quant.signals import trend_ensemble, vol_target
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


def _expected(seeded, name, vol_window: int = 20):
    from commodities_quant.services import factor_positions

    panel = _panel(seeded)
    pos = factor_positions(name, panel, window=21, target=0.10, vol_window=vol_window)
    return backtest(pos, panel, {"ZS": 2e-4, "ZC": 2e-4})


@pytest.mark.parametrize("name", ["skewness", "idio_vol", "trend"])
def test_backtest_run_runs_the_new_signals_like_the_library(seeded, name) -> None:
    run = services.backtest_run(seeded, name, ["ZS", "ZC"], lookback=21, vol_window=20)
    assert run.result is not None
    pd.testing.assert_frame_equal(run.result.frame, _expected(seeded, name).frame)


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


# --- review fixes --------------------------------------------------------------------------------------------------


def _four_roots():
    import numpy as np

    rng = np.random.default_rng(0)
    days = pd.bdate_range("2015-01-05", periods=400)
    return asset_panel({f"R{i}": pd.DataFrame({"base_date": days, "ret": rng.normal(0, 0.01, 400)}) for i in range(4)})


def test_cross_sectional_factors_are_ranked_not_signed() -> None:
    """idio_vol is never positive: a sign bet would be 'short everything'. Positions must have both signs."""
    from commodities_quant.services import factor_positions

    panel = _four_roots()
    for name in ("idio_vol", "skewness"):
        pos = factor_positions(name, panel, window=63, target=0.10, vol_window=20).to_numpy()
        finite = pos[pd.notna(pos)]
        assert (finite > 0).any(), name
        assert (finite < 0).any(), name


def test_trend_positions_keep_the_forecast_size() -> None:
    from commodities_quant.services import factor_positions

    panel = _four_roots()
    pos = factor_positions("trend", panel, window=0, target=0.10, vol_window=20)
    expected = vol_target(trend_ensemble(panel).forecast / 10.0, panel, target=0.10, window=20)
    pd.testing.assert_frame_equal(pos, expected)

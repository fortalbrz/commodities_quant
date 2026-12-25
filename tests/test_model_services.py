"""Regimes and the ridge signal on stored data: services, the ``ml`` backtest signal, commands and routes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from commodities_quant import ConfigError, DataNotFoundError, api, cli, services
from commodities_quant.config import Settings, load_settings
from commodities_quant.model_services import fit_window, ml_report, regime_report
from commodities_quant.panel import asset_panel
from commodities_quant.parameters import load_parameters
from commodities_quant.storage import save_history
from tests.conftest import seasonal_history

runner = CliRunner()


@pytest.fixture(scope="module")
def stored(tmp_path_factory) -> Settings:
    """Two roots with two years of synthetic curves, and one with too little."""
    home: Path = tmp_path_factory.mktemp("models")
    (home / "config.toml").write_text('data_dir = "data"\n', encoding="utf-8")
    settings = load_settings(home / "config.toml")
    for seed, root in enumerate(("ZS", "ZC")):
        assert save_history(seasonal_history(settings.spec(root), years=2, seed=seed), settings.history_path(root))
    short = seasonal_history(settings.spec("ZM"), years=1, seed=5)
    keep = sorted(short["base_date"].unique())[:120]
    assert save_history(short[short["base_date"].isin(keep)].reset_index(drop=True), settings.history_path("ZM"))
    return settings


def _two_regimes(n: int = 1200, seed: int = 0) -> tuple[pd.Series, np.ndarray]:
    rng = np.random.default_rng(seed)
    stressed = (np.arange(n) // 100) % 3 == 2
    days = pd.bdate_range("2019-01-01", periods=n)
    return pd.Series(rng.normal(0, np.where(stressed, 0.03, 0.01)), index=days), stressed


# --- window ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("rows", "window"), [(5000, 756), (1008, 756), (1007, 503), (600, 300), (400, 250), (90, 250)])
def test_fit_window(rows: int, window: int) -> None:
    got, note = fit_window(rows)
    assert got == window
    assert bool(note) == (rows < 1008)


# --- regimes ---------------------------------------------------------------------------------------------------------


def test_regimes_are_found_out_of_sample() -> None:
    returns, stressed = _two_regimes()
    run = regime_report(returns, "X")
    assert run.fit_rows == 756
    assert run.note == ""
    called = run.result.prob[1].to_numpy() > 0.5
    late = np.arange(len(returns)) >= 756
    assert (called == stressed)[late].mean() > 0.9
    states = run.states
    assert list(states.columns) == ["mean", "volatility", "expected_days", "in_sample", "out_of_sample"]
    assert states.loc[1, "volatility"] == pytest.approx(0.03 * 252**0.5, rel=0.15)
    assert states["in_sample"].sum() == pytest.approx(1.0)
    assert states["out_of_sample"].sum() == pytest.approx(1.0)
    assert states.loc[1, "out_of_sample"] == pytest.approx(called[late].mean())
    assert run.as_of == returns.index[-1]


def test_a_regime_does_not_depend_on_later_rows() -> None:
    returns, _ = _two_regimes()
    changed = returns.copy()
    changed.iloc[1000:] *= -5.0
    a, b = regime_report(returns, "X"), regime_report(changed, "X")
    pd.testing.assert_frame_equal(a.result.prob.iloc[:1000], b.result.prob.iloc[:1000])
    pd.testing.assert_frame_equal(a.shifts.iloc[:1000], b.shifts.iloc[:1000])


def test_regime_service(stored) -> None:
    run = services.regime_run(stored, "zs")
    assert run.asset == "ZS"
    assert "short" in run.note
    assert run.result.prob.iloc[-1].sum() == pytest.approx(1.0)
    explicit = services.regime_run(stored, "ZS", n_states=3, fit_rows=300)
    assert explicit.fit_rows == 300
    assert explicit.note == ""
    assert len(explicit.states) == 3
    few = services.regime_run(stored, "ZM")
    assert "250" in few.note
    assert few.states["volatility"].isna().all()
    with pytest.raises(DataNotFoundError):
        services.regime_run(stored, "CL")
    with pytest.raises(ConfigError):
        services.regime_run(stored, "ZS", n_states=9)


# --- machine learning ------------------------------------------------------------------------------------------------


def test_ml_service(stored) -> None:
    run = services.ml_run(stored, ["ZS", "ZC", "CL"])
    assert run.assets == ["ZS", "ZC"]
    assert "CL" in run.skipped
    assert "short" in run.note
    assert run.lookbacks == (5, 21, 63)
    first = run.pred.dropna(how="all").index[0]
    assert run.first_prediction == first
    assert run.pred.index.get_loc(first) == run.train_rows
    assert run.pred.iloc[-1].notna().all()  # the newest day has a signal
    assert len(run.latest) == 2


def test_ml_with_stored_features(stored) -> None:
    run = services.ml_run(stored, ["ZS", "ZC"], features=["carry"])
    assert run.result is not None
    assert "carry" in run.result.coef.columns
    with pytest.raises(ConfigError, match="unknown feature"):
        services.ml_run(stored, ["ZS"], features=["moon"])
    with pytest.raises(DataNotFoundError, match="fetch-data cot"):
        services.ml_run(stored, ["ZS"], features=["hedging"])


def test_ml_without_enough_rows(stored) -> None:
    run = services.ml_run(stored, ["ZM"])
    assert run.first_prediction is None
    assert run.pred.isna().all().all()
    empty = services.ml_run(stored, ["CL"])
    assert empty.result is None
    assert empty.assets == []


def test_ml_signal_trades_only_out_of_sample_and_never_looks_ahead(stored) -> None:
    run = services.backtest_run(stored, "ml", ["ZS", "ZC"])
    assert run.result is not None
    frame = run.result.frame
    start = services.ml_run(stored, ["ZS", "ZC"]).first_prediction
    assert start is not None
    dates = pd.to_datetime(frame["base_date"])
    assert (frame.loc[dates <= start, "gross"] == 0).all()
    assert frame.loc[dates > start, "turnover"].sum() > 0
    fixed = services.backtest_run(stored, "ml", ["ZS", "ZC"], lookback=300)
    assert fixed.result is not None
    assert not fixed.result.frame["gross"].equals(frame["gross"])


@pytest.mark.parametrize("own", [{"horizon": 20}, {"step": 21}, {"alpha": 0.001}, {"features": ["carry"]}])
def test_the_ml_signal_takes_its_parameters_from_the_configuration(stored, own) -> None:
    changed = replace(stored, parameters=load_parameters({"ml": own}))
    plain, _, _ = services.signal_positions(stored, "ml", ["ZS", "ZC"])
    other, _, _ = services.signal_positions(changed, "ml", ["ZS", "ZC"])
    assert plain is not None
    assert other is not None
    assert np.nansum(other.abs()) > 0
    assert not other.equals(plain)


def test_ml_prediction_ignores_the_future() -> None:
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2021-01-01", periods=700)
    raw = {a: rng.normal(0, 0.01, 700) for a in "AB"}
    frames = {a: pd.DataFrame({"base_date": days, "ret": v}) for a, v in raw.items()}
    before = ml_report(asset_panel(frames)).pred
    late = np.arange(700) > 600
    frames = {a: pd.DataFrame({"base_date": days, "ret": np.where(late, 0.05, v)}) for a, v in raw.items()}
    after = ml_report(asset_panel(frames)).pred
    pd.testing.assert_frame_equal(before.iloc[:601], after.iloc[:601])


# --- commands and routes ----------------------------------------------------------------------------------------------


def test_commands(stored) -> None:
    cfg = ["--config", str(stored.source)]
    shown = runner.invoke(cli.app, ["regime", "ZS", *cfg])
    assert shown.exit_code == 0, shown.output
    assert "out of sample" in shown.output
    assert "short" in shown.output
    assert runner.invoke(cli.app, ["regime", "ZM", *cfg]).exit_code == 1
    assert runner.invoke(cli.app, ["regime", "CL", *cfg]).exit_code == 1
    assert runner.invoke(cli.app, ["regime", "ZS", "--states", "9", *cfg]).exit_code == 2
    assert runner.invoke(cli.app, ["regime", "NOPE", *cfg]).exit_code == 2
    ml = runner.invoke(cli.app, ["ml", "ZS", "ZC", "--feature", "carry", *cfg])
    assert ml.exit_code == 0, ml.output
    assert "information coefficient" in ml.output
    assert "carry" in ml.output
    assert runner.invoke(cli.app, ["ml", "ZM", *cfg]).exit_code == 1
    assert runner.invoke(cli.app, ["ml", "CL", *cfg]).exit_code == 1
    assert runner.invoke(cli.app, ["ml", "ZS", "--feature", "moon", *cfg]).exit_code == 2
    assert runner.invoke(cli.app, ["ml", "ZS", "--feature", "hedging", *cfg]).exit_code == 1


def test_routes(stored) -> None:
    http = TestClient(api.create_app(stored), raise_server_exceptions=False)
    got = http.post("/v1/regime", json={"asset": "ZS"})
    assert got.status_code == 200
    body = got.json()
    assert body["asset"] == "ZS"
    assert len(body["states"]) == 2
    assert "daily" not in body
    full = http.post("/v1/regime", json={"asset": "ZS", "include_daily": True}).json()
    assert set(full["daily"][0]) == {"date", "p0", "p1", "in_sample", "shift"}
    assert http.post("/v1/regime", json={"asset": "ZM"}).json()["states"][0]["volatility"] is None
    assert http.post("/v1/regime", json={"asset": "CL"}).status_code == 404
    assert http.post("/v1/regime", json={"asset": "ZS", "n_states": 9}).status_code == 422
    ml = http.post("/v1/ml", json={"assets": ["ZS", "ZC"], "include_daily": True})
    assert ml.status_code == 200
    body = ml.json()
    assert {"ic", "rank_ic", "hit_rate", "r2_oos", "n_obs"} <= set(body["out_of_sample"])
    assert set(body["latest"]) == {"ZS", "ZC"}
    assert body["daily"]
    assert http.post("/v1/ml", json={"assets": ["ZS"], "features": ["moon"]}).status_code == 422
    assert http.post("/v1/ml", json={"assets": ["ZS"], "features": ["hedging"]}).status_code == 404
    nothing = http.post("/v1/ml", json={"assets": ["CL"]}).json()
    assert nothing["out_of_sample"] is None

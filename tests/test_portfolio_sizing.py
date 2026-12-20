"""Correlation-aware sizing: positions whose book volatility is the target, weights from a risk method."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.backtest import backtest
from commodities_quant.panel import AssetPanel, asset_panel
from commodities_quant.portfolio import covariance_at, portfolio_positions
from commodities_quant.signals import ts_sign, vol_target


def _panel(sd=(0.01, 0.02, 0.01, 0.01), rho_first_two=0.0, n=1500, seed=0) -> AssetPanel:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2012-01-02", periods=n)
    z = rng.normal(size=(n, len(sd)))
    if len(sd) > 1:
        z[:, 1] = rho_first_two * z[:, 0] + np.sqrt(1 - rho_first_two**2) * z[:, 1]
    frames = {f"A{i}": pd.DataFrame({"base_date": days, "ret": s * z[:, i]}) for i, s in enumerate(sd)}
    return asset_panel(frames)


def _long(panel: AssetPanel) -> pd.DataFrame:
    return pd.DataFrame(1.0, index=panel.pnl.index, columns=panel.pnl.columns)


@pytest.mark.parametrize("method", ["equal", "inverse_vol", "risk_parity", "hrp"])
def test_book_volatility_equals_the_target_at_every_rebalance(method) -> None:
    panel = _panel(rho_first_two=0.8)
    pos = portfolio_positions(_long(panel), panel, method=method, target=0.10, window=252, step=21)
    for row in (300, 700, 1400):
        cov = covariance_at(panel, 21 * (row // 21), window=252)  # the covariance of the rebalance that governs `row`
        p = pos.iloc[row].to_numpy()
        assert np.sqrt(252 * p @ cov.to_numpy() @ p) == pytest.approx(0.10, rel=1e-9), method


def test_realised_volatility_tracks_the_target_where_vol_target_undershoots() -> None:
    panel = _panel(sd=(0.01,) * 6, n=3000, seed=1)  # six uncorrelated assets
    ours = backtest(portfolio_positions(_long(panel), panel, method="equal", target=0.10), panel)
    theirs = backtest(vol_target(ts_sign(_long(panel)), panel, target=0.10), panel)
    vol = lambda r: float(r.frame["net"].iloc[400:].std() * np.sqrt(252))  # ruff: ignore[lambda-assignment]
    assert vol(ours) == pytest.approx(0.10, rel=0.15)
    assert vol(theirs) < 0.07  # the per-asset target split by count leaves uncorrelated books well under target


def test_inverse_vol_weights_show_in_the_positions() -> None:
    panel = _panel(sd=(0.01, 0.02), n=800)
    pos = portfolio_positions(_long(panel), panel, method="inverse_vol", window=252, step=21).iloc[-1]
    assert pos["A0"] / pos["A1"] == pytest.approx(2.0, rel=0.3)  # the calmer asset is sized up, estimated vol is noisy


def test_signs_and_forecast_size_are_respected() -> None:
    panel = _panel(n=600)
    sig = _long(panel)
    sig["A1"] = -1.0
    sig["A2"] = 0.5
    pos = portfolio_positions(sig, panel, method="equal", window=252, step=21).dropna()
    assert (pos["A1"] < 0).all()
    assert (pos["A0"] > 0).all()
    ratio = (pos["A2"] / pos["A0"]).to_numpy()
    np.testing.assert_allclose(ratio, 0.5, rtol=1e-9)


def test_point_in_time_short_sample_and_untraded_rows() -> None:
    panel = _panel(n=900, seed=2)
    full = portfolio_positions(_long(panel), panel, method="risk_parity", step=21)
    cut = asset_panel(
        {
            str(c): pd.DataFrame({"base_date": panel.pnl.index[:600], "ret": panel.pnl[c].to_numpy()[:600]})
            for c in panel.pnl
        }
    )
    short = portfolio_positions(_long(cut), cut, method="risk_parity", step=21)
    pd.testing.assert_frame_equal(full.iloc[:600], short)
    assert short.iloc[:100].isna().all().all()  # warm-up: half a window of history
    tiny = _panel(n=40)
    assert portfolio_positions(_long(tiny), tiny).isna().all().all()


def test_one_asset_and_an_all_nan_asset() -> None:
    panel = _panel(sd=(0.01,), n=600)
    pos = portfolio_positions(_long(panel), panel, method="hrp", target=0.10, window=252, step=21).dropna()
    expected = 0.10 / (0.01 * np.sqrt(252))
    np.testing.assert_allclose(pos["A0"].to_numpy(), expected, rtol=0.25)  # a single asset is just vol targeting
    days = pd.bdate_range("2012-01-02", periods=600)
    rng = np.random.default_rng(0)
    frames = {
        "A": pd.DataFrame({"base_date": days, "ret": rng.normal(0, 0.01, 600)}),
        "B": pd.DataFrame({"base_date": days, "ret": rng.normal(0, 0.01, 600)}),
        "DEAD": pd.DataFrame({"base_date": days, "ret": np.nan}),
    }
    p2 = asset_panel(frames)
    out = portfolio_positions(_long(p2), p2, method="risk_parity")
    assert out["DEAD"].isna().all()
    assert out[["A", "B"]].iloc[400:].notna().all().all()


def test_argument_errors() -> None:
    panel = _panel(n=300)
    sig = _long(panel)
    with pytest.raises(ConfigError, match="method"):
        portfolio_positions(sig, panel, method="nope")
    with pytest.raises(ConfigError, match="target"):
        portfolio_positions(sig, panel, target=0.0)
    with pytest.raises(ConfigError, match="step"):
        portfolio_positions(sig, panel, step=0)
    with pytest.raises(ConfigError, match="window"):
        portfolio_positions(sig, panel, window=1)

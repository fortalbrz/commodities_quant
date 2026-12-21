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


def _mixed_panel(n=1500, seed=7, spread_sd=0.5, dead_zero=False) -> AssetPanel:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2012-01-02", periods=n)
    frames = {
        "ROOT": pd.DataFrame({"base_date": days, "ret": rng.normal(0, 0.01, n)}),
        "SPR": pd.DataFrame({"base_date": days, "ret": rng.normal(0, spread_sd, n)}),
    }
    if dead_zero:
        frames["Z"] = pd.DataFrame({"base_date": days, "ret": 0.0})
    return asset_panel(frames)


def test_review_mixed_units_keep_the_book_at_target() -> None:
    """A price-unit spread must not drag the root's variance towards the average (shrink the correlation, not mu*I)."""
    panel = _mixed_panel()
    pos = portfolio_positions(_long(panel), panel, method="risk_parity", target=0.10, window=252, step=21)
    cov = covariance_at(panel, 21 * (1000 // 21), window=252)
    p = pos.iloc[1000].to_numpy()
    assert np.sqrt(252 * p @ cov.to_numpy() @ p) == pytest.approx(0.10, rel=1e-9)
    true = np.diag([0.01**2, 0.5**2])
    contrib = p * (true @ p)
    assert contrib[0] / contrib.sum() == pytest.approx(0.5, abs=0.1)  # equal risk under the TRUE covariance


def test_review_constant_pnl_asset_gets_no_position() -> None:
    panel = _mixed_panel(spread_sd=0.01, dead_zero=True)
    pos = portfolio_positions(_long(panel), panel, method="risk_parity", window=252, step=21).iloc[600:]
    assert (pos["Z"].isna() | (pos["Z"] == 0)).all()
    assert pos[["ROOT", "SPR"]].notna().all().all()


def test_review_forecast_size_over_time_is_kept() -> None:
    panel = _panel(sd=(0.01,), n=600)
    small = portfolio_positions(_long(panel) * 0.001, panel, method="equal", window=252, step=21).dropna()
    full = portfolio_positions(_long(panel), panel, method="equal", window=252, step=21).dropna()
    np.testing.assert_allclose(small["A0"].to_numpy(), 0.001 * full["A0"].to_numpy(), rtol=1e-9)


def test_review_hedge_leverage_is_capped() -> None:
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2012-01-02", periods=800)
    base = rng.normal(0, 0.01, 800)
    frames = {
        "A": pd.DataFrame({"base_date": days, "ret": base}),
        "B": pd.DataFrame({"base_date": days, "ret": base + rng.normal(0, 1e-4, 800)}),
    }
    panel = asset_panel(frames)
    sig = pd.DataFrame({"A": 1.0, "B": -1.0}, index=panel.pnl.index)
    pos = portfolio_positions(sig, panel, method="equal", window=252, step=21).dropna()
    assert pos.abs().sum(axis=1).max() <= 10.0 + 1e-9
    loose = portfolio_positions(sig, panel, method="equal", window=252, step=21, max_leverage=3.0).dropna()
    assert loose.abs().sum(axis=1).max() <= 3.0 + 1e-9
    with pytest.raises(ConfigError, match="max_leverage"):
        portfolio_positions(sig, panel, max_leverage=0.0)

"""Delta-hedged P&L attribution and the variance risk premium."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.option_models import delta_hedged_pnl, iv_minus_rv, variance_risk_premium
from commodities_quant.options import black76_greeks, black76_price


def _path(daily_vol: float, n: int = 63, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100.0 * np.exp(np.cumsum(np.r_[0.0, rng.normal(0.0, daily_vol, n)]))


def test_attribution_adds_up_and_the_residual_is_third_order() -> None:
    f = _path(0.01)
    t = np.linspace(0.25, 0.25 - 63 / 252, f.size)
    out = delta_hedged_pnl(f, 100.0, t, 0.16, is_call=True)
    total = out["gamma"] + out["theta"] + out["vega"] + out["residual"]
    np.testing.assert_allclose(total, out["pnl"], atol=1e-12)
    assert np.sum(np.abs(out["residual"])) < 0.15 * np.sum(np.abs(out["gamma"]))
    assert np.all(out["vega"] == 0)  # constant implied vol
    assert out["pnl"].shape == (f.size - 1,)


def test_a_long_option_wins_when_realised_vol_beats_implied() -> None:
    f = _path(0.02, n=126, seed=3)  # about 32 % realised
    t = np.linspace(0.5, 0.0 + 1e-3, f.size)
    rich = delta_hedged_pnl(f, f[0], t, 0.15)  # implied 15 %: cheap option
    dear = delta_hedged_pnl(f, f[0], t, 0.60)  # implied 60 %: dear option
    assert rich["pnl"].sum() > 0 > dear["pnl"].sum()
    # the premium paid for theta is the same sign story as the gamma gain
    assert rich["gamma"].sum() > -rich["theta"].sum()
    assert dear["gamma"].sum() < -dear["theta"].sum()


def test_vega_term_follows_the_implied_vol_path() -> None:
    f = np.full(5, 100.0)
    t = np.linspace(0.5, 0.49, 5)
    sigma = np.array([0.2, 0.21, 0.22, 0.23, 0.24])
    out = delta_hedged_pnl(f, 100.0, t, sigma)
    assert np.all(out["vega"] > 0)
    assert out["vega"].sum() == pytest.approx(out["pnl"].sum() - out["theta"].sum(), rel=0.05)


def test_puts_and_dollar_value_match_a_direct_revaluation() -> None:
    f = _path(0.012, n=20, seed=5)
    t = np.linspace(0.3, 0.3 - 20 / 252, f.size)
    out = delta_hedged_pnl(f, 95.0, t, 0.25, is_call=False)
    v = black76_price(f, 95.0, t, 0.25, 0.0, False)
    delta = black76_greeks(f, 95.0, t, 0.25, 0.0, False)["delta"]
    np.testing.assert_allclose(out["pnl"], np.diff(v) - delta[:-1] * np.diff(f), atol=1e-12)


def test_attribution_argument_errors() -> None:
    with pytest.raises(ConfigError, match="length"):
        delta_hedged_pnl(np.ones(5), 1.0, np.ones(4) * 0.1, 0.2)
    with pytest.raises(ConfigError, match="two"):
        delta_hedged_pnl(np.ones(1), 1.0, np.ones(1) * 0.1, 0.2)
    with pytest.raises(ConfigError, match="decreas"):
        delta_hedged_pnl(np.ones(3) * 100, 100.0, np.array([0.1, 0.2, 0.3]), 0.2)


def _series(n: int = 400, daily: float = 0.01, seed: int = 1) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0, daily, n), index=pd.bdate_range("2020-01-01", periods=n))


def test_iv_minus_rv_uses_only_returns_up_to_the_row() -> None:
    r = _series()
    iv = pd.Series(0.2, index=r.index)
    base = iv_minus_rv(iv, r, window=21)
    bumped = r.copy()
    bumped.iloc[300] = 0.5  # a future shock must not change earlier values
    after = iv_minus_rv(iv, bumped, window=21)
    pd.testing.assert_series_equal(base.iloc[:300], after.iloc[:300])
    assert base.iloc[:20].isna().all()
    assert base.iloc[21] == pytest.approx(0.2 - r.iloc[1:22].std(ddof=1) * np.sqrt(252))


def test_variance_risk_premium_is_positive_when_implied_exceeds_the_realised_forward() -> None:
    r = _series(daily=0.01)  # realised about 16 %
    iv = pd.Series(0.25, index=r.index)
    vrp = variance_risk_premium(iv, r, horizon=21)
    assert vrp.dropna().mean() == pytest.approx(0.25**2 - 0.01**2 * 252, abs=0.006)
    assert vrp.iloc[-21:].isna().all()  # the horizon is incomplete there
    assert vrp.iloc[0] == pytest.approx(0.25**2 - 252 * np.mean(r.iloc[1:22] ** 2))


def test_vrp_argument_errors_and_misaligned_index() -> None:
    r = _series()
    with pytest.raises(ConfigError, match="window"):
        iv_minus_rv(pd.Series(0.2, index=r.index), r, window=1)
    with pytest.raises(ConfigError, match="horizon"):
        variance_risk_premium(pd.Series(0.2, index=r.index), r, horizon=0)
    short = pd.Series(0.2, index=r.index[:100])
    assert len(iv_minus_rv(short, r, window=21)) == 100  # aligned on the iv dates

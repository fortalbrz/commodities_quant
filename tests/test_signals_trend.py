"""Carver-style trend ensemble: EWMAC rules, forecast scalars, forecast-diversification multiplier."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.backtest import backtest
from commodities_quant.panel import AssetPanel, asset_panel
from commodities_quant.performance import performance
from commodities_quant.signals import TrendForecast, trend_ensemble, vol_target


def _world(trend: float, seed: int = 0, n_assets: int = 6, n: int = 2500) -> AssetPanel:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2010-01-04", periods=n)
    frames = {}
    for i in range(n_assets):
        mean = np.zeros(n)
        if trend:
            shocks = rng.normal(0, trend * 0.012 * np.sqrt(1 - 0.985**2), n)
            for t in range(1, n):
                mean[t] = 0.985 * mean[t - 1] + shocks[t]
        frames[f"A{i}"] = pd.DataFrame({"base_date": days, "ret": mean + rng.normal(0, 0.012, n)})
    return asset_panel(frames)


def _sharpe(panel: AssetPanel, forecast: pd.DataFrame) -> float:
    pos = vol_target(forecast / 10.0, panel, target=0.10, window=60)
    return performance(backtest(pos, panel, dict.fromkeys(panel.pnl.columns, 2e-4))).sharpe


def test_forecast_is_capped_and_rules_are_scaled_to_ten() -> None:
    panel = _world(0.08)
    res = trend_ensemble(panel)
    assert isinstance(res, TrendForecast)
    assert res.forecast.abs().max().max() <= 20.0 + 1e-12
    assert set(res.rules) == {"ewmac_8_32", "ewmac_16_64", "ewmac_32_128", "ewmac_64_256"}
    for name, rule in res.rules.items():
        late = rule.iloc[800:].abs().stack().mean()
        assert 8.0 < late < 11.0, (name, late)  # mean |forecast| near 10 (the cap trims a little)


def test_fdm_is_between_one_and_the_cap_and_is_one_for_near_identical_rules() -> None:
    res = trend_ensemble(_world(0.08), speeds=((8, 32), (16, 64), (32, 128), (64, 256)))
    fdm = res.fdm.dropna()
    assert len(fdm) > 1000
    assert fdm.between(1.0 - 1e-9, 2.5 + 1e-9).all()
    twin = trend_ensemble(_world(0.08), speeds=((8, 32), (8, 33)))  # almost the same rule twice: nothing to diversify
    assert twin.fdm.dropna().max() < 1.01


def test_planted_trend_earns_and_noise_does_not() -> None:
    trend, noise = _world(0.10, seed=1), _world(0.0, seed=1)
    assert _sharpe(trend, trend_ensemble(trend).forecast) > 1.0
    assert _sharpe(noise, trend_ensemble(noise).forecast) < 0.7


def test_trend_is_point_in_time() -> None:
    panel = _world(0.08, n=900)
    full = trend_ensemble(panel, speeds=((8, 32), (16, 64)))
    last = panel.pnl.index[600]
    cut = asset_panel(
        {
            str(c): pd.DataFrame({"base_date": panel.pnl.index[:601], "ret": panel.pnl[c].to_numpy()[:601]})
            for c in panel.pnl
        }
    )
    short = trend_ensemble(cut, speeds=((8, 32), (16, 64)))
    pd.testing.assert_frame_equal(full.forecast.loc[:last], short.forecast)
    pd.testing.assert_series_equal(full.fdm.loc[:last], short.fdm)


def test_short_sample_is_nan_not_an_error() -> None:
    res = trend_ensemble(_world(0.08, n=100))
    assert res.forecast.isna().all().all()
    assert res.fdm.isna().all()


def test_invalid_speeds() -> None:
    panel = _world(0.0, n=300)
    for bad in ((), ((32, 8),), ((0, 4),), ((8, 8),), ((8, 32), (8, 32))):
        with pytest.raises(ConfigError, match="speeds"):
            trend_ensemble(panel, speeds=bad)
    with pytest.raises(ConfigError, match="cap"):
        trend_ensemble(panel, cap=0.0)


def test_fdm_uses_the_rows_where_every_rule_exists() -> None:
    """Slow rules start ~220 rows later: the correlation must come from the common cells only (review fix)."""
    res = trend_ensemble(_world(0.0, seed=3, n_assets=4, n=1500), speeds=((8, 32), (64, 256)))
    names = list(res.rules)
    stack = np.stack([res.rules[n].to_numpy() for n in names], axis=-1)  # (T, N, 2)
    common = np.isfinite(stack).all(axis=-1)
    first = int(np.flatnonzero(res.fdm.notna().to_numpy())[0])
    for t in (first, first + 100, 1200):
        cells = stack[: t + 1][common[: t + 1]]
        corr = (cells.T @ cells) / np.sqrt(np.outer((cells**2).sum(axis=0), (cells**2).sum(axis=0)))
        assert res.fdm.iloc[t] == pytest.approx(min(1.0 / np.sqrt(corr.sum() / 4.0), 2.5), rel=1e-9)


def test_min_rows_counts_rows_not_cells() -> None:
    """12 assets x 46 rows is 552 cells but only 46 rows: no forecast before 252 usable rows (review fix)."""
    res = trend_ensemble(_world(0.08, seed=2, n_assets=12, n=300))
    assert res.forecast.isna().all().all()

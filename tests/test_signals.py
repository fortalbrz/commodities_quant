"""Signals: window kernels, momentum, value, carry and seasonal scores (point in time, own trading rows)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.panel import AssetPanel, asset_panel
from commodities_quant.signals import momentum, value
from commodities_quant.signals._windows import rolling_mean, rolling_std, rolling_sum, shift
from tests.helpers import synthetic_frames

DAYS = pd.bdate_range("2020-01-01", periods=10)


def one_asset(u) -> AssetPanel:
    return asset_panel({"A": pd.DataFrame({"base_date": DAYS[: len(u)], "ret": u, "rolled": False})})


def test_rolling_kernels_match_pandas() -> None:
    x = np.random.default_rng(1).normal(0, 1, 400)
    x[::7] = np.nan
    s = pd.Series(x)
    for w in (1, 5, 60):
        mp = math.ceil(0.8 * w)
        np.testing.assert_allclose(rolling_sum(x, w, np), s.rolling(w, min_periods=mp).sum(), rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(rolling_mean(x, w, np), s.rolling(w, min_periods=mp).mean(), rtol=1e-9, atol=1e-12)
        if w > 1:
            np.testing.assert_allclose(rolling_std(x, w, np), s.rolling(w, min_periods=mp).std(), rtol=1e-9)
    stacked = np.stack([x, 2 * x])
    np.testing.assert_allclose(rolling_sum(stacked, 5, np)[1], 2 * rolling_sum(x, 5, np), rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(shift(np.array([1.0, 2.0, 3.0]), 1, np), [np.nan, 1.0, 2.0])


def test_momentum_hand_numbers() -> None:
    mom = momentum(one_asset(np.arange(1.0, 11.0)), lookback=4, skip=1)["A"]
    assert mom.iloc[9] == 24.0
    assert mom.iloc[3] == 6.0
    assert mom.iloc[:3].isna().all()


def test_momentum_own_rows() -> None:
    frames = synthetic_frames(3, 400, seed=2)
    full = asset_panel(frames)
    alone = asset_panel({"A01": frames["A01"]})
    both = momentum(full, lookback=40, skip=5)
    pd.testing.assert_series_equal(both["A01"].reindex(alone.pnl.index), momentum(alone, 40, 5)["A01"])
    assert both["A00"][~full.traded["A00"]].isna().all()
    assert both["A00"].notna().sum() > 300


def test_value_hand_numbers() -> None:
    days = pd.bdate_range("2020-01-01", periods=40)
    panel = asset_panel({"A": pd.DataFrame({"base_date": days, "ret": 0.01, "rolled": False})})
    val = value(panel, lookback=10, half_window=1)["A"].dropna()
    assert len(val) == 40 - 11
    np.testing.assert_allclose(val.to_numpy(), -0.10, rtol=1e-9, atol=1e-12)


SIGNALS = {
    "momentum": lambda p: momentum(p, lookback=30, skip=5),
    "value": lambda p: value(p, lookback=60, half_window=5),
}


@pytest.mark.parametrize("name", sorted(SIGNALS))
def test_signals_no_look_ahead(name) -> None:
    frames = synthetic_frames(3, 300, seed=3)
    base = SIGNALS[name](asset_panel(frames))
    rng = np.random.default_rng(9)
    for cut in (90, 150, 200, 250, 299):
        day = base.index[cut]
        changed = {}
        for k, f in frames.items():
            g = f.copy()
            late = g["base_date"] > day
            g.loc[late, "ret"] = rng.normal(0, 0.05, int(late.sum()))
            changed[k] = g
        again = SIGNALS[name](asset_panel(changed))
        pd.testing.assert_frame_equal(again.loc[:day], base.loc[:day])


def test_bad_window_parameters() -> None:
    panel = one_asset(np.arange(1.0, 11.0))
    with pytest.raises(ConfigError, match="lookback"):
        momentum(panel, lookback=0)
    with pytest.raises(ConfigError, match="skip"):
        momentum(panel, lookback=252, skip=252)
    with pytest.raises(ConfigError, match="half_window"):
        value(panel, lookback=10, half_window=10)

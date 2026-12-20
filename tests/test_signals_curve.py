"""Curve factors (slope, curvature, whole-curve carry) and basis-momentum."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.panel import asset_panel
from commodities_quant.signals import basis_momentum, curve_factors, curve_signal, momentum
from tests.helpers import make_spec, synthetic_frames
from tests.test_continuous import history

ZS = make_spec()
DAY = pd.Timestamp("2027-01-04")


def _y(a: str, b: str, pa: float, pb: float) -> float:
    return math.log(pa / pb) * 365.25 / (ZS.maturity(b) - ZS.maturity(a)).days


def _curve(prices: dict[str, float]) -> pd.DataFrame:
    return history({c: {DAY: p} for c, p in prices.items()})


def test_slope_curvature_and_curve_carry_exact() -> None:
    px = {"ZSF27": 110.0, "ZSH27": 100.0, "ZSK27": 95.0, "ZSN27": 94.0}
    out = curve_factors(_curve(px), ZS)
    y12, y23, y34 = _y("ZSF27", "ZSH27", 110, 100), _y("ZSH27", "ZSK27", 100, 95), _y("ZSK27", "ZSN27", 95, 94)
    row = out.iloc[0]
    assert list(out.columns) == ["base_date", "slope", "curvature", "carry_curve"]
    assert row["slope"] == pytest.approx(y12)
    assert row["curvature"] == pytest.approx(y12 - y23)
    assert row["carry_curve"] == pytest.approx((y12 + y23 + y34) / 3)


def test_curve_carry_needs_two_pairs() -> None:
    three = curve_factors(_curve({"ZSF27": 110.0, "ZSH27": 100.0, "ZSK27": 95.0}), ZS).iloc[0]
    two = curve_factors(_curve({"ZSF27": 110.0, "ZSH27": 100.0}), ZS).iloc[0]
    assert three["carry_curve"] == pytest.approx((_y("ZSF27", "ZSH27", 110, 100) + _y("ZSH27", "ZSK27", 100, 95)) / 2)
    assert math.isnan(two["curvature"])
    assert math.isnan(two["carry_curve"])


def test_curve_factors_empty_and_bad_n() -> None:
    assert curve_factors(None, ZS).empty
    with pytest.raises(ConfigError, match="n"):
        curve_factors(_curve({"ZSF27": 1.0}), ZS, n=2)


def test_curve_signal_sits_on_the_panel_rows() -> None:
    days = pd.bdate_range("2027-01-04", periods=5)
    panel = asset_panel({"ZS": pd.DataFrame({"base_date": days, "ret": 0.0})})
    factors = pd.DataFrame({"base_date": days[:3], "slope": [0.1, 0.2, 0.3], "curvature": 0.0, "carry_curve": 0.0})
    out = curve_signal({"ZS": factors}, panel, "slope")
    np.testing.assert_allclose(out["ZS"].to_numpy()[:3], [0.1, 0.2, 0.3])
    assert out["ZS"].iloc[3:].isna().all()
    smooth = curve_signal({"ZS": factors}, panel, "slope", window=2)
    assert smooth["ZS"].iloc[2] == pytest.approx(0.25)
    with pytest.raises(ConfigError, match="column"):
        curve_signal({"ZS": factors}, panel, "nope")


def test_basis_momentum_is_front_minus_second() -> None:
    front = asset_panel(synthetic_frames(3, 400, seed=1, drift=0.0003))
    second = asset_panel(synthetic_frames(3, 400, seed=2, drift=0.0001))
    out = basis_momentum(front, second, lookback=126, skip=5)
    expected = momentum(front, 126, 5) - momentum(second, 126, 5)
    pd.testing.assert_frame_equal(out, expected)


def test_basis_momentum_is_point_in_time_and_tolerates_missing_assets() -> None:
    f, s = synthetic_frames(3, 400, seed=3), synthetic_frames(2, 400, seed=4)  # the second panel lacks A02
    full = basis_momentum(asset_panel(f), asset_panel(s), lookback=63, skip=0)
    assert full["A02"].isna().all()
    last = full.index[300]
    short = basis_momentum(
        asset_panel({k: v[v["base_date"] <= last] for k, v in f.items()}),
        asset_panel({k: v[v["base_date"] <= last] for k, v in s.items()}),
        lookback=63,
        skip=0,
    )
    pd.testing.assert_frame_equal(full.loc[short.index], short)

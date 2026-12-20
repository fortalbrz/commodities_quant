"""Skewness and idiosyncratic-volatility factors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.panel import asset_panel
from commodities_quant.signals import idio_vol, skewness


def _panel(frames: dict[str, np.ndarray], start: str = "2015-01-05"):
    n = len(next(iter(frames.values())))
    days = pd.bdate_range(start, periods=n)
    return asset_panel({k: pd.DataFrame({"base_date": days, "ret": v}) for k, v in frames.items()})


def _world(seed: int = 0, n: int = 1500):
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 0.01, n)
    base = {f"A{i}": common + rng.normal(0, 0.005, n) for i in range(4)}
    base["NOISY"] = common + rng.normal(0, 0.02, n)
    crash = rng.normal(0.0004, 0.006, n)
    crash[rng.random(n) < 0.02] -= 0.08  # rare large losses: negative skew
    base["CRASH"] = crash
    return base


def test_skewness_ranks_the_crash_prone_asset_first() -> None:
    panel = _panel(_world())
    score = skewness(panel, window=500)
    last = score.iloc[-1]
    assert last.idxmax() == "CRASH"  # score = minus the skewness: a negative skew is paid a premium
    assert last["CRASH"] > 1.0
    assert abs(last["A0"]) < 0.5


def test_skewness_matches_pandas_on_a_series() -> None:
    x = np.random.default_rng(1).standard_t(4, 400) * 0.01
    panel = _panel({"X": x})
    got = skewness(panel, window=100)["X"]
    want = -pd.Series(x).rolling(100, min_periods=80).skew()
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), equal_nan=True)


def test_idio_vol_ranks_the_noisy_asset_last() -> None:
    panel = _panel(_world())
    score = idio_vol(panel, window=500)
    last = score.iloc[-1].drop("CRASH")
    assert last.idxmin() == "NOISY"  # score = minus the idiosyncratic volatility
    assert (score.iloc[-1] <= 0).all()


@pytest.mark.parametrize("fn", [skewness, idio_vol])
def test_factors_are_point_in_time(fn) -> None:
    world = _world(seed=2, n=700)
    full = fn(_panel(world), window=120)
    short = fn(_panel({k: v[:500] for k, v in world.items()}), window=120)
    pd.testing.assert_frame_equal(full.iloc[:500], short)


def test_idio_vol_needs_two_return_assets_and_skips_spreads(caplog) -> None:
    one = idio_vol(_panel({"A": np.random.default_rng(0).normal(0, 0.01, 300)}), window=60)
    assert one["A"].isna().all()
    days = pd.bdate_range("2015-01-05", periods=300)
    rng = np.random.default_rng(3)
    frames = {
        "A": pd.DataFrame({"base_date": days, "ret": rng.normal(0, 0.01, 300)}),
        "B": pd.DataFrame({"base_date": days, "ret": rng.normal(0, 0.01, 300)}),
        "S": pd.DataFrame({"base_date": days, "pnl": rng.normal(0, 1.0, 300)}),
    }
    caplog.clear()
    with caplog.at_level("INFO", logger="commodities_quant.signals.factors"):
        out = idio_vol(asset_panel(frames), window=60)
    assert out["S"].isna().all()
    assert out["A"].iloc[-1] < 0
    assert "spreads" in caplog.text


def test_window_validation() -> None:
    panel = _panel({"A": np.zeros(50), "B": np.ones(50)})
    with pytest.raises(ConfigError, match="window"):
        skewness(panel, window=2)
    with pytest.raises(ConfigError, match="window"):
        idio_vol(panel, window=2)

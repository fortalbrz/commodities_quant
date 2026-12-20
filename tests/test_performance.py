"""Performance statistics of a backtest: annualised, from the first held position, batched on xp."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from commodities_quant import array_module, gpu_available, to_numpy
from commodities_quant.backtest import backtest
from commodities_quant.panel import asset_panel
from commodities_quant.performance import PerformanceStats, _stats, cummax, performance

R = [0.01, -0.02, 0.03, 0.0]


def test_hand_numbers() -> None:
    st = performance(pd.Series(R))
    assert isinstance(st, PerformanceStats)
    assert st.n_days == 4
    assert st.ann_return == pytest.approx(1.26)
    assert st.max_drawdown == pytest.approx(0.02)
    assert st.calmar == pytest.approx(63.0)
    assert st.hit_rate == 0.5
    assert st.sharpe == pytest.approx(0.005 / np.std(R, ddof=1) * math.sqrt(252))
    assert st.ann_vol == pytest.approx(np.std(R, ddof=1) * math.sqrt(252))
    downside = math.sqrt(np.mean(np.minimum(R, 0) ** 2))
    assert st.sortino == pytest.approx(252 * 0.005 / (downside * math.sqrt(252)))
    assert st.skew == pytest.approx(pd.Series(R).skew())
    assert math.isnan(st.turnover)
    assert math.isnan(st.cost_drag)


def test_starts_at_first_held_row() -> None:
    days = pd.bdate_range("2027-01-04", periods=8)
    panel = asset_panel({"A": pd.DataFrame({"base_date": days, "ret": 0.01 * (-1.0) ** np.arange(8), "rolled": False})})
    pos = pd.DataFrame({"A": [np.nan, np.nan, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0]}, index=panel.pnl.index)
    res = backtest(pos, panel, costs={"A": 0.001})
    st = performance(res)
    assert st.n_days == 8 - 3  # first held row is row 3
    net = res.frame["net"].iloc[3:]
    assert st.ann_return == pytest.approx(252 * net.mean())
    assert st.turnover == pytest.approx(252 * res.frame["turnover"].iloc[3:].mean())
    assert st.cost_drag == pytest.approx(252 * res.frame["cost"].iloc[3:].mean())


def test_degenerate_books(caplog) -> None:
    days = pd.bdate_range("2027-01-04", periods=5)
    panel = asset_panel({"A": pd.DataFrame({"base_date": days, "ret": 0.01, "rolled": False})})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        flat = performance(backtest(pd.DataFrame({"A": np.nan}, index=panel.pnl.index), panel))
        one = performance(pd.Series([0.01]))
        const = performance(pd.Series([0.01, 0.01, 0.01]))
    assert flat.n_days == 0
    assert math.isnan(flat.sharpe)
    assert math.isnan(one.ann_return)
    assert math.isnan(const.sharpe)  # zero volatility
    assert math.isnan(const.calmar)  # no drawdown
    assert "performance" in caplog.text


def test_cummax_matches_numpy() -> None:
    x = np.random.default_rng(2).normal(0, 1, (3, 1001))
    np.testing.assert_array_equal(cummax(x, np), np.maximum.accumulate(x, axis=-1))


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_batched_matches_single(device) -> None:
    if device == "gpu" and not gpu_available():
        pytest.skip("no usable CUDA device")
    xp = array_module(device)
    rng = np.random.default_rng(3)
    net = rng.normal(0.0005, 0.01, (5, 300))
    turnover = np.abs(rng.normal(0, 1, (5, 300)))
    cost = turnover * 1e-4
    start = np.array([0, 10, 50, 299, 300])
    got = _stats(xp.asarray(net), xp.asarray(turnover), xp.asarray(cost), xp.asarray(start), xp)
    for p in range(5):
        s = start[p]
        single = pd.Series(net[p, s:])
        if len(single) >= 2:
            ref = performance(single)
            assert to_numpy(got["sharpe"])[p] == pytest.approx(ref.sharpe, rel=1e-12)
            assert to_numpy(got["max_drawdown"])[p] == pytest.approx(ref.max_drawdown, rel=1e-12)
            assert to_numpy(got["skew"])[p] == pytest.approx(ref.skew, rel=1e-9)
            assert to_numpy(got["turnover"])[p] == pytest.approx(252 * turnover[p, s:].mean(), rel=1e-12)
        else:
            assert math.isnan(to_numpy(got["sharpe"])[p])

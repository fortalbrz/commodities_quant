"""Backtest: held = previous close's positions, tradable pnl, linear costs with explicit roll trades."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.backtest import BACKTEST_COLUMNS, backtest
from commodities_quant.panel import asset_panel
from commodities_quant.signals import momentum, ts_sign, vol_target
from tests.helpers import synthetic_frames

DAYS = pd.bdate_range("2027-03-01", periods=4)


def frame(u, rolled=None, days=DAYS, col="ret") -> pd.DataFrame:
    return pd.DataFrame({"base_date": days, col: list(u), "rolled": list(rolled or [False] * len(u))})


def test_backtest_hand_numbers() -> None:
    panel = asset_panel({"A": frame([np.nan, 0.01, -0.02, 0.03], (False, True, False, False))})
    pos = pd.DataFrame({"A": [1.0, 1.0, -1.0, -1.0]}, index=panel.pnl.index)
    res = backtest(pos, panel, costs={"A": 0.001})
    f = res.frame
    assert list(f.columns) == list(BACKTEST_COLUMNS)
    np.testing.assert_allclose(f["gross"], [0.0, 0.01, -0.02, -0.03], atol=1e-15)
    np.testing.assert_allclose(f["turnover"], [1.0, 2.0, 2.0, 0.0])
    np.testing.assert_allclose(f["cost"], [0.001, 0.002, 0.002, 0.0])
    np.testing.assert_allclose(f["net"], [-0.001, 0.008, -0.022, -0.03], atol=1e-15)
    assert f["n_assets"].tolist() == [0, 1, 1, 1]
    assert res.held["A"].tolist() == [0.0, 1.0, 1.0, -1.0]


def test_holiday_carries_position() -> None:  # Review Focus 1
    panel = asset_panel({"A": frame([0.0, 0.01, 0.01, 0.01]), "B": frame([0.0, 0.02, 0.02], days=DAYS.delete(2))})
    pos = pd.DataFrame({"A": [1.0] * 4, "B": [1.0, 1.0, 5.0, 1.0]}, index=panel.pnl.index)  # B "changes" while closed
    res = backtest(pos, panel, costs={"A": 0.0, "B": 0.01})
    assert res.held["B"].tolist() == [0.0, 1.0, 1.0, 1.0]
    assert res.frame["cost"].tolist() == pytest.approx([0.01, 0.0, 0.0, 0.0])
    assert res.frame["n_missing"].tolist() == [0, 0, 0, 0]
    assert res.frame["gross"].iloc[3] == pytest.approx(0.01 + 0.02)


def test_roll_cost_on_spread() -> None:  # Review Focus 5
    panel = asset_panel({"crush": frame([0.0, 0.1, 0.1, 0.1], (False, False, True, False), col="pnl")})
    pos = pd.DataFrame({"crush": [2.0, 2.0, 3.0, 3.0]}, index=panel.pnl.index)
    res = backtest(pos, panel, costs={"crush": 0.0025})
    assert res.frame["cost"].iloc[2] == pytest.approx(0.0025 * 5)
    assert res.frame["turnover"].iloc[2] == pytest.approx(5.0)


def test_missing_pnl_counted(caplog) -> None:
    panel = asset_panel({"A": frame([0.0, np.nan, 0.01, 0.01]), "B": frame([0.0, 0.01, 0.01, 0.01])})
    pos = pd.DataFrame(1.0, index=panel.pnl.index, columns=["A", "B"])
    res = backtest(pos, panel)
    assert res.frame["n_missing"].tolist() == [0, 1, 0, 0]
    assert res.frame["gross"].iloc[1] == pytest.approx(0.01)
    assert "1 held" in caplog.text


def test_positions_aligned_to_panel() -> None:  # Review Focus 3
    panel = asset_panel({"A": frame([0.0, 0.01, 0.01, 0.01])})
    partial = pd.DataFrame({"A": [1.0, 1.0]}, index=DAYS[:2])
    res = backtest(partial, panel)
    assert res.held["A"].tolist() == [0.0, 1.0, 1.0, 0.0]  # missing dates are flat
    with pytest.raises(ConfigError, match="ZZ"):
        backtest(pd.DataFrame({"ZZ": [1.0]}, index=DAYS[:1]), panel)
    with pytest.raises(ConfigError, match="cost"):
        backtest(partial, panel, costs={"A": -1.0})


def test_backtest_no_look_ahead() -> None:
    frames = synthetic_frames(4, 400, seed=5)

    def run(fr):
        panel = asset_panel(fr)
        pos = vol_target(ts_sign(momentum(panel, 40, 5)), panel, window=20)
        return backtest(pos, panel, costs=dict.fromkeys(panel.pnl.columns, 2e-4)).frame.set_index("base_date")

    base = run(frames)
    rng = np.random.default_rng(1)
    for cut in (100, 250, 399):
        day = base.index[cut]
        changed = {}
        for k, f in frames.items():
            g = f.copy()
            late = g["base_date"] > day
            g.loc[late, "ret"] = rng.normal(0, 0.05, int(late.sum()))
            changed[k] = g
        pd.testing.assert_frame_equal(run(changed).loc[:day], base.loc[:day])

"""Backtest with a time-varying cost frame, roll spreading and a roll cost factor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.backtest import backtest
from commodities_quant.panel import asset_panel

N = 40


def _panel(roll_rows=(20,), names=("A", "B")):
    days = pd.bdate_range("2020-01-06", periods=N)
    rng = np.random.default_rng(0)
    frames = {}
    for name in names:
        rolled = np.isin(np.arange(N), roll_rows)
        frames[name] = pd.DataFrame({"base_date": days, "ret": rng.normal(0, 0.01, N), "rolled": rolled})
    return asset_panel(frames)


def _pos(panel, value=1.0):
    return pd.DataFrame(value, index=panel.pnl.index, columns=panel.pnl.columns)


def test_default_call_is_bit_identical_to_the_flat_cost_map() -> None:
    panel = _panel()
    rng = np.random.default_rng(1)
    pos = pd.DataFrame(rng.normal(size=panel.pnl.shape), index=panel.pnl.index, columns=panel.pnl.columns)
    costs = {"A": 2e-4, "B": 3e-4}
    base = backtest(pos, panel, costs)
    frame = pd.DataFrame(costs, index=panel.pnl.index)
    same = backtest(pos, panel, frame)
    pd.testing.assert_frame_equal(base.frame, same.frame)
    explicit = backtest(pos, panel, costs, roll_days=1, roll_cost=1.0)
    pd.testing.assert_frame_equal(base.frame, explicit.frame)


def test_cost_frame_charges_each_row_with_its_own_cost() -> None:
    panel = _panel(roll_rows=())
    pos = _pos(panel)
    pos.iloc[10:, :] = 2.0  # one trade of 1.0 per asset at the close of row 10 (booked at row 10)
    cost = pd.DataFrame(1e-4, index=panel.pnl.index, columns=panel.pnl.columns)
    cost.iloc[10] = 5e-4
    out = backtest(pos, panel, cost).frame
    assert out["cost"].iloc[10] == pytest.approx(2 * 5e-4)  # two assets x 1.0 x the row's cost
    assert out["cost"].iloc[12:].abs().sum() == 0


def test_roll_spreading_keeps_turnover_and_changes_cost_when_costs_vary() -> None:
    panel = _panel(roll_rows=(20,), names=("A",))
    pos = _pos(panel)
    cost = pd.DataFrame({"A": np.where(np.arange(N) >= 22, 1e-3, 1e-4)}, index=panel.pnl.index)
    one = backtest(pos, panel, cost)
    four = backtest(pos, panel, cost, roll_days=4)
    assert four.frame["turnover"].sum() == pytest.approx(one.frame["turnover"].sum())
    assert four.frame["cost"].sum() > one.frame["cost"].sum()  # part of the roll lands on the expensive rows
    pieces = four.frame["turnover"].iloc[20:24].to_numpy()
    np.testing.assert_allclose(pieces, 2.0 / 4)  # |held| + |pos| = 2 spread over 4 rows
    assert four.frame["turnover"].iloc[19] == 0.0  # causal: nothing before the roll row


def test_roll_spreading_is_neutral_under_a_constant_linear_cost() -> None:
    panel = _panel(roll_rows=(20,))
    pos = _pos(panel)
    flat = {"A": 2e-4, "B": 2e-4}
    a, b = backtest(pos, panel, flat), backtest(pos, panel, flat, roll_days=5)
    assert a.frame["cost"].sum() == pytest.approx(b.frame["cost"].sum())


def test_roll_cost_factor_scales_only_the_roll_leg() -> None:
    panel = _panel(roll_rows=(20,), names=("A",))
    pos = _pos(panel)
    flat = {"A": 1e-3}
    full = backtest(pos, panel, flat).frame["cost"]
    half = backtest(pos, panel, flat, roll_cost=0.5).frame["cost"]
    assert half.iloc[20] == pytest.approx(0.5 * full.iloc[20])
    assert half.iloc[1] == pytest.approx(full.iloc[1])


def test_roll_near_the_end_is_truncated_and_arguments_are_validated() -> None:
    panel = _panel(roll_rows=(N - 2,), names=("A",))
    out = backtest(_pos(panel), panel, {"A": 1e-3}, roll_days=5).frame
    assert out["turnover"].iloc[N - 2 :].sum() == pytest.approx(2.0 * 2 / 5)  # only 2 of 5 pieces fit
    with pytest.raises(ConfigError, match="roll_days"):
        backtest(_pos(panel), panel, roll_days=0)
    with pytest.raises(ConfigError, match="roll_cost"):
        backtest(_pos(panel), panel, roll_cost=-1.0)
    bad = pd.DataFrame(-1e-4, index=panel.pnl.index, columns=panel.pnl.columns)
    with pytest.raises(ConfigError, match="cost"):
        backtest(_pos(panel), panel, bad)


def test_nan_cost_is_zero_with_a_warning(caplog) -> None:
    panel = _panel(roll_rows=(), names=("A",))
    cost = pd.DataFrame({"A": np.where(np.arange(N) == 5, np.nan, 1e-4)}, index=panel.pnl.index)
    out = backtest(_pos(panel), panel, cost).frame
    assert np.isfinite(out["cost"]).all()
    assert "cost" in caplog.text


def test_review_inf_cost_cells_and_bad_roll_arguments_are_config_errors() -> None:
    panel = _panel(roll_rows=(), names=("A",))
    inf = pd.DataFrame({"A": np.where(np.arange(N) == 5, np.inf, 1e-4)}, index=panel.pnl.index)
    with pytest.raises(ConfigError, match="cost"):
        backtest(_pos(panel), panel, inf)
    with pytest.raises(ConfigError, match="roll_cost"):
        backtest(_pos(panel), panel, roll_cost=float("inf"))
    with pytest.raises(ConfigError, match="roll_days"):
        backtest(_pos(panel), panel, roll_days=2.5)  # type: ignore[arg-type]

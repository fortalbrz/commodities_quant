"""Position rules: sign, cross-sectional rank, risk adjustment and volatility targeting."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.panel import asset_panel
from commodities_quant.signals import cs_rank, risk_adjust, rolling_sigma, ts_sign, vol_target

DAYS = pd.bdate_range("2020-01-01", periods=40)


def alternating(a: float, days=DAYS) -> pd.DataFrame:
    return pd.DataFrame({"base_date": days, "ret": a * (-1.0) ** np.arange(len(days)), "rolled": False})


def test_ts_sign_and_cs_rank_hand_numbers() -> None:
    score = pd.DataFrame({"A": [3.0, 1.0], "B": [1.0, np.nan], "C": [2.0, np.nan], "D": [np.nan, np.nan]})
    assert ts_sign(score)["A"].tolist() == [1.0, 1.0]
    ranked = cs_rank(score)
    assert ranked.iloc[0, :3].tolist() == [1.0, -1.0, 0.0]
    assert ranked.iloc[0].isna().tolist() == [False, False, False, True]
    assert ranked.iloc[1].isna().all()  # one score that day


def test_vol_target_hand_numbers() -> None:
    panel = asset_panel({"A": alternating(0.01), "B": alternating(0.02)})
    raw = pd.DataFrame({"A": 1.0, "B": -1.0}, index=panel.pnl.index)
    pos = vol_target(raw, panel, target=0.1, window=20)
    sigma = rolling_sigma(panel, window=20)
    assert sigma["A"].iloc[-1] == pytest.approx(0.01 * math.sqrt(20 / 19))
    expected_a = 0.1 / (sigma["A"].iloc[-1] * math.sqrt(252)) / 2
    expected_b = -0.1 / (sigma["B"].iloc[-1] * math.sqrt(252)) / 2
    assert pos["A"].iloc[-1] == pytest.approx(expected_a)
    assert pos["B"].iloc[-1] == pytest.approx(expected_b)
    adj = risk_adjust(raw, panel, window=20)
    assert adj["A"].iloc[-1] == pytest.approx(1 / sigma["A"].iloc[-1])


def test_vol_target_ignores_other_market_holiday() -> None:
    panel = asset_panel({"A": alternating(0.01), "B": alternating(0.02, DAYS.delete(30))})
    raw = pd.DataFrame(1.0, index=panel.pnl.index, columns=["A", "B"])
    pos = vol_target(raw, panel, target=0.1, window=20)
    sigma_a = rolling_sigma(panel, window=20)["A"].iloc[30]
    assert pos["A"].iloc[30] == pytest.approx(0.1 / (sigma_a * math.sqrt(252)) / 2)  # B closed, still counted
    assert np.isnan(pos["B"].iloc[30])


def test_degenerate_books() -> None:
    panel = asset_panel({"A": alternating(0.01)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert cs_rank(pd.DataFrame({"A": [1.0, 2.0]})).isna().all().all()
        none = vol_target(pd.DataFrame(np.nan, index=panel.pnl.index, columns=["A"]), panel)
        assert none.isna().all().all()
        flat = asset_panel({"A": pd.DataFrame({"base_date": DAYS, "ret": 0.0, "rolled": False})})
        assert vol_target(pd.DataFrame(1.0, index=flat.pnl.index, columns=["A"]), flat, window=5).isna().all().all()


def test_bad_parameters() -> None:
    panel = asset_panel({"A": alternating(0.01)})
    with pytest.raises(ConfigError, match="window"):
        rolling_sigma(panel, window=1)
    with pytest.raises(ConfigError, match="target"):
        vol_target(pd.DataFrame(1.0, index=panel.pnl.index, columns=["A"]), panel, target=0.0)

"""Square-root market impact against average daily volume, and the Sharpe-vs-capital capacity curve."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.backtest import backtest
from commodities_quant.panel import AssetPanel, asset_panel
from commodities_quant.portfolio import capacity, capacity_curve, impact_drag
from commodities_quant.signals import rolling_sigma

N = 600


def _panel(drift=0.0004, seed=0) -> AssetPanel:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-05", periods=N)
    return asset_panel(
        {c: pd.DataFrame({"base_date": days, "ret": drift + rng.normal(0, 0.01, N)}) for c in ("A", "B")}
    )


def _held(panel: AssetPanel, pattern: float = 0.5) -> pd.DataFrame:
    """A position that flips between +pattern and -pattern every 20 rows (so there is steady trading)."""
    flip = np.where((np.arange(N) // 20) % 2 == 0, pattern, -pattern)
    return pd.DataFrame(dict.fromkeys(panel.pnl.columns, flip), index=panel.pnl.index)


def test_impact_drag_exact_square_root_law() -> None:
    panel = _panel()
    held = pd.DataFrame(0.0, index=panel.pnl.index, columns=panel.pnl.columns)
    held.loc[held.index[100] :, "A"] = 1.0  # one trade of 1.0 of capital in A at row 100
    sigma = rolling_sigma(panel, 60)["A"].iloc[100]
    drag = impact_drag(held, panel, adv={"A": 5e6, "B": 5e6}, capital=2e6, y=0.5)
    assert drag.iloc[100] == pytest.approx(0.5 * sigma * np.sqrt(2e6 / 5e6) * 1.0)
    assert drag.drop(drag.index[100]).fillna(0.0).abs().max() == 0.0  # nothing else traded


def test_impact_drag_scales_with_the_square_root_of_capital() -> None:
    panel = _panel()
    held = _held(panel)
    adv = {"A": 1e7, "B": 2e7}
    one = impact_drag(held, panel, adv, capital=1e6).sum()
    four = impact_drag(held, panel, adv, capital=4e6).sum()
    assert four == pytest.approx(2.0 * one, rel=1e-9)


def test_capacity_curve_falls_with_capital_and_capacity_is_found() -> None:
    panel = _panel(drift=0.0008)
    pos = _held(panel, 1.0)
    res = backtest(pos, panel, {"A": 1e-4, "B": 1e-4})
    curve = capacity_curve(res, panel, {"A": 1e7, "B": 1e7}, capitals=[1e3, 1e5, 1e6, 1e7, 1e8, 1e9])
    assert list(curve.columns) == ["capital", "sharpe", "ann_return", "impact_drag"]
    assert (curve["sharpe"].diff().dropna() <= 1e-12).all()  # more capital, never a better Sharpe
    assert curve["impact_drag"].is_monotonic_increasing
    base = float(res.frame["net"].mean() / res.frame["net"].std() * np.sqrt(252))
    assert curve["sharpe"].iloc[0] == pytest.approx(base, abs=0.02)  # tiny capital: no impact
    cap = capacity(curve, fraction=0.5)
    assert 1e3 < cap < 1e9
    assert np.isnan(capacity(curve.assign(sharpe=1.0), fraction=0.5))  # Sharpe never decays: no capacity found


def test_impact_argument_errors() -> None:
    panel = _panel()
    held = _held(panel)
    with pytest.raises(ConfigError, match="ADV"):
        impact_drag(held, panel, {"A": 1e6}, capital=1e6)
    with pytest.raises(ConfigError, match="ADV"):
        impact_drag(held, panel, {"A": 1e6, "B": 0.0}, capital=1e6)
    with pytest.raises(ConfigError, match="capital"):
        impact_drag(held, panel, {"A": 1e6, "B": 1e6}, capital=0.0)
    res = backtest(held, panel)
    with pytest.raises(ConfigError, match="capitals"):
        capacity_curve(res, panel, {"A": 1e6, "B": 1e6}, capitals=[])
    with pytest.raises(ConfigError, match="fraction"):
        capacity(pd.DataFrame({"capital": [1.0], "sharpe": [1.0]}), fraction=1.5)


def test_review_one_closed_market_does_not_erase_the_days_impact() -> None:
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2015-01-05", periods=N)
    keep = np.ones(N, dtype=bool)
    keep[150] = False
    frames = {
        "A0": pd.DataFrame({"base_date": days, "ret": rng.normal(0, 0.01, N)}),
        "A1": pd.DataFrame({"base_date": days[keep], "ret": rng.normal(0, 0.01, keep.sum())}),
    }
    panel = asset_panel(frames)
    held = pd.DataFrame(0.0, index=panel.pnl.index, columns=panel.pnl.columns)
    held.iloc[150:, :] = 1.0  # both change on row 150, the day A1 is closed (its sigma is NaN there)
    drag = impact_drag(held, panel, {"A0": 1e7, "A1": 1e7}, capital=1e6)
    assert drag.iloc[150] > 0
    assert np.isfinite(drag.iloc[100:]).all()

"""No-trade bands, position / gross / margin limits and margin usage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.panel import asset_panel
from commodities_quant.portfolio import apply_limits, buffer, margin_usage

DAYS = pd.bdate_range("2020-01-06", periods=8)


def _frame(values: dict[str, list[float]]) -> pd.DataFrame:
    return pd.DataFrame(values, index=DAYS)


def _panel(names=("A", "B")):
    return asset_panel({n: pd.DataFrame({"base_date": DAYS, "ret": 0.0}) for n in names})


def test_buffer_holds_inside_the_band_and_trades_to_the_nearest_edge() -> None:
    target = _frame({"A": [1.0, 1.05, 0.95, 1.0, 1.3, 1.3, 0.7, 0.7]})
    out = buffer(target, band=0.10)["A"].to_numpy()
    # first value = target; inside +-10 % nothing trades; 1.3 -> edge 1.17; 0.7 -> edge 0.77
    np.testing.assert_allclose(out, [1.0, 1.0, 1.0, 1.0, 1.17, 1.17, 0.77, 0.77])


def test_buffer_zero_band_is_identity_and_negative_positions_mirror() -> None:
    target = _frame(
        {"A": [1.0, 1.3, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0], "B": [-1.0, -1.05, -1.3, -0.7, -1.0, -1.0, -1.0, -1.0]}
    )
    pd.testing.assert_frame_equal(buffer(target, band=0.0), target)
    b = buffer(target, band=0.10)["B"].to_numpy()
    np.testing.assert_allclose(b[:4], [-1.0, -1.0, -1.17, -0.77])
    flipped = buffer(_frame({"A": [1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]}), band=0.2)["A"].to_numpy()
    assert flipped[2] == pytest.approx(-0.8)  # a sign flip lands on the edge of the new band, never on the old side


def test_buffer_passes_nan_through_and_cuts_turnover() -> None:
    target = _frame({"A": [1.0, np.nan, 1.02, 0.98, np.nan, 1.5, 1.0, 1.0]})
    out = buffer(target, band=0.10)["A"]
    assert out.isna().tolist() == target["A"].isna().tolist()
    rng = np.random.default_rng(0)
    noisy = pd.DataFrame({"A": 1.0 + rng.normal(0, 0.03, 500)}, index=pd.bdate_range("2020-01-06", periods=500))
    assert buffer(noisy, band=0.10)["A"].diff().abs().sum() < 0.2 * noisy["A"].diff().abs().sum()
    with pytest.raises(ConfigError, match="band"):
        buffer(target, band=1.0)
    with pytest.raises(ConfigError, match="band"):
        buffer(target, band=-0.1)


def test_apply_limits_caps_position_gross_and_margin() -> None:
    panel = _panel()
    pos = _frame({"A": [3.0, 3.0, -4.0, 1.0, 1.0, 1.0, 1.0, 1.0], "B": [1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0]})
    capped = apply_limits(pos, panel, max_position=2.0)
    assert capped["A"].iloc[0] == 2.0
    assert capped["A"].iloc[2] == -2.0
    gross = apply_limits(pos, panel, max_gross=3.0)
    assert (gross.abs().sum(axis=1) <= 3.0 + 1e-12).all()
    np.testing.assert_allclose(gross.iloc[0], pos.iloc[0] * 3.0 / 4.0)  # scaled proportionally
    np.testing.assert_allclose(gross.iloc[3], pos.iloc[3])  # inside the limit: untouched
    margin = apply_limits(pos, panel, margin={"A": 0.10, "B": 0.05}, max_margin=0.30)
    used = margin_usage(margin, panel, {"A": 0.10, "B": 0.05})
    assert (used <= 0.30 + 1e-12).all()
    assert used.iloc[0] == pytest.approx(0.30)  # the binding row sits exactly at the limit


def test_apply_limits_per_asset_caps_and_untraded_positions_still_count() -> None:
    days = DAYS
    traded = np.array([True, True, False, True, True, True, True, True])
    frames = {
        "A": pd.DataFrame({"base_date": days, "ret": 0.0}),
        "B": pd.DataFrame({"base_date": days[traded], "ret": 0.0}),
    }
    panel = asset_panel(frames)
    pos = _frame({"A": [1.0] * 8, "B": [1.0, 1.0, np.nan, 1.0, 1.0, 1.0, 1.0, 1.0]})
    out = apply_limits(pos, panel, max_position={"A": 0.5, "B": 2.0}, max_gross=1.2)
    assert out["A"].iloc[0] == pytest.approx(0.5 * 1.2 / 1.5)  # A capped to 0.5 first, then the book scaled
    assert np.isnan(out["B"].iloc[2])  # no decision on a non-traded row is kept as no decision
    gross_row2 = out["A"].iloc[2] + out["B"].iloc[1]  # B's carried position counts against the limit
    assert gross_row2 <= 1.2 + 1e-9


def test_margin_usage_and_argument_errors() -> None:
    panel = _panel()
    pos = _frame({"A": [1.0] * 8, "B": [-2.0] * 8})
    assert margin_usage(pos, panel, {"A": 0.1, "B": 0.05}).iloc[0] == pytest.approx(0.2)
    with pytest.raises(ConfigError, match="margin rate"):
        margin_usage(pos, panel, {"A": 0.1})
    with pytest.raises(ConfigError, match="max_margin"):
        apply_limits(pos, panel, max_margin=0.2)  # a margin cap without rates
    with pytest.raises(ConfigError, match="max_gross"):
        apply_limits(pos, panel, max_gross=0.0)
    with pytest.raises(ConfigError, match="max_position"):
        apply_limits(pos, panel, max_position=-1.0)


def _delisted_panel():
    traded = np.arange(8) < 4
    frames = {
        "A": pd.DataFrame({"base_date": DAYS, "ret": 0.0}),
        "D": pd.DataFrame({"base_date": DAYS[traded], "ret": 0.0}),
    }
    return asset_panel(frames)


def test_review_delisted_asset_stops_counting_against_the_limits() -> None:
    panel = _delisted_panel()
    pos = _frame({"A": [0.5] * 8, "D": [0.5] * 4 + [np.nan] * 4})
    out = apply_limits(pos, panel, max_gross=1.0)
    np.testing.assert_allclose(out["A"].iloc[:4], 0.5)
    np.testing.assert_allclose(out["A"].iloc[4:], 0.5)  # D is gone: A is no longer scaled down
    assert margin_usage(pos, panel, {"A": 0.1, "D": 0.1}).iloc[-1] == pytest.approx(0.05)


def test_review_limit_typos_and_nan_caps_are_errors() -> None:
    panel = _panel()
    pos = _frame({"A": [1.0] * 8, "B": [1.0] * 8})
    with pytest.raises(ConfigError, match="max_position"):
        apply_limits(pos, panel, max_position={"A": 1.0, "TYPO": 2.0})
    with pytest.raises(ConfigError, match="max_position"):
        apply_limits(pos, panel, max_position=float("nan"))


def test_margin_rates_may_list_more_assets_than_the_panel() -> None:
    panel = _panel()
    pos = _frame({"A": [1.0] * 8, "B": [1.0] * 8})
    assert margin_usage(pos, panel, {"A": 0.1, "B": 0.1, "EXTRA": 0.5}).iloc[0] == pytest.approx(0.2)

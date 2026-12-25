"""Liquidity-aware costs, limit locks and currency conversion."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.execution import execution_costs, fx_adjust, limit_locked, lock_positions
from commodities_quant.panel import asset_panel
from commodities_quant.signals import rolling_sigma

N = 300
DAYS = pd.bdate_range("2020-01-06", periods=N)


def _panel(seed=0, sd=0.01, names=("A", "B")):
    rng = np.random.default_rng(seed)
    return asset_panel({n: pd.DataFrame({"base_date": DAYS, "ret": rng.normal(0, sd, N)}) for n in names})


def _volume(value=1000.0, names=("A", "B")):
    return pd.DataFrame(value, index=DAYS, columns=list(names))


def test_flat_inputs_give_the_flat_cost() -> None:
    panel = _panel()
    cost = execution_costs(panel, base={"A": 2e-4, "B": 3e-4})
    assert cost.shape == panel.pnl.shape
    np.testing.assert_allclose(cost["A"], 2e-4)
    np.testing.assert_allclose(cost["B"], 3e-4)


def test_liquidity_multiplier_is_the_square_root_of_the_volume_ratio_and_clipped() -> None:
    panel = _panel()
    vol = _volume()
    vol.iloc[100:, 0] = 250.0  # a quarter of the reference: the multiplier is (1000/250)^0.5 = 2
    vol.iloc[200:, 1] = 1.0  # 1000x thinner: clipped at 4
    cost = execution_costs(panel, base={"A": 1e-4, "B": 1e-4}, volume=vol, ref_volume={"A": 1000.0, "B": 1000.0})
    assert cost["A"].iloc[50] == pytest.approx(1e-4)
    assert cost["A"].iloc[150] == pytest.approx(2e-4)
    assert cost["B"].iloc[250] == pytest.approx(4e-4)
    deep = _volume(1e9)
    cheap = execution_costs(panel, base={"A": 1e-4, "B": 1e-4}, volume=deep, ref_volume={"A": 1000.0, "B": 1000.0})
    assert cheap["A"].iloc[10] == pytest.approx(0.25e-4)  # clipped at 1/4


def test_default_reference_is_the_expanding_median_and_point_in_time() -> None:
    panel = _panel()
    rng = np.random.default_rng(3)
    vol = pd.DataFrame(rng.uniform(500, 1500, (N, 2)), index=DAYS, columns=["A", "B"])
    full = execution_costs(panel, base={"A": 1e-4, "B": 1e-4}, volume=vol)
    future = vol.copy()
    future.iloc[200:] *= 50
    changed = execution_costs(panel, base={"A": 1e-4, "B": 1e-4}, volume=future)
    pd.testing.assert_frame_equal(full.iloc[:200], changed.iloc[:200])
    assert full.iloc[:19].eq(1e-4).all().all()  # fewer than 20 observations: neutral


def test_missing_volume_is_neutral_with_one_warning(caplog) -> None:
    panel = _panel()
    vol = _volume()
    vol.iloc[50:60, 0] = np.nan
    vol.iloc[:3, 1] = np.nan
    cost = execution_costs(panel, base={"A": 1e-4, "B": 1e-4}, volume=vol, ref_volume={"A": 1000.0, "B": 1000.0})
    assert np.isfinite(cost.to_numpy()).all()
    assert cost["A"].iloc[55] == pytest.approx(1e-4)
    assert caplog.text.count("volume") == 1
    zero = _volume(0.0)
    capped = execution_costs(panel, base={"A": 1e-4, "B": 1e-4}, volume=zero, ref_volume={"A": 1000.0, "B": 1000.0})
    assert capped["A"].iloc[5] == pytest.approx(4e-4)  # no volume: the worst multiplier, not infinity


def test_slippage_is_k_sigma_and_point_in_time() -> None:
    panel = _panel()
    cost = execution_costs(panel, base={"A": 0.0, "B": 0.0}, slip_sigma=0.1, sigma_window=60)
    sigma = rolling_sigma(panel, 60)
    np.testing.assert_allclose(cost["A"].iloc[100:], 0.1 * sigma["A"].iloc[100:])
    assert not cost["A"].isna().any()


def test_slippage_starts_with_twenty_rows(caplog) -> None:
    panel = _panel()
    with caplog.at_level("INFO"):
        cost = execution_costs(panel, base={"A": 1e-4, "B": 0.0}, slip_sigma=0.1, sigma_window=60)["A"]
    pnl = panel.pnl["A"]
    seen = pnl.expanding(min_periods=20).std()
    first = int(np.flatnonzero(seen.notna())[0])
    rolling = rolling_sigma(panel, 60)["A"]
    start = int(np.flatnonzero(rolling.notna())[0])
    assert first < start
    assert (cost.iloc[:first] == 1e-4).all()  # too few rows for any estimate: the base only
    np.testing.assert_allclose(cost.iloc[first:start], 1e-4 + 0.1 * seen.iloc[first:start])
    np.testing.assert_allclose(cost.iloc[start:], 1e-4 + 0.1 * rolling.iloc[start:])
    assert sum("no slippage" in r.message for r in caplog.records) == 1
    later = panel.pnl.copy()
    later.iloc[35:] *= 5.0
    changed = type(panel)(later, panel.rolled, panel.traded, panel.kinds)
    again = execution_costs(changed, base={"A": 1e-4, "B": 0.0}, slip_sigma=0.1, sigma_window=60)["A"]
    np.testing.assert_allclose(again.iloc[:35], cost.iloc[:35])  # point in time


def test_quoted_spread_frame_replaces_the_base() -> None:
    panel = _panel()
    quote = pd.DataFrame({"A": np.linspace(1e-4, 5e-4, N), "B": 2e-4}, index=DAYS)
    cost = execution_costs(panel, base=quote)
    pd.testing.assert_frame_equal(cost, quote.reindex_like(panel.pnl).astype(float), check_freq=False)


def test_execution_cost_arguments() -> None:
    panel = _panel()
    with pytest.raises(ConfigError, match="unknown asset"):
        execution_costs(panel, base={"ZZ": 1e-4})
    with pytest.raises(ConfigError, match=r"alpha|slip|clip"):
        execution_costs(panel, base={"A": 1e-4}, alpha=-1.0)
    with pytest.raises(ConfigError, match=r"alpha|slip|clip"):
        execution_costs(panel, base={"A": 1e-4}, slip_sigma=-0.1)
    with pytest.raises(ConfigError, match="unknown asset"):
        execution_costs(panel, base={"A": 1e-4}, volume=pd.DataFrame({"ZZ": 1.0}, index=DAYS))


def test_limit_locked_marks_limit_moves_and_lock_positions_holds_the_old_one() -> None:
    panel = _panel(sd=0.001)
    pnl = panel.pnl.copy()
    pnl.loc[DAYS[100], "A"] = -0.07  # a limit-down day (limit 7 %)
    pnl.loc[DAYS[101], "A"] = -0.0699  # a hair under the limit still counts (1 % tolerance)
    pnl.loc[DAYS[102], "A"] = -0.05
    panel = type(panel)(pnl, panel.rolled, panel.traded, panel.kinds)
    locked = limit_locked(panel, {"A": 0.07})
    assert locked["A"].iloc[100]
    assert locked["A"].iloc[101]
    assert not locked["A"].iloc[102]
    assert not locked["B"].any()  # no limit given for B
    pos = pd.DataFrame({"A": np.arange(N, dtype=float), "B": 1.0}, index=DAYS)
    out = lock_positions(pos, locked)
    assert out["A"].iloc[100] == pos["A"].iloc[99]  # cannot trade on the locked row
    assert out["A"].iloc[101] == pos["A"].iloc[99]
    assert out["A"].iloc[102] == pos["A"].iloc[102]
    assert limit_locked(panel, 0.07)["A"].sum() == 2  # a float applies to every asset
    with pytest.raises(ConfigError, match="limit"):
        limit_locked(panel, {"A": 0.0})
    with pytest.raises(ConfigError, match="unknown asset"):
        limit_locked(panel, {"ZZ": 0.05})


def test_fx_adjust_returns_and_prices() -> None:
    days = DAYS[:5]
    rets = np.array([0.01, 0.02, -0.01, 0.0, 0.03])
    frames = {
        "BRLROOT": pd.DataFrame({"base_date": days, "ret": rets}),
        "USDROOT": pd.DataFrame({"base_date": days, "ret": rets}),
        "BRLSPR": pd.DataFrame({"base_date": days, "pnl": [1.0, 2.0, 3.0, 4.0, 5.0]}),
    }
    panel = asset_panel(frames)
    fx = pd.Series([0.20, 0.21, 0.20, 0.19, 0.20], index=days)  # USD per BRL
    out = fx_adjust(panel, {"BRL": fx}, {"BRLROOT": "BRL", "USDROOT": "USD", "BRLSPR": "BRL"})
    np.testing.assert_allclose(out.pnl["USDROOT"], rets)
    expected = (1 + rets[1:]) * (fx.to_numpy()[1:] / fx.to_numpy()[:-1]) - 1
    np.testing.assert_allclose(out.pnl["BRLROOT"].iloc[1:], expected)
    assert np.isnan(out.pnl["BRLROOT"].iloc[0])  # no previous level
    np.testing.assert_allclose(out.pnl["BRLSPR"], np.array([1.0, 2.0, 3.0, 4.0, 5.0]) * fx.to_numpy())
    assert out.rolled.equals(panel.rolled)
    with pytest.raises(ConfigError, match="fx"):
        fx_adjust(panel, {}, {"BRLROOT": "BRL"})
    with pytest.raises(ConfigError, match="unknown asset"):
        fx_adjust(panel, {"BRL": fx}, {"ZZ": "BRL"})
    with pytest.raises(ConfigError, match="fx"):
        fx_adjust(panel, {"BRL": -fx}, {"BRLROOT": "BRL"})


def test_review_lock_does_not_sell_out_when_the_asset_was_closed_the_row_before() -> None:
    keep = np.ones(N, dtype=bool)
    keep[30] = False
    rng = np.random.default_rng(2)
    frames = {
        "A": pd.DataFrame({"base_date": DAYS[keep], "ret": rng.normal(0, 0.001, keep.sum())}),
        "B": pd.DataFrame({"base_date": DAYS, "ret": rng.normal(0, 0.001, N)}),
    }
    panel = asset_panel(frames)
    pnl = panel.pnl.copy()
    pnl.loc[DAYS[31], "A"] = 0.08
    panel = type(panel)(pnl, panel.rolled, panel.traded, panel.kinds)
    pos = pd.DataFrame(1.0, index=panel.pnl.index, columns=panel.pnl.columns).where(
        panel.traded
    )  # NaN on A's closed row
    locked = limit_locked(panel, 0.07)
    assert locked["A"].iloc[31]
    out = lock_positions(pos, locked, panel.traded)
    assert out["A"].iloc[31] == 1.0  # keeps the last position it could have traded, not NaN = flat


def test_review_frame_base_with_slippage_or_volume_does_not_crash() -> None:
    panel = _panel()
    quote = pd.DataFrame(np.full((N, 2), 2e-4), index=DAYS, columns=["A", "B"])  # one float block
    out = execution_costs(panel, quote, volume=_volume(), slip_sigma=0.5)
    assert np.isfinite(out.to_numpy()).all()
    assert quote.to_numpy().max() == 2e-4  # the caller's frame is not modified


def test_review_fx_keeps_the_move_over_a_day_the_asset_did_not_trade() -> None:
    days = DAYS[:6]
    keep = np.array([True, True, False, True, True, True])
    frames = {
        "BRL": pd.DataFrame({"base_date": days[keep], "ret": 0.0}),
        "USD": pd.DataFrame({"base_date": days, "ret": 0.0}),
    }
    panel = asset_panel(frames)
    fx = pd.Series(0.2 * 1.01 ** np.arange(6), index=days)
    out = fx_adjust(panel, {"BRL": fx}, {"BRL": "BRL"})
    growth = float(np.prod(1 + out.pnl["BRL"].dropna().to_numpy()))
    assert growth == pytest.approx(1.01**5, rel=1e-12)  # the closed day's 1 % is in the next traded return


def test_slippage_after_a_data_gap_keeps_the_recent_volatility() -> None:
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2020-01-01", periods=600)
    pnl = rng.normal(0, np.where(np.arange(600) < 300, 0.05, 0.005))
    pnl[400:415] = np.nan
    panel = asset_panel({"A": pd.DataFrame({"base_date": days, "ret": pnl, "rolled": False})})
    cost = execution_costs(panel, {}, slip_sigma=1.0)["A"].to_numpy()
    assert cost[380:600].max() < 0.01  # not the 5 % of the years before
    assert cost[380:600].min() > 0.003

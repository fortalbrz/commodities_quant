"""Stress P&L, risk contributions and factor attribution."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.risk_models import (
    STRESS_WINDOWS,
    factor_attribution,
    risk_contributions,
    sector_factors,
    shock_stress,
    window_stress,
)

DAYS = pd.bdate_range("2008-06-02", "2009-03-31")


def _returns(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    r = pd.DataFrame(rng.normal(0, 0.01, (len(DAYS), 3)), index=DAYS, columns=["CL", "ZS", "GC"])
    r.loc["2008-09-15":"2008-12-31", "CL"] -= 0.01  # a drift down in the autumn
    return r


def test_shock_stress_is_exposure_times_shock() -> None:
    exp = pd.Series({"CL": 1_000_000.0, "ZS": -500_000.0, "GC": 0.0})
    res = shock_stress(exp, {"CL": -0.30, "ZS": -0.10})
    assert res.pnl == pytest.approx(-300_000.0 + 50_000.0)
    assert res.by_asset["CL"] == pytest.approx(-300_000.0)
    assert res.by_asset["GC"] == 0.0
    with pytest.raises(ConfigError, match="unknown"):
        shock_stress(exp, {"XX": -0.1})
    assert shock_stress(exp, {}).pnl == 0.0


def test_window_stress_compounds_the_window_and_reports_the_worst_day() -> None:
    r = _returns()
    exp = pd.Series({"CL": 1_000_000.0, "ZS": 500_000.0})
    res = window_stress(r, exp, *STRESS_WINDOWS["lehman_2008"])
    win = r.loc["2008-09-15":"2008-12-31", ["CL", "ZS"]]
    expected = (np.expm1(win.sum()) * exp).sum()  # log returns add over the window
    assert res.pnl == pytest.approx(float(expected))
    assert res.covered_days == len(win)
    assert res.worst_day_pnl == pytest.approx(float((win.apply(np.expm1) * exp).sum(axis=1).min()))
    assert res.pnl < 0
    assert not res.note


def test_window_stress_not_covered_is_nan_with_a_note(caplog) -> None:
    r = _returns().loc["2008-06-02":"2008-10-31"]
    exp = pd.Series({"CL": 1.0})
    partial = window_stress(r, exp, "2008-09-15", "2008-12-31")
    assert partial.covered_days > 0
    assert "covers" in partial.note
    none = window_stress(r, exp, "2020-02-20", "2020-04-21")
    assert np.isnan(none.pnl)
    assert none.covered_days == 0
    assert "stress" in caplog.text
    with pytest.raises(ConfigError, match="unknown"):
        window_stress(r, pd.Series({"XX": 1.0}), "2008-09-15", "2008-10-15")
    with pytest.raises(ConfigError, match="start"):
        window_stress(r, exp, "2009-01-01", "2008-01-01")


def test_risk_contributions_add_up_to_the_volatility() -> None:
    cov = np.array([[0.04, 0.01, 0.06], [0.01, 0.09, 0.02], [0.06, 0.02, 0.16]])
    w = np.array([0.5, 0.3, -0.2])
    out = risk_contributions(cov, w)
    vol = float(np.sqrt(w @ cov @ w))
    assert out.volatility == pytest.approx(vol)
    assert out.contribution.sum() == pytest.approx(vol)
    assert out.share.sum() == pytest.approx(1.0)
    assert out.contribution[2] < 0  # the short, diversifying position lowers risk
    zero = risk_contributions(cov, np.zeros(3))
    assert np.isnan(zero.share).all()
    with pytest.raises(ConfigError, match="shape"):
        risk_contributions(cov, np.ones(2))


def test_factor_attribution_splits_the_variance() -> None:
    rng = np.random.default_rng(1)
    n = 1500
    idx = pd.bdate_range("2015-01-01", periods=n)
    f = pd.DataFrame(rng.normal(0, 0.01, (n, 2)), index=idx, columns=["energy", "grains"])
    a = pd.DataFrame(
        {
            "CL": 1.2 * f["energy"] + rng.normal(0, 0.004, n),
            "HO": 0.9 * f["energy"] + rng.normal(0, 0.004, n),
            "ZS": 1.0 * f["grains"] + rng.normal(0, 0.006, n),
        }
    )
    w = pd.Series({"CL": 0.4, "HO": 0.3, "ZS": 0.3})
    res = factor_attribution(a, w, f)
    assert res.betas["energy"] == pytest.approx(0.4 * 1.2 + 0.3 * 0.9, abs=0.05)
    assert res.betas["grains"] == pytest.approx(0.3, abs=0.05)
    assert res.shares.sum() + res.idiosyncratic == pytest.approx(1.0)
    assert 0.8 < res.r2 < 1.0
    assert res.shares["energy"] > res.shares["grains"]
    assert res.r2 == pytest.approx(res.shares.sum())


def test_factor_attribution_degenerate_inputs_are_nan() -> None:
    idx = pd.bdate_range("2015-01-01", periods=10)
    a = pd.DataFrame({"CL": np.zeros(10)}, index=idx)
    f = pd.DataFrame({"m": np.arange(10.0)}, index=idx)
    res = factor_attribution(a, pd.Series({"CL": 1.0}), f)  # a constant portfolio return
    assert np.isnan(res.r2)
    few = factor_attribution(a.iloc[:2], pd.Series({"CL": 1.0}), f.iloc[:2])
    assert np.isnan(few.r2)


def test_sector_factors_are_equal_weight_sector_means() -> None:
    r = _returns()
    out = sector_factors(r, {"CL": "energy", "ZS": "grains", "GC": "metals"})
    assert list(out.columns) == ["energy", "grains", "metals"]
    pd.testing.assert_series_equal(out["energy"], r["CL"], check_names=False)
    two = sector_factors(r, {"CL": "x", "ZS": "x", "GC": "y"})
    pd.testing.assert_series_equal(two["x"], r[["CL", "ZS"]].mean(axis=1), check_names=False)
    with pytest.raises(ConfigError, match="unknown"):
        sector_factors(r, {"XX": "a"})

"""Opus review of the risk-models branch: each finding reproduced first."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError, services
from commodities_quant.risk_models import evt_var, fhs_var, shock_stress, window_stress
from tests.test_risk_models_service import long_settings  # ruff: ignore[unused-import]  (fixture)


def _hist() -> pd.DataFrame:
    days = pd.bdate_range("2008-06-02", "2009-03-31")
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.normal(0, 0.01, (len(days), 3)), index=days, columns=["CL", "NEW", "ZS"])
    r.loc[:"2008-12-31", "NEW"] = np.nan  # a root with no history in the window
    return r


def test_window_stress_missing_roots_make_the_total_nan_with_a_note(caplog) -> None:
    res = window_stress(_hist(), pd.Series({"CL": 1e6, "NEW": 1e6}), "2008-09-15", "2008-12-31")
    assert np.isnan(res.pnl)
    assert np.isnan(res.by_asset["NEW"])
    assert np.isfinite(res.by_asset["CL"])
    assert "NEW" in res.note
    assert "NEW" in caplog.text


def test_window_stress_counts_missing_days_in_the_note() -> None:
    r = _hist().drop(columns="NEW")
    r.loc["2008-10-10", "CL"] = np.nan
    res = window_stress(r, pd.Series({"CL": 1e6}), "2008-09-15", "2008-12-31")
    assert np.isfinite(res.pnl)
    assert "missing" in res.note


def test_shock_stress_accepts_a_series_and_a_nan_exposure_is_nan() -> None:
    exp = pd.Series({"CL": 1e6, "ZS": 5e5})
    assert shock_stress(exp, pd.Series({"CL": -0.3})).pnl == pytest.approx(-3e5)
    nan = shock_stress(pd.Series({"CL": 1e6, "ZS": np.nan}), {"CL": -0.3})
    assert np.isnan(nan.pnl)


def test_evt_with_coarse_ties_is_nan_not_an_absurd_number() -> None:
    r = np.round(np.random.default_rng(0).normal(0, 0.01, 20_000), 2)  # a tick as large as sigma
    res = evt_var(r, 0.99)
    assert np.isnan(res.var)
    assert "tie" in res.note


def test_fhs_rejects_a_negative_seed() -> None:
    with pytest.raises(ConfigError, match="seed"):
        fhs_var(np.random.default_rng(0).normal(0, 0.01, 300), 0.99, 1, 100, seed=-1)


def test_service_rejects_non_finite_or_absurd_weights(seeded) -> None:
    for bad in (float("nan"), float("inf"), 1e308):
        with pytest.raises(ConfigError, match="finite"):
            services.tail_risk_run(seeded, ["ZS", "ZC"], weights={"ZS": bad, "ZC": 0.5})
    with pytest.raises(ConfigError, match="zero"):
        services.tail_risk_run(seeded, ["ZS", "ZC"], weights={"ZS": 0.0, "ZC": 0.0})


def test_service_low_level_does_not_lose_the_other_methods(seeded) -> None:
    run = services.tail_risk_run(seeded, ["ZS", "ZC"], level=0.01)
    by = {r.method: r for r in run.results}
    assert np.isfinite(by["historical"].var)
    assert np.isnan(by["evt"].var)
    assert "0.5" in by["evt"].note


def test_backtest_ignores_days_without_a_var(long_settings, monkeypatch) -> None:  # ruff: ignore[redefined-while-unused]
    monkeypatch.setattr(services, "rolling_var", lambda r, *a, **k: pd.Series(np.nan, index=r.index))
    run = services.tail_risk_run(long_settings, ["ZS", "ZC"], window=900, sims=300)
    assert run.backtests == {}  # no VaR, no test: not "zero exceptions"


def test_zero_weight_roots_do_not_restrict_the_dates(seeded) -> None:
    one = services.tail_risk_run(seeded, ["ZS"], methods="historical")
    two = services.tail_risk_run(seeded, ["ZS", "ZC"], weights={"ZS": 1.0, "ZC": 0.0}, methods="historical")
    assert two.n_returns == one.n_returns
    assert two.weights == {"ZS": 1.0, "ZC": 0.0}

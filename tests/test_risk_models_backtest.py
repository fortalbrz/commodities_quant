"""VaR backtests: exceptions, Kupiec, Christoffersen and a point-in-time rolling VaR."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.risk_models import (
    christoffersen_cc,
    christoffersen_independence,
    kupiec_pof,
    rolling_var,
    var_exceptions,
)


def test_exceptions_follow_the_sign_convention() -> None:
    r = np.array([0.01, -0.03, -0.01, np.nan, -0.05])
    v = np.array([0.02, 0.02, 0.02, 0.02, 0.02])
    ex = var_exceptions(r, v)
    np.testing.assert_array_equal(ex, [False, True, False, False, True])
    s = var_exceptions(pd.Series(r), pd.Series(v))
    assert s.dtype == bool
    with pytest.raises(ConfigError, match="length"):
        var_exceptions(r, v[:3])


def test_kupiec_matches_the_hand_computed_statistic() -> None:
    n, x, p = 250, 8, 0.01
    lr = -2 * ((n - x) * math.log(1 - p) + x * math.log(p) - (n - x) * math.log(1 - x / n) - x * math.log(x / n))
    res = kupiec_pof(np.r_[np.ones(x, bool), np.zeros(n - x, bool)], 0.99)
    assert res.stat == pytest.approx(lr)
    assert res.pvalue == pytest.approx(math.erfc(math.sqrt(lr / 2)))
    assert res.n == n
    assert res.exceptions == x
    assert res.pvalue < 0.05  # 8 exceptions against 2.5 expected: rejected
    ok = kupiec_pof(np.r_[np.ones(3, bool), np.zeros(247, bool)], 0.99)
    assert ok.pvalue > 0.5


def test_kupiec_edges_zero_and_all_exceptions_are_finite() -> None:
    none = kupiec_pof(np.zeros(250, bool), 0.99)
    assert np.isfinite(none.stat)
    assert none.stat > 0  # 0 exceptions against 2.5 expected
    every = kupiec_pof(np.ones(50, bool), 0.99)
    assert np.isfinite(every.stat)
    assert every.pvalue < 1e-6
    assert np.isnan(kupiec_pof(np.array([], bool), 0.99).stat)
    with pytest.raises(ConfigError, match="level"):
        kupiec_pof(np.zeros(5, bool), 1.0)


def test_christoffersen_detects_clustering_that_kupiec_misses() -> None:
    n = 1000
    spread = np.zeros(n, bool)
    spread[::100] = True  # 10 exceptions, evenly spread: coverage and independence fine
    cluster = np.zeros(n, bool)
    cluster[500:510] = True  # the same 10 exceptions in one block
    assert kupiec_pof(spread, 0.99).pvalue == pytest.approx(kupiec_pof(cluster, 0.99).pvalue)
    assert christoffersen_independence(spread).pvalue > 0.5
    assert christoffersen_independence(cluster).pvalue < 0.01
    cc = christoffersen_cc(cluster, 0.99)
    assert cc.pvalue < 0.01
    assert cc.stat == pytest.approx(kupiec_pof(cluster, 0.99).stat + christoffersen_independence(cluster).stat)
    assert cc.pvalue == pytest.approx(math.exp(-cc.stat / 2))


def test_independence_with_no_pairs_is_nan_not_an_error() -> None:
    none = christoffersen_independence(np.zeros(100, bool))
    assert none.stat == 0.0
    assert none.pvalue == 1.0
    assert np.isnan(christoffersen_independence(np.array([True])).stat)


def _returns(n: int = 1500, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    vol = 0.01 * np.exp(np.cumsum(rng.normal(0, 0.05, n)) * 0.3)
    return pd.Series(rng.standard_normal(n) * vol, index=pd.bdate_range("2015-01-01", periods=n))


def test_rolling_var_is_point_in_time() -> None:
    r = _returns()
    for method in ("historical", "normal", "ewma"):
        base = rolling_var(r, method, 0.99, window=250)
        bumped = r.copy()
        bumped.iloc[900] = -0.5  # a shock on day 900
        after = rolling_var(bumped, method, 0.99, window=250)
        pd.testing.assert_series_equal(base.iloc[:901], after.iloc[:901])  # VaR for day t uses returns before t
        assert after.iloc[901] > base.iloc[901]
        assert base.iloc[:250].isna().all()
        assert base.iloc[250:].notna().all()


def test_rolling_fhs_and_coverage_on_clustered_returns() -> None:
    rng = np.random.default_rng(4)
    n = 1800
    r, s2 = np.empty(n), 1e-4
    for t in range(n):
        r[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = 2e-6 + 0.08 * r[t] ** 2 + 0.9 * s2
    series = pd.Series(r, index=pd.bdate_range("2015-01-01", periods=n))
    fhs = rolling_var(series, "fhs", 0.99, window=750, refit=63)
    hist = rolling_var(series, "historical", 0.99, window=750)
    assert fhs.iloc[750:].notna().all()
    ex_f, ex_h = var_exceptions(series, fhs), var_exceptions(series, hist)
    assert abs(ex_f.sum() - 0.01 * fhs.notna().sum()) < 8  # about 10 expected out of 1050
    assert christoffersen_independence(ex_f[750:]).pvalue > 0.01
    again = rolling_var(series, "fhs", 0.99, window=750, refit=63)
    pd.testing.assert_series_equal(fhs, again)
    assert ex_h.sum() >= 0


def test_rolling_argument_errors() -> None:
    r = _returns(300)
    with pytest.raises(ConfigError, match="method"):
        rolling_var(r, "magic", 0.99)
    with pytest.raises(ConfigError, match="window"):
        rolling_var(r, "historical", 0.99, window=5)
    with pytest.raises(ConfigError, match="refit"):
        rolling_var(r, "fhs", 0.99, window=100, refit=0)
    short = rolling_var(r.iloc[:100], "historical", 0.99, window=250)
    assert short.isna().all()  # too short: NaN, not an error

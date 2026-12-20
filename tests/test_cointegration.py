"""Cointegration: hedge ratios, Phillips-Ouliaris, the Kalman hedge (``cointegration``, ``stats`` extra)."""

from __future__ import annotations

import logging
import math
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")
from commodities_quant import cointegration
from commodities_quant.errors import DependencyError


def _pair(seed: int = 0, n: int = 800, beta: float = 2.0) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    x = np.cumsum(rng.standard_normal(n))
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.7 * u[t - 1] + rng.standard_normal()
    return pd.Series(1.0 + beta * x + u, index=idx, name="zs"), pd.Series(x, index=idx, name="zm")


@pytest.mark.parametrize("method", ["ols", "dols", "fmols", "ccr"])
def test_hedge_methods_recover_beta(method: str) -> None:
    y, x = _pair()
    res = cointegration.hedge_ratio(y, x, method=method)
    assert res.method == method
    assert abs(res.beta["zm"] - 2.0) < 0.06  # sampling error with AR(0.7) residuals at n = 800
    assert np.isfinite(res.se["zm"])
    assert res.se["zm"] > 0
    expected = y - res.alpha - res.beta["zm"] * x
    pd.testing.assert_series_equal(res.spread, expected.loc[res.spread.index], check_names=False, rtol=1e-10)
    assert 0 < res.half_life < 20
    assert res.sigma_eq == pytest.approx(float(res.spread.std()), rel=1e-12)


def test_hedge_two_regressors() -> None:
    y, x = _pair(1)
    rng = np.random.default_rng(99)  # not the seed of x: the regressors must differ
    w = pd.Series(np.cumsum(rng.standard_normal(len(x))), index=x.index, name="zl")
    res = cointegration.hedge_ratio(y + 0.5 * w, pd.concat([x, w], axis=1), method="dols")
    assert abs(res.beta["zm"] - 2.0) < 0.06
    assert abs(res.beta["zl"] - 0.5) < 0.06


def test_hedge_collinear_nan(caplog) -> None:
    _, x = _pair()
    with caplog.at_level(logging.WARNING):
        exact = cointegration.hedge_ratio(2 * x, x)
        const = cointegration.hedge_ratio(x, pd.Series(1.0, index=x.index, name="c"))
    assert math.isnan(exact.beta.iloc[0])
    assert math.isnan(const.beta.iloc[0])
    assert "hedge" in caplog.text


def test_hedge_unknown_method() -> None:
    from commodities_quant.errors import ConfigError

    y, x = _pair()
    with pytest.raises(ConfigError, match="method"):
        cointegration.hedge_ratio(y, x, method="nope")


def test_phillips_ouliaris() -> None:
    y, x = _pair()
    res = cointegration.phillips_ouliaris(y, x)
    assert res.test == "zt"
    assert res.pvalue < 0.01
    assert set(res.critical) == {"1%", "5%", "10%"}
    rng = np.random.default_rng(3)
    walk = pd.Series(np.cumsum(rng.standard_normal(len(x))), index=x.index)
    assert cointegration.phillips_ouliaris(walk, x).pvalue > 0.05


def test_kalman_no_lookahead() -> None:
    y, x = _pair(n=400)
    full = cointegration.kalman_hedge(y, x)
    cut = 250
    changed = cointegration.kalman_hedge(y.where(y.index < y.index[cut], 0.0), x)
    pd.testing.assert_frame_equal(full.iloc[:cut], changed.iloc[:cut])
    assert list(full.columns) == ["alpha", "beta", "spread", "spread_std", "zscore"]
    assert full.iloc[:60].isna().all().all()  # warm-up rows


def test_kalman_shift_invariant() -> None:
    y, x = _pair(n=400)
    base = cointegration.kalman_hedge(y, x)
    moved = cointegration.kalman_hedge(y - 5.0, x + 3.0)
    for col in ("beta", "spread", "zscore"):
        np.testing.assert_allclose(moved[col], base[col], atol=1e-10)


def test_kalman_tracks_beta_change() -> None:
    rng = np.random.default_rng(4)
    n = 1000
    x = np.cumsum(rng.standard_normal(n))
    beta = np.where(np.arange(n) < n // 2, 1.0, 2.0)
    idx = pd.bdate_range("2020-01-01", periods=n)
    y = pd.Series(beta * x + 0.5 * rng.standard_normal(n), index=idx)
    out = cointegration.kalman_hedge(y, pd.Series(x, index=idx))
    assert abs(out["beta"].iloc[-100:].mean() - 2.0) < 0.1
    assert abs(out["beta"].iloc[400:500].mean() - 1.0) < 0.1


def test_short_inputs_give_nan(caplog) -> None:
    y, x = _pair(n=8)
    with caplog.at_level(logging.WARNING):
        assert math.isnan(cointegration.hedge_ratio(y, x).beta.iloc[0])
        assert math.isnan(cointegration.phillips_ouliaris(y, x).stat)
        assert cointegration.kalman_hedge(y, x)["beta"].isna().all()


def test_missing_arch_raises_dependency_error(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "arch.unitroot.cointegration", None)
    y, x = _pair()
    with pytest.raises(DependencyError, match=r"commodities-quant\[stats\]"):
        cointegration.hedge_ratio(y, x, method="dols")

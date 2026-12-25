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
from commodities_quant.backend import gpu_available
from commodities_quant.errors import ConfigError, DependencyError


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


# --- Johansen -----------------------------------------------------------------------------------------------------


def _system(seed: int = 10, n: int = 500, ratio: float = 1.5) -> pd.DataFrame:
    """Two cointegrated series (a = ratio * b + AR noise) and an independent walk."""
    rng = np.random.default_rng(seed)
    b = np.cumsum(rng.standard_normal(n))
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.5 * u[t - 1] + rng.standard_normal()
    c = np.cumsum(rng.standard_normal(n))
    return pd.DataFrame({"a": ratio * b + u, "b": b, "c": c}, index=pd.bdate_range("2020-01-01", periods=n))


@pytest.mark.parametrize("det_order", [-1, 0, 1])
@pytest.mark.parametrize("k_ar_diff", [1, 2, 3])
def test_johansen_matches_statsmodels(det_order: int, k_ar_diff: int) -> None:
    import warnings

    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    levels = _system()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = cointegration.johansen(levels, det_order=det_order, k_ar_diff=k_ar_diff, bootstrap=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # statsmodels' own ComplexWarning
        ref = coint_johansen(levels.to_numpy(), det_order, k_ar_diff)
    np.testing.assert_allclose(res.trace, ref.lr1, rtol=1e-8)
    np.testing.assert_allclose(res.max_eig, ref.lr2, rtol=1e-8)
    np.testing.assert_allclose(res.eigenvalues, np.real(ref.eig), rtol=1e-8)
    np.testing.assert_allclose(res.crit_trace, ref.cvt, rtol=1e-12)
    np.testing.assert_allclose(res.crit_max, ref.cvm, rtol=1e-12)
    assert np.isnan(res.pvalue_trace).all()
    assert res.bootstrap == 0


@pytest.mark.parametrize("det_order", [-1, 0, 1])
def test_johansen_no_lagged_differences(det_order: int) -> None:
    """k_ar_diff = 0: the reduced-rank regression of the differences on the previous row's level (Johansen 1991)."""
    levels = _system()
    res = cointegration.johansen(levels, det_order=det_order, k_ar_diff=0, bootstrap=0)
    x = levels.to_numpy().copy()
    if det_order > -1:
        vander = np.vander(np.linspace(-1, 1, len(x)), det_order + 1)
        x -= vander @ np.linalg.lstsq(vander, x, rcond=None)[0]
    dx, lag = np.diff(x, axis=0), x[:-1]
    if det_order > -1:
        dx, lag = dx - dx.mean(axis=0), lag - lag.mean(axis=0)
    t = len(dx)
    s00, s0k, skk = dx.T @ dx / t, dx.T @ lag / t, lag.T @ lag / t
    eig = np.sort(np.linalg.eigvals(np.linalg.solve(skk, s0k.T @ np.linalg.solve(s00, s0k))).real)[::-1]
    np.testing.assert_allclose(res.eigenvalues, eig, rtol=1e-8)
    np.testing.assert_allclose(res.trace, -t * np.cumsum(np.log(1 - eig)[::-1])[::-1], rtol=1e-8)


def test_johansen_rank() -> None:
    res = cointegration.johansen(_system(), k_ar_diff=1, bootstrap=0)
    assert res.rank == res.rank_asymptotic == 1
    assert list(res.beta.index) == ["a", "b", "c"]
    assert res.beta.iloc[0, 0] == 1.0
    assert abs(res.beta.loc["b"].iloc[0] + 1.5) < 0.05
    assert res.nobs == 500 - 1 - 1
    assert res.det_order == 0


def test_lag_selection_bic() -> None:
    rng = np.random.default_rng(11)
    n = 1500
    x = np.zeros((n, 2))
    for t in range(3, n):  # a VAR(3) in levels
        x[t] = 0.5 * x[t - 1] + 0.3 * x[t - 2] + 0.19 * x[t - 3] + rng.standard_normal(2)
    res = cointegration.johansen(pd.DataFrame(x, columns=["p", "q"]), bootstrap=0)
    assert res.k_ar_diff == 2


def test_johansen_collinear_nan(caplog) -> None:
    levels = _system()
    levels["d"] = 2 * levels["b"]
    with caplog.at_level(logging.WARNING):
        res = cointegration.johansen(levels, k_ar_diff=1, bootstrap=0)
    assert np.isnan(res.trace).all()
    assert "johansen" in caplog.text


def test_johansen_bounds() -> None:
    from commodities_quant.errors import ConfigError

    with pytest.raises(ConfigError, match=r"2\.\.12"):
        cointegration.johansen(_system()[["a"]], bootstrap=0)
    wide = pd.DataFrame(np.cumsum(np.random.default_rng(0).standard_normal((300, 13)), axis=0))
    with pytest.raises(ConfigError, match=r"2\.\.12"):
        cointegration.johansen(wide, bootstrap=0)
    with pytest.raises(ConfigError, match="det_order"):
        cointegration.johansen(_system(), det_order=2, bootstrap=0)


def test_johansen_short_gives_nan(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        res = cointegration.johansen(_system(n=12), bootstrap=0)
    assert np.isnan(res.trace).all()
    assert res.rank is None
    assert res.rank_asymptotic is None


def test_johansen_hedge() -> None:
    levels = _system()
    res = cointegration.hedge_ratio(levels["a"], levels["b"], method="johansen")
    assert abs(res.beta["b"] - 1.5) < 0.05
    assert np.isnan(res.se["b"])  # no standard error for the normalised vector


# --- Johansen bootstrap -------------------------------------------------------------------------------------------


def _walks(seed: int, n: int = 300, m: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(np.cumsum(rng.standard_normal((n, m)), axis=0), columns=[f"w{i}" for i in range(m)])


def test_bootstrap_pvalues_range() -> None:
    res = cointegration.johansen(_system(), k_ar_diff=1, bootstrap=99, seed=0)
    done = res.pvalue_trace[np.isfinite(res.pvalue_trace)]
    assert len(done) >= 1
    assert res.bootstrap == 99
    assert ((done >= 1 / 100) & (done <= 1)).all()


def test_bootstrap_rank() -> None:
    res = cointegration.johansen(_system(), k_ar_diff=1, bootstrap=199, seed=0)
    assert res.rank == 1
    assert res.pvalue_trace[0] <= 0.05 < res.pvalue_trace[1]
    assert np.isnan(res.pvalue_trace[2])  # sequential: stops at the first rank not rejected


def test_bootstrap_null_rank0() -> None:
    res = cointegration.johansen(_walks(20), k_ar_diff=1, bootstrap=199, seed=0)
    assert res.rank == 0
    assert res.pvalue_trace[0] > 0.05


def test_bootstrap_seeded() -> None:
    levels = _walks(21)
    first = cointegration.johansen(levels, k_ar_diff=1, bootstrap=99, seed=3)
    again = cointegration.johansen(levels, k_ar_diff=1, bootstrap=99, seed=3)
    other = cointegration.johansen(levels, k_ar_diff=1, bootstrap=99, seed=4)
    assert np.isfinite(first.pvalue_trace[0])
    np.testing.assert_array_equal(first.pvalue_trace, again.pvalue_trace)
    assert first.pvalue_trace[0] != other.pvalue_trace[0]


@pytest.mark.parametrize("det_order", [-1, 0, 1])
@pytest.mark.parametrize("k_ar_diff", [0, 2])
def test_bootstrap_cases_run(det_order: int, k_ar_diff: int) -> None:
    res = cointegration.johansen(_system(n=200), det_order=det_order, k_ar_diff=k_ar_diff, bootstrap=19, seed=1)
    assert np.isfinite(res.pvalue_trace[0])


def test_bootstrap_size() -> None:
    rejected = 0
    for seed in range(100):
        res = cointegration.johansen(_walks(1000 + seed, n=200), k_ar_diff=1, bootstrap=99, seed=seed)
        rejected += res.pvalue_trace[0] <= 0.05
    assert 0.01 <= rejected / 100 <= 0.12


@pytest.mark.skipif(not gpu_available(), reason="no usable GPU")
def test_bootstrap_gpu_equals_cpu() -> None:
    levels = _system(n=200)
    cpu = cointegration.johansen(levels, k_ar_diff=1, bootstrap=49, seed=0, device="cpu")
    gpu = cointegration.johansen(levels, k_ar_diff=1, bootstrap=49, seed=0, device="gpu")
    np.testing.assert_allclose(cpu.pvalue_trace, gpu.pvalue_trace, rtol=1e-9)


def test_dols_short_sample_stable() -> None:
    """On a short sample a constant shift of x (appended stored data) leaves the DOLS hedge ratio unchanged."""
    y, x = _pair(5, n=41)
    a = cointegration.hedge_ratio(y, x, method="dols")
    b = cointegration.hedge_ratio(y + 0.37, x - 3.1, method="dols")
    assert a.beta["zm"] == pytest.approx(b.beta["zm"], rel=1e-8)
    assert abs(a.beta["zm"] - 2.0) < 0.5


# --- final review fixes -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("k_ar_diff", [10, 11, 24])
def test_johansen_too_many_lags_gives_nan(caplog, k_ar_diff: int) -> None:
    import warnings

    levels = _system(n=24)
    with warnings.catch_warnings(), caplog.at_level(logging.WARNING):
        warnings.simplefilter("error")
        res = cointegration.johansen(levels, k_ar_diff=k_ar_diff, bootstrap=19)
    assert np.isnan(res.trace).all()
    assert res.rank is None  # NaN must not read as "not cointegrated"
    assert res.rank_asymptotic is None
    assert "johansen" in caplog.text


def test_johansen_negative_lags_config_error() -> None:
    from commodities_quant.errors import ConfigError

    with pytest.raises(ConfigError, match="k_ar_diff"):
        cointegration.johansen(_system(), k_ar_diff=-1, bootstrap=0)


@pytest.mark.parametrize("method", ["ols", "dols", "fmols", "ccr", "johansen"])
def test_hedge_with_trend_removes_it(method: str) -> None:
    rng = np.random.default_rng(12)
    n = 300
    idx = pd.bdate_range("2020-01-01", periods=n)
    x = pd.Series(np.cumsum(rng.standard_normal(n)), index=idx, name="x")
    y = pd.Series(2 * x + 0.05 * np.arange(n) + rng.standard_normal(n), index=idx)
    res = cointegration.hedge_ratio(y, x, method=method, trend="ct")
    assert abs(res.beta["x"] - 2.0) < 0.1
    assert res.trend == pytest.approx(0.05, abs=0.01)
    assert res.sigma_eq < 1.3  # the noise only; a spread keeping the trend has a std near 4.5
    assert res.half_life < 2


def test_hedge_without_intercept() -> None:
    y, x = _pair()
    res = cointegration.hedge_ratio(y - 1.0, x, method="ols", trend="n")
    assert res.alpha == 0.0
    assert res.trend == 0.0


def test_bootstrap_memory_is_bounded(monkeypatch) -> None:
    import tracemalloc

    levels = _walks(30, n=1500)
    full = cointegration.johansen(levels, k_ar_diff=1, bootstrap=499, seed=0)
    monkeypatch.setattr(cointegration, "JOHANSEN_MAX_BYTES", 8 * 2**20)
    tracemalloc.start()
    small = cointegration.johansen(levels, k_ar_diff=1, bootstrap=499, seed=0)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    np.testing.assert_array_equal(small.pvalue_trace, full.pvalue_trace)  # chunking changes nothing
    assert peak < 60 * 2**20


def test_bootstrap_drops_failed_replicates(monkeypatch, caplog) -> None:
    real = cointegration._bootstrap_trace

    def some_fail(*args, **kwargs):
        stars = real(*args, **kwargs).copy()
        stars[:10] = np.nan  # replicates whose moment matrices were not positive definite
        return stars

    monkeypatch.setattr(cointegration, "_bootstrap_trace", some_fail)
    with caplog.at_level(logging.WARNING):
        res = cointegration.johansen(_system(), k_ar_diff=1, bootstrap=99, seed=0)
    assert res.pvalue_trace[0] == pytest.approx(1 / 90)  # (1 + 0) / (89 + 1): only the 89 usable replicates count
    assert res.bootstrap == 99
    assert "10 bootstrap replicate" in caplog.text


def test_asymptotic_rank_is_warned(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        res = cointegration.johansen(_system(), k_ar_diff=1, bootstrap=0)
    assert res.rank == res.rank_asymptotic
    assert "asymptotic" in caplog.text
    assert "bootstrap" in caplog.text


def test_johansen_hedge_does_not_warn_asymptotic(caplog) -> None:
    levels = _system()
    with caplog.at_level(logging.WARNING):
        cointegration.hedge_ratio(levels["a"], levels["b"], method="johansen")
    assert "asymptotic" not in caplog.text  # the hedge uses only the vector, never the rank


def test_a_negative_seed_is_refused() -> None:
    levels = pd.DataFrame(np.random.default_rng(0).normal(size=(200, 2)).cumsum(axis=0), columns=["a", "b"])
    with pytest.raises(ConfigError, match="seed must be >= 0"):
        cointegration.johansen(levels, seed=-1)

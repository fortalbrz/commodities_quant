"""Lead-lag estimation (``leadlag``)."""

from __future__ import annotations

import logging
import math
import sys

import numpy as np
import pandas as pd
import pytest

from commodities_quant import leadlag
from commodities_quant.backend import gpu_available


def _ar1(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    e = rng.standard_normal(n)
    out = np.empty(n)
    out[0] = e[0]
    for t in range(1, n):
        out[t] = phi * out[t - 1] + e[t]
    return out


def _planted(seed: int = 0, n: int = 600, lag: int = 3) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    x = _ar1(rng, n + lag, 0.3)
    y = 0.6 * x[:-lag] + rng.standard_normal(n)
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(x[lag:], index=idx, name="x"), pd.Series(y, index=idx, name="y")


def test_planted_lag_recovered() -> None:
    x, y = _planted()
    res = leadlag.cross_correlation(x, y, max_lag=10)
    assert res.best_lag == 3
    assert res.pvalue < 1e-6
    assert res.llr > 1
    assert list(res.lags) == list(range(-10, 11))
    back = leadlag.cross_correlation(y, x, max_lag=10)
    assert back.best_lag == -3
    assert back.llr < 1


def test_null_pvalue_calibrated() -> None:
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=250)
    hits = 0
    for _ in range(300):
        x = pd.Series(_ar1(rng, 250, 0.5), index=idx)
        y = pd.Series(_ar1(rng, 250, 0.5), index=idx)
        hits += leadlag.cross_correlation(x, y, max_lag=10).pvalue < 0.05
    assert 0.02 <= hits / 300 <= 0.09


def test_prewhiten_order() -> None:
    rng = np.random.default_rng(2)
    e = rng.standard_normal(2000)
    ar2 = np.zeros(2000)
    for t in range(2, 2000):
        ar2[t] = 0.5 * ar2[t - 1] - 0.3 * ar2[t - 2] + e[t]
    resid, order = leadlag.prewhiten(pd.Series(ar2))
    assert order == 2
    assert len(resid) == 2000 - 2
    assert leadlag.prewhiten(pd.Series(rng.standard_normal(2000)))[1] == 0


def test_sidak_pvalue() -> None:
    assert leadlag.sidak_pvalue(0.0, 100, 21) == 1.0
    z = 0.25 * math.sqrt(100)
    phi = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    assert leadlag.sidak_pvalue(0.25, 100, 21) == pytest.approx(1 - (2 * phi - 1) ** 21, rel=1e-12)
    assert leadlag.sidak_pvalue(-0.25, 100, 21) == leadlag.sidak_pvalue(0.25, 100, 21)


def test_ccf_aligns_and_drops_nan() -> None:
    x, y = _planted(n=300)
    y = y.shift(5, freq="B")  # a different, partly overlapping index
    y.iloc[[10, 20, 30]] = np.nan
    common = x.dropna().index.intersection(y.dropna().index)
    res = leadlag.cross_correlation(x, y, max_lag=5, prewhiten=False)
    assert res.n == len(common)


def test_max_lag_clipped(caplog) -> None:
    x, y = _planted(n=40)
    with caplog.at_level(logging.WARNING):
        res = leadlag.cross_correlation(x, y, max_lag=30, prewhiten=False)
    assert list(res.lags) == list(range(-10, 11))
    assert "max_lag" in caplog.text


def _frame(seed: int = 3, n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = _ar1(rng, n + 4, 0.2)
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame(
        {
            "a": base[4:],
            "b": 0.5 * base[2:-2] + rng.standard_normal(n),
            "c": 0.4 * base[:-4] + rng.standard_normal(n),
            "d": rng.standard_normal(n),
        },
        index=idx,
    )


def test_matrix_agrees_with_pairs() -> None:
    frame = _frame()
    mat = leadlag.lead_lag_matrix(frame, max_lag=6, prewhiten=False)
    for i in frame.columns:
        for j in frame.columns:
            if i == j:
                continue
            pair = leadlag.cross_correlation(frame[i], frame[j], max_lag=6, prewhiten=False)
            assert mat.best_lag.loc[i, j] == pair.best_lag
            assert mat.best_corr.loc[i, j] == pytest.approx(pair.best_corr, rel=1e-12)
            assert mat.pvalue.loc[i, j] == pytest.approx(pair.pvalue, rel=1e-9, abs=1e-300)
            assert mat.llr.loc[i, j] == pytest.approx(pair.llr, rel=1e-12)
    lags = mat.best_lag.to_numpy()
    np.testing.assert_array_equal(lags, -lags.T)  # antisymmetric
    assert mat.best_lag.loc["a", "b"] == 2
    assert mat.best_lag.loc["a", "c"] == 4
    two = leadlag.lead_lag_matrix(frame[["a", "c"]], max_lag=6)
    pair = leadlag.cross_correlation(frame["a"], frame["c"], max_lag=6)
    assert two.best_corr.loc["a", "c"] == pytest.approx(pair.best_corr, rel=1e-12)


@pytest.mark.skipif(not gpu_available(), reason="no usable GPU")
def test_matrix_gpu_equals_cpu() -> None:
    frame = _frame()
    cpu = leadlag.lead_lag_matrix(frame, max_lag=6, device="cpu")
    gpu = leadlag.lead_lag_matrix(frame, max_lag=6, device="gpu")
    pd.testing.assert_frame_equal(cpu.best_corr, gpu.best_corr, rtol=1e-9)
    pd.testing.assert_frame_equal(cpu.best_lag, gpu.best_lag)


def test_short_inputs_give_nan(caplog) -> None:
    x, y = _planted(n=5)
    with caplog.at_level(logging.WARNING):
        res = leadlag.cross_correlation(x, y)
        mat = leadlag.lead_lag_matrix(pd.DataFrame({"x": x, "y": y}))
    assert math.isnan(res.best_corr)
    assert math.isnan(res.pvalue)
    assert mat.best_corr.isna().all().all()
    assert "lead-lag" in caplog.text


# --- Hayashi-Yoshida ----------------------------------------------------------------------------------------------


def _levels(seed: int, n: int, lag: int) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    latent = np.cumsum(rng.standard_normal(n + lag))
    idx = pd.bdate_range("2020-01-01", periods=n)
    x = pd.Series(latent[lag:], index=idx)
    y = pd.Series(latent[:-lag] + 0.3 * rng.standard_normal(n), index=idx)
    return x, y


def test_hy_same_calendar_matches_ccf() -> None:
    x, y = _levels(4, 400, 2)
    res = leadlag.hayashi_yoshida(x, y, max_lag=5)
    rx, ry = np.diff(x.to_numpy()), np.diff(y.to_numpy())
    norm = math.sqrt(np.sum(rx**2) * np.sum(ry**2))
    for k, value in zip(res.lags, res.corr, strict=True):
        expected = np.sum(rx[: len(rx) - k] * ry[k:]) if k >= 0 else np.sum(rx[-k:] * ry[: len(ry) + k])
        assert value == pytest.approx(expected / norm, rel=1e-10, abs=1e-14)
    assert res.best_lag == 2
    assert res.n_x == res.n_y == 399


def test_hy_two_calendars() -> None:
    x, y = _levels(5, 800, 2)
    rng = np.random.default_rng(6)
    days = rng.permutation(np.arange(1, 799))
    x = x.drop(x.index[days[:80]])  # each series misses its own 10 % of the days
    y = y.drop(y.index[days[80:160]])
    res = leadlag.hayashi_yoshida(x, y, max_lag=6)
    assert res.best_lag == 2
    assert res.best_corr > 0.5
    assert (res.n_x, res.n_y) == (len(x) - 1, len(y) - 1)  # own observations, nothing filled
    assert leadlag.hayashi_yoshida(y, x, max_lag=6).best_lag == -2


def test_hy_short_gives_nan(caplog) -> None:
    x, y = _levels(7, 6, 1)
    with caplog.at_level(logging.WARNING):
        res = leadlag.hayashi_yoshida(x, y)
    assert math.isnan(res.best_corr)
    assert "lead-lag" in caplog.text


@pytest.mark.skipif(not gpu_available(), reason="no usable GPU")
def test_hy_gpu_equals_cpu() -> None:
    x, y = _levels(8, 500, 3)
    cpu = leadlag.hayashi_yoshida(x, y, device="cpu")
    gpu = leadlag.hayashi_yoshida(x, y, device="gpu")
    np.testing.assert_allclose(cpu.corr, gpu.corr, rtol=1e-9)


# --- Granger ------------------------------------------------------------------------------------------------------


def _granger_pair(seed: int = 9, n: int = 600) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    y = np.zeros(n)
    e = rng.standard_normal(n)
    for t in range(2, n):
        y[t] = 0.3 * y[t - 1] + 0.5 * x[t - 2] + e[t]
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(x, index=idx), pd.Series(y, index=idx)


def test_granger_direction() -> None:
    x, y = _granger_pair()
    res = leadlag.granger(x, y, max_lag=6)
    assert res.lag == 2
    assert res.p_xy < 1e-6
    assert res.p_yx > 0.01


def test_granger_matches_statsmodels() -> None:
    """Each direction equals statsmodels' HC1 Wald F test of the other series' lags."""
    import statsmodels.api as sm

    x, y = _granger_pair()
    res = leadlag.granger(x, y, max_lag=6)
    p = res.lag

    def robust_f(own: pd.Series, other: pd.Series) -> tuple[float, float]:
        design = pd.concat(
            [own.shift(i).rename(f"own{i}") for i in range(1, p + 1)]
            + [other.shift(i).rename(f"other{i}") for i in range(1, p + 1)],
            axis=1,
        ).iloc[p:]
        fit = sm.OLS(own.iloc[p:], sm.add_constant(design)).fit(cov_type="HC1")
        test = fit.wald_test([f"other{i} = 0" for i in range(1, p + 1)], use_f=True, scalar=True)
        return float(test.statistic), float(test.pvalue)

    f_xy, p_xy = robust_f(y, x)
    f_yx, _ = robust_f(x, y)
    assert res.f_xy == pytest.approx(f_xy, rel=1e-8)
    assert res.p_xy == pytest.approx(p_xy, rel=1e-6, abs=1e-300)
    assert res.f_yx == pytest.approx(f_yx, rel=1e-8)
    assert res.n == len(x) - p


def test_granger_missing_scipy(monkeypatch) -> None:
    from commodities_quant.errors import DependencyError

    monkeypatch.setitem(sys.modules, "scipy.stats", None)
    x, y = _granger_pair()
    with pytest.raises(DependencyError, match=r"commodities-quant\[stats\]"):
        leadlag.granger(x, y)


def test_granger_short_gives_nan(caplog) -> None:
    x, y = _granger_pair(n=8)
    with caplog.at_level(logging.WARNING):
        res = leadlag.granger(x, y)
    assert math.isnan(res.f_xy)
    assert math.isnan(res.p_yx)


# --- final review fixes -------------------------------------------------------------------------------------------


def _shared_vol_pair(rng: np.random.Generator, n: int = 500) -> tuple[pd.Series, pd.Series]:
    """No lead-lag at all, but both series share one GARCH(1, 1) volatility (as related commodities do)."""
    sigma2, out = np.empty(n), np.empty((n, 2))
    sigma2[0], eps_prev = 1.0, 0.0
    shocks = rng.standard_normal((n, 2))
    for t in range(n):
        if t:
            sigma2[t] = 0.02 + 0.15 * eps_prev**2 + 0.83 * sigma2[t - 1]
        out[t] = np.sqrt(sigma2[t]) * shocks[t]
        eps_prev = out[t, 0]
    return pd.Series(out[:, 0]), pd.Series(out[:, 1])


def test_pvalues_robust_to_shared_volatility() -> None:
    rng = np.random.default_rng(2024)
    ccf_rejects = granger_rejects = 0
    runs = 300
    for _ in range(runs):
        x, y = _shared_vol_pair(rng)
        ccf_rejects += leadlag.cross_correlation(x, y, max_lag=10).pvalue < 0.05
        granger_rejects += leadlag.granger(x, y, max_lag=5).p_xy < 0.05
    assert ccf_rejects / runs <= 0.09
    assert granger_rejects / runs <= 0.09


@pytest.mark.parametrize("prewhiten", [False, True])
def test_matrix_skips_constant_column(caplog, prewhiten: bool) -> None:
    frame = _frame()[["a", "b"]].assign(c=1.0)
    with caplog.at_level(logging.WARNING):
        mat = leadlag.lead_lag_matrix(frame, max_lag=6, prewhiten=prewhiten)
    assert mat.best_lag.loc["a", "b"] == 2
    assert mat.best_lag["c"].isna().all()
    assert mat.best_lag.loc["c"].isna().all()
    assert "c" in caplog.text

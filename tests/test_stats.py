"""Mean-reversion statistics: half-life (xp, CPU/GPU), ADF and Engle-Granger (statsmodels)."""

from __future__ import annotations

import inspect
import math
import sys

import numpy as np
import pandas as pd
import pytest

from commodities_quant import DependencyError, gpu_available
from commodities_quant.stats import adf, engle_granger, half_life

HAS_GPU = gpu_available()


def ar1(phi: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eps = rng.normal(0, 1, n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


def test_half_life_ar1() -> None:
    hl = half_life(pd.Series(ar1(0.9, 20_000, 3)), device="cpu")
    assert isinstance(hl, float)
    assert hl == pytest.approx(math.log(2) / -math.log(0.9), rel=0.05)


def test_half_life_columns() -> None:
    frame = pd.DataFrame({f"phi{p}": ar1(p, 20_000, i) for i, p in enumerate((0.5, 0.9, 0.97))})
    out = half_life(frame, device="cpu")
    assert isinstance(out, pd.Series)
    assert list(out.index) == list(frame.columns)
    for p, value in zip((0.5, 0.9, 0.97), out, strict=True):
        assert value == pytest.approx(math.log(2) / -math.log(p), rel=0.08)
    arr = half_life(frame.to_numpy(), device="cpu")
    np.testing.assert_allclose(arr, out.to_numpy())


def _pairwise_reference(x: np.ndarray) -> float:
    prev, cur = x[:-1], x[1:]
    ok = np.isfinite(prev) & np.isfinite(cur)
    b = np.polyfit(prev[ok], (cur - prev)[ok], 1)[0]
    return -math.log(2) / math.log(1 + b)


def test_half_life_edge_columns() -> None:  # Review Focus 5
    holed = ar1(0.8, 2_000, 5)
    holed[::13] = np.nan
    walk = np.cumsum(np.random.default_rng(9).normal(0, 1, 2_000))
    frame = pd.DataFrame({"holed": holed, "const": 3.0, "walk": walk, "short": np.r_[np.arange(8.0), [np.nan] * 1_992]})
    out = half_life(frame, device="cpu")
    assert out["holed"] == pytest.approx(_pairwise_reference(holed), rel=1e-9)
    assert math.isnan(out["const"])
    assert out["walk"] > 100 or math.isinf(out["walk"])
    assert math.isnan(out["short"])
    if HAS_GPU:
        gpu = half_life(frame, device="gpu")
        np.testing.assert_allclose(gpu.to_numpy(), out.to_numpy(), rtol=1e-9, equal_nan=True)


def test_half_life_explosive_is_inf() -> None:
    x = np.cumprod(np.full(200, 1.01))
    assert math.isinf(half_life(pd.Series(x), device="cpu"))


def test_adf() -> None:
    stationary = adf(pd.Series(ar1(0.5, 2_000, 1)))
    walk = adf(pd.Series(np.cumsum(np.random.default_rng(2).normal(0, 1, 2_000))))
    assert stationary.pvalue < 0.01
    assert walk.pvalue > 0.1
    assert set(stationary.critical) == {"1%", "5%", "10%"}
    assert stationary.nobs > 1_900


def test_engle_granger_recovers_beta() -> None:
    idx = pd.bdate_range("2020-01-01", periods=3_000)
    x = pd.Series(np.cumsum(np.random.default_rng(4).normal(0, 1, len(idx))), index=idx)
    y = 2.0 * x + 5.0 + pd.Series(ar1(0.6, len(idx), 6), index=idx)
    res = engle_granger(y, x)
    assert res.beta == pytest.approx(2.0, rel=0.01)
    assert res.alpha == pytest.approx(5.0, abs=0.5)
    assert res.pvalue < 0.01
    assert res.residual.index.equals(idx)
    assert res.half_life == pytest.approx(math.log(2) / -math.log(0.6), rel=0.2)


def test_missing_statsmodels_raises_dependency_error(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "statsmodels.tsa.stattools", None)
    with pytest.raises(DependencyError, match=r"commodities-quant\[stats\]"):
        adf(pd.Series(ar1(0.5, 200, 1)))
    with pytest.raises(ImportError):
        engle_granger(pd.Series(np.arange(50.0)), pd.Series(np.arange(50.0)))


def test_degenerate_inputs_give_nan_not_errors(caplog) -> None:
    const = pd.Series(np.full(100, 3.0))
    for bad in (const, pd.Series(np.full(100, np.nan)), pd.Series([1.0, 2.0])):
        res = adf(bad)
        assert math.isnan(res.stat)
        assert math.isnan(res.pvalue)
    idx_a = pd.bdate_range("2020-01-01", periods=50)
    idx_b = pd.bdate_range("2021-01-01", periods=50)
    disjoint = engle_granger(pd.Series(np.arange(50.0), index=idx_a), pd.Series(np.arange(50.0), index=idx_b))
    assert math.isnan(disjoint.pvalue)
    assert disjoint.residual.empty
    noise = pd.Series(np.random.default_rng(3).normal(0, 1, 300))
    flat_x = engle_granger(noise, pd.Series(np.full(300, 2.0)))
    assert math.isnan(flat_x.pvalue)  # no confident "cointegrated" verdict on a constant regressor
    assert math.isnan(flat_x.beta)
    assert "engle_granger" in caplog.text
    assert "adf" in caplog.text


def test_engle_granger_only_constant_trend() -> None:
    # The hedge regression always has a constant; a `trend` argument would test another regression than the residual.
    assert "trend" not in inspect.signature(engle_granger).parameters

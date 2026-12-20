"""Black-76 prices, Greeks and implied vols on xp."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from commodities_quant import array_module, gpu_available
from commodities_quant.backend import is_device_array
from commodities_quant.options import black76_greeks, black76_price


def _ref(f: float, k: float, t: float, s: float, r: float, call: bool) -> float:
    """Independent scalar Black-76 with libm's erfc."""

    def n(x: float) -> float:
        return 0.5 * math.erfc(-x / math.sqrt(2.0))  # erfc keeps tail accuracy

    d1 = (math.log(f / k) + 0.5 * s * s * t) / (s * math.sqrt(t))
    d2 = d1 - s * math.sqrt(t)
    df = math.exp(-r * t)
    return df * (f * n(d1) - k * n(d2)) if call else df * (k * n(-d2) - f * n(-d1))


def test_haug_reference() -> None:
    for call in (True, False):
        v = float(black76_price(19.0, 19.0, 0.75, 0.28, 0.10, is_call=call))
        assert abs(v - 1.7011) < 5e-5


def test_scalar_reference() -> None:
    for f in np.linspace(50, 150, 5):
        for t in (0.1, 1.0, 3.0):
            for s in (0.1, 0.3, 0.8):
                for call in (True, False):
                    got = float(black76_price(f, 100.0, t, s, 0.03, is_call=call))
                    assert got == pytest.approx(_ref(f, 100.0, t, s, 0.03, call), rel=1e-12, abs=1e-14 * f)


def test_put_call_parity() -> None:
    f = np.linspace(60, 140, 41)
    c = black76_price(f, 100.0, 0.7, 0.35, 0.05, is_call=True)
    p = black76_price(f, 100.0, 0.7, 0.35, 0.05, is_call=False)
    np.testing.assert_allclose(c - p, math.exp(-0.05 * 0.7) * (f - 100.0), rtol=0, atol=1e-12 * 140)


@pytest.mark.parametrize("call", [True, False])
def test_greeks_finite_differences(call) -> None:
    f, k, t, s, r = 103.0, 100.0, 0.8, 0.3, 0.04
    g = black76_greeks(f, k, t, s, r, is_call=call)

    def v(**kw):
        args = {"f": f, "k": k, "t": t, "sigma": s, "r": r} | kw
        return float(black76_price(args["f"], args["k"], args["t"], args["sigma"], args["r"], is_call=call))

    hf, hs, ht, hr = f * 1e-4, 1e-6, 1e-6, 1e-6
    assert float(g["delta"]) == pytest.approx((v(f=f + hf) - v(f=f - hf)) / (2 * hf), rel=1e-6)
    assert float(g["gamma"]) == pytest.approx((v(f=f + hf) - 2 * v() + v(f=f - hf)) / hf**2, rel=1e-5)
    assert float(g["vega"]) == pytest.approx((v(sigma=s + hs) - v(sigma=s - hs)) / (2 * hs), rel=1e-6)
    assert float(g["theta"]) == pytest.approx(-(v(t=t + ht) - v(t=t - ht)) / (2 * ht), rel=1e-6)
    assert float(g["rho"]) == pytest.approx((v(r=r + hr) - v(r=r - hr)) / (2 * hr), rel=1e-6)


def test_edge_cases_no_warnings() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = np.array([110.0, 90.0, 110.0, 90.0])
        call = np.array([True, True, False, False])
        for t in (0.0, -1.0):
            np.testing.assert_allclose(black76_price(f, 100.0, t, 0.2, 0.05, is_call=call), [10, 0, 0, 10])
            g = black76_greeks(f, 100.0, t, 0.2, 0.05, is_call=call)
            np.testing.assert_allclose(g["delta"], [1, 0, 0, -1])
            for key in ("gamma", "vega", "theta", "rho"):
                np.testing.assert_allclose(g[key], 0.0)
        zero_vol = black76_price(f, 100.0, 1.0, 0.0, 0.05, is_call=call)
        np.testing.assert_allclose(zero_vol, math.exp(-0.05) * np.array([10, 0, 0, 10]))
        bad = black76_price(np.array([0.0, -1.0, np.nan, 100.0]), np.array([100, 100, 100, 0.0]), 1.0, 0.2)
        assert np.isnan(bad).all()
        assert all(np.isnan(x).all() for x in black76_greeks(np.array([0.0]), 100.0, 1.0, 0.2).values())


def test_accepts_series_and_scalars() -> None:  # Review Focus 3
    out = black76_price(pd.Series([90.0, 100.0]), 100, 0.5, 0.2)
    assert isinstance(out, np.ndarray)
    assert out.shape == (2,)
    both = black76_price(100.0, 100.0, 0.5, 0.2, is_call=np.array([True, False]))
    assert both[0] == pytest.approx(both[1])


def test_gpu_parity() -> None:
    if not gpu_available():
        pytest.skip("no usable CUDA device")
    rng = np.random.default_rng(1)
    f, k = rng.uniform(50, 150, 1000), rng.uniform(50, 150, 1000)
    t, s = rng.uniform(0.01, 3, 1000), rng.uniform(0.05, 1, 1000)
    call = rng.random(1000) < 0.5
    cpu = black76_price(f, k, t, s, 0.02, is_call=call, device="cpu")
    gpu = black76_price(f, k, t, s, 0.02, is_call=call, device="gpu")
    assert isinstance(gpu, np.ndarray)
    np.testing.assert_allclose(gpu, cpu, rtol=1e-12, atol=1e-300)
    g_cpu = black76_greeks(f, k, t, s, 0.02, is_call=call)
    g_gpu = black76_greeks(f, k, t, s, 0.02, is_call=call, device="gpu")
    for key, val in g_cpu.items():
        np.testing.assert_allclose(g_gpu[key], val, rtol=1e-12, atol=1e-12)
    cp = array_module("gpu")
    dev = black76_price(cp.asarray(f), k, t, s)
    assert is_device_array(dev)

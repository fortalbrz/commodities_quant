"""Bachelier (normal) model: prices, Greeks and implied vol, including negative forwards."""

from __future__ import annotations

import math

import numpy as np
import pytest

from commodities_quant import ConfigError
from commodities_quant.option_models import bachelier_greeks, bachelier_implied_vol, bachelier_price


def test_atm_price_is_sigma_sqrt_t_over_two_pi_and_parity_holds() -> None:
    sigma, t = 12.0, 0.5
    call = bachelier_price(100.0, 100.0, t, sigma, is_call=True)
    put = bachelier_price(100.0, 100.0, t, sigma, is_call=False)
    assert call == pytest.approx(sigma * math.sqrt(t / (2 * math.pi)))
    assert call == pytest.approx(put)
    f, k, r = 55.0, 60.0, 0.03
    c, p = bachelier_price(f, k, t, sigma, r, True), bachelier_price(f, k, t, sigma, r, False)
    assert c - p == pytest.approx(math.exp(-r * t) * (f - k))


def test_negative_forward_and_strike_are_priced() -> None:
    p = bachelier_price(-37.0, -35.0, 0.1, 20.0, is_call=False)  # WTI-like: a put struck above a negative forward
    assert p > 2.0  # at least the intrinsic value
    assert np.isfinite(bachelier_price(-10.0, -30.0, 0.25, 8.0, 0.02, True))
    assert bachelier_price(-10.0, -30.0, 0.25, 8.0, 0.02, True) >= math.exp(-0.02 * 0.25) * 20.0 - 1e-12


def test_bounds_expiry_and_zero_vol() -> None:
    assert bachelier_price(100.0, 90.0, 0.0, 10.0) == 10.0  # expired: intrinsic
    assert bachelier_price(100.0, 90.0, 1.0, 0.0, r=0.0) == 10.0  # no vol: intrinsic of the forward
    assert bachelier_price(100.0, 90.0, 1.0, 0.0, r=0.05) == pytest.approx(10.0 * math.exp(-0.05))
    assert bachelier_price(100.0, 110.0, 0.0, 10.0) == 0.0
    out = bachelier_price(np.array([90.0, 100.0, 110.0]), 100.0, 0.5, 15.0)
    assert out.shape == (3,)
    assert np.all(np.diff(out) > 0)  # calls rise with the forward


def test_greeks_match_finite_differences() -> None:
    f, k, t, s, r = 100.0, 102.0, 0.4, 14.0, 0.02
    g = bachelier_greeks(f, k, t, s, r, True)
    h = 1e-4 * f
    up, dn = bachelier_price(f + h, k, t, s, r), bachelier_price(f - h, k, t, s, r)
    assert g["delta"] == pytest.approx((up - dn) / (2 * h), rel=1e-6)
    assert g["gamma"] == pytest.approx((up - 2 * bachelier_price(f, k, t, s, r) + dn) / h**2, rel=1e-4)
    hv = 1e-5
    assert g["vega"] == pytest.approx(
        (bachelier_price(f, k, t, s + hv, r) - bachelier_price(f, k, t, s - hv, r)) / (2 * hv), rel=1e-6
    )
    ht = 1e-6
    assert g["theta"] == pytest.approx(
        -(bachelier_price(f, k, t + ht, s, r) - bachelier_price(f, k, t - ht, s, r)) / (2 * ht), rel=1e-5
    )
    put = bachelier_greeks(f, k, t, s, r, False)
    assert put["delta"] - g["delta"] == pytest.approx(-math.exp(-r * t))
    assert put["gamma"] == pytest.approx(g["gamma"])


def test_implied_vol_round_trip_including_negative_forwards_and_both_sides() -> None:
    cases = [(100.0, 90.0, 0.5, 12.0), (100.0, 115.0, 1.0, 9.0), (-20.0, -25.0, 0.1, 15.0), (-20.0, -5.0, 0.3, 6.0)]
    for f, k, t, sigma in cases:
        for is_call in (True, False):
            p = bachelier_price(f, k, t, sigma, 0.03, is_call)
            assert bachelier_implied_vol(p, f, k, t, 0.03, is_call) == pytest.approx(sigma, rel=1e-9)
    p = bachelier_price(np.array([95.0, 105.0]), 100.0, 0.5, np.array([10.0, 20.0]))
    np.testing.assert_allclose(bachelier_implied_vol(p, np.array([95.0, 105.0]), 100.0, 0.5), [10.0, 20.0], rtol=1e-9)


def test_implied_vol_below_intrinsic_is_nan_with_a_warning(caplog) -> None:
    out = bachelier_implied_vol(np.array([5.0, 12.0]), 100.0, 90.0, 0.5)  # intrinsic is 10
    assert np.isnan(out[0])
    assert np.isfinite(out[1])
    assert "intrinsic" in caplog.text
    assert np.isnan(bachelier_implied_vol(1.0, 100.0, 100.0, 0.0))  # expired


def test_argument_errors() -> None:
    with pytest.raises(ConfigError, match="sigma"):
        bachelier_price(100.0, 100.0, 1.0, -1.0)
    with pytest.raises(ConfigError, match="t"):
        bachelier_price(100.0, 100.0, -1.0, 1.0)

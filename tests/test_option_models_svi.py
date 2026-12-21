"""SVI slices: recovery of a known slice, butterfly and calendar arbitrage checks, skew."""

from __future__ import annotations

import numpy as np
import pytest

from commodities_quant import ConfigError
from commodities_quant.option_models import (
    SviParams,
    svi_butterfly,
    svi_calendar_violations,
    svi_fit,
    svi_skew,
    svi_total_variance,
)

TRUE = SviParams(a=0.01, b=0.12, rho=-0.4, m=0.02, sigma=0.15)
K = np.linspace(-0.4, 0.4, 17)


def test_total_variance_formula_and_vectorised_shape() -> None:
    w = svi_total_variance(TRUE, K)
    assert w.shape == K.shape
    k = 0.1
    expected = 0.01 + 0.12 * (-0.4 * (k - 0.02) + np.sqrt((k - 0.02) ** 2 + 0.15**2))
    assert svi_total_variance(TRUE, k) == pytest.approx(expected)


def test_fit_recovers_a_known_slice() -> None:
    fit = svi_fit(K, svi_total_variance(TRUE, K))
    assert fit.rmse < 1e-6
    assert fit.ok
    assert fit.butterfly_ok
    np.testing.assert_allclose(svi_total_variance(fit.params, K), svi_total_variance(TRUE, K), atol=2e-6)
    assert fit.params.b * (1 + abs(fit.params.rho)) <= 2.0 + 1e-9  # Lee's wing bound


def test_fit_with_noise_is_close_and_deterministic() -> None:
    rng = np.random.default_rng(0)
    w = svi_total_variance(TRUE, K) * (1 + rng.normal(0, 0.005, K.size))
    a, b = svi_fit(K, w), svi_fit(K, w)
    assert a.params == b.params
    assert a.rmse < 0.002
    assert a.butterfly_ok


def test_butterfly_check_flags_the_classic_arbitrageable_slice() -> None:
    bad = SviParams(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)  # Gatheral & Jacquier (2014), fig. 3.1
    assert svi_butterfly(bad) < -1e-4
    assert svi_butterfly(TRUE) >= 0.0


def test_fit_never_reports_an_arbitrageable_slice_as_clean() -> None:
    bad = SviParams(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
    k = np.linspace(-1.0, 1.0, 21)
    fit = svi_fit(k, svi_total_variance(bad, k))
    assert fit.butterfly_ok == (fit.min_g >= -1e-8)  # the flag follows the measured g
    assert np.isfinite(fit.min_g)


def test_calendar_violations_detect_total_variance_falling_with_expiry() -> None:
    later = SviParams(a=0.02, b=0.12, rho=-0.4, m=0.02, sigma=0.15)
    assert svi_calendar_violations([TRUE, later]) == 0.0
    lower = SviParams(a=0.0, b=0.10, rho=-0.4, m=0.02, sigma=0.15)
    assert svi_calendar_violations([TRUE, lower]) < -0.001


def test_skew_sign_and_zero_for_a_symmetric_smile() -> None:
    sym = SviParams(a=0.01, b=0.1, rho=0.0, m=0.0, sigma=0.2)
    assert svi_skew(sym, 0.5, 0.1) == pytest.approx(0.0, abs=1e-12)
    assert svi_skew(TRUE, 0.5, 0.1) > 0  # rho < 0: puts richer than calls


def test_thin_or_bad_data_gives_nan_fit_and_config_errors() -> None:
    fit = svi_fit(np.array([0.0, 0.1, 0.2]), np.array([0.04, 0.041, 0.043]))
    assert not fit.ok
    assert np.isnan(fit.rmse)
    fit = svi_fit(K, np.where(np.arange(K.size) < 3, 0.04, np.nan))
    assert not fit.ok  # fewer than 5 finite points left
    with pytest.raises(ConfigError, match="length"):
        svi_fit(K, np.ones(3))
    with pytest.raises(ConfigError, match="sigma"):
        svi_total_variance(SviParams(0.01, 0.1, 0.0, 0.0, -1.0), 0.0)
    with pytest.raises(ConfigError, match="rho"):
        svi_total_variance(SviParams(0.01, 0.1, 1.5, 0.0, 0.1), 0.0)

"""Normal distribution special functions on xp, against the standard library."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from commodities_quant import array_module, gpu_available, to_numpy
from commodities_quant.backend import is_device_array
from commodities_quant.errors import ConfigError
from commodities_quant.special import (
    erfc,
    norm_cdf,
    norm_cdf2,
    norm_pdf,
    norm_ppf,
    student_t_pdf,
    student_t_ppf,
    student_t_sf,
)

EDGES = [0.0, 1.5, -1.5, 1.5 + 1e-12, 1.5 - 1e-12, -1.5 - 1e-12, -1.5 + 1e-12, 30.0, -30.0]
X = np.concatenate([np.linspace(-38, 38, 10_001), EDGES])
P = np.concatenate([np.logspace(-12, -1, 500), np.linspace(0.01, 0.99, 500), 1 - np.logspace(-12, -1, 500)])


def test_erfc_matches_math() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = erfc(X, np)
    ref = np.array([math.erfc(v) for v in X])
    assert np.max(np.abs(got - ref)) <= 1e-15
    big = ref >= 1e-300
    assert np.max(np.abs(got[big] - ref[big]) / ref[big]) <= 1e-13


def test_norm_ppf_round_trip() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = norm_ppf(P, np)
        back = norm_cdf(x, np)
        bad = norm_ppf(np.array([0.0, 1.0, -0.1, np.nan]), np)
    assert np.max(np.abs(back - P) / P) <= 1e-13
    assert np.isnan(bad).all()


def test_norm_pdf_and_cdf_values() -> None:
    assert norm_cdf(np.array([0.0]), np)[0] == 0.5
    assert norm_pdf(np.array([0.0]), np)[0] == pytest.approx(1 / math.sqrt(2 * math.pi), rel=1e-15)
    assert norm_cdf(np.array([-40.0, 40.0]), np).tolist() == [0.0, 1.0]


def test_gpu_parity() -> None:
    if not gpu_available():
        pytest.skip("no usable CUDA device")
    cp = array_module("gpu")
    np.testing.assert_allclose(to_numpy(erfc(cp.asarray(X), cp)), erfc(X, np), rtol=0, atol=1e-15)
    np.testing.assert_allclose(to_numpy(norm_ppf(cp.asarray(P), cp)), norm_ppf(P, np), rtol=1e-14, atol=0)
    a, b = np.linspace(-6, 5, 200), np.linspace(4, -6, 200)
    for rho in (-0.7861513777574233, 0.7861513777574233):
        host, device = norm_cdf2(a, b, rho, np), to_numpy(norm_cdf2(cp.asarray(a), cp.asarray(b), rho, cp))
        np.testing.assert_allclose(device, host, rtol=1e-11, atol=1e-15)
        x, y = np.array([np.inf, -np.inf, np.inf, np.nan, 0.3]), np.array([0.3, 0.3, -np.inf, 0.3, np.nan])
        device = to_numpy(norm_cdf2(cp.asarray(x), cp.asarray(y), rho, cp))
        np.testing.assert_allclose(device, norm_cdf2(x, y, rho, np), rtol=0, atol=1e-15)  # NaN in the same places


def test_is_device_array() -> None:
    assert not is_device_array(np.zeros(2))
    assert not is_device_array(1.0)
    if gpu_available():
        assert is_device_array(array_module("gpu").zeros(2))


def _bivariate_reference(a: float, b: float, rho: float) -> float:
    """``P(X <= a, Y <= b)`` by Gauss-Legendre panels of half a unit on the conditional form."""
    edges = np.append(np.arange(-30.0, a, 0.5), a)
    x, w = np.polynomial.legendre.leggauss(30)
    half = np.diff(edges)[:, None] / 2.0
    z = (edges[1:] + edges[:-1])[:, None] / 2.0 + half * x
    return float((norm_pdf(z, np) * norm_cdf((b - rho * z) / np.sqrt(1.0 - rho * rho), np) * half * w).sum())


@pytest.mark.parametrize("rho", [-0.9, -0.7861513777574233, -0.3, 0.0, 0.3, 0.7861513777574233, 0.9])
def test_bivariate_normal_matches_direct_integration(rho) -> None:
    rng = np.random.default_rng(3)
    a = np.concatenate([rng.uniform(-6, 5, 40), rng.uniform(-6, 6, 40), [0.0, 1.0, 3.0, -5.0]])
    b = np.concatenate([rng.uniform(-6, 5, 40), -a[40:80] + rng.normal(0, 0.2, 40), [0.0, -1.0, -3.0, -5.0]])
    ref = np.array([_bivariate_reference(x, y, rho) for x, y in zip(a, b, strict=True)])
    out = norm_cdf2(a, b, rho, np)
    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-11)
    big = ref > 1e-40  # the relative error counts too: tiny probabilities are multiplied by huge factors
    np.testing.assert_allclose(out[big], ref[big], rtol=1e-7)


def test_bivariate_normal_identities_and_limits() -> None:
    a, b = np.array([-1.3, 0.2, 2.0]), np.array([0.4, -0.7, 1.1])
    np.testing.assert_allclose(norm_cdf2(a, b, 0.0, np), norm_cdf(a, np) * norm_cdf(b, np), rtol=1e-13)
    np.testing.assert_allclose(norm_cdf2(a, b, 0.6, np) + norm_cdf2(a, -b, -0.6, np), norm_cdf(a, np), rtol=1e-10)
    assert norm_cdf2(np.array(0.0), np.array(0.0), 0.5, np) == pytest.approx(0.25 + np.arcsin(0.5) / (2 * np.pi))
    np.testing.assert_allclose(norm_cdf2(np.array([50.0, -50.0]), 0.3, 0.5, np), [norm_cdf(0.3, np), 0.0], atol=1e-15)
    with pytest.raises(ConfigError, match="rho"):
        norm_cdf2(a, b, 0.95, np)


@pytest.mark.parametrize("rho", [-0.9, -0.7861513777574233, -0.3, 0.3, 0.9])
def test_bivariate_normal_is_symmetric_and_accurate_where_one_marginal_is_almost_one(rho) -> None:
    a, b = np.array([9.5, 9.0, 8.4, 12.0, 38.0, 1.0]), np.array([-8.5, -8.3, -7.2, -11.9, -37.0, -0.9])
    out = norm_cdf2(a, b, rho, np)
    np.testing.assert_array_equal(out, norm_cdf2(b, a, rho, np))
    upper, lower = norm_cdf(b, np), norm_cdf(b, np) - norm_cdf(-a, np)  # P(Y <= b) and P(Y <= b) - P(X > a)
    assert np.all(out <= upper * (1 + 1e-12))
    assert np.all(out >= lower * (1 - 1e-12))
    ref = np.array([_bivariate_reference(y, x, rho) for x, y in zip(a, b, strict=True)])
    np.testing.assert_allclose(out[:4], ref[:4], rtol=1e-9)


@pytest.mark.parametrize("rho", [-0.9, -0.7861513777574233, -0.3, -0.05])
def test_bivariate_normal_near_opposite_arguments(rho) -> None:
    # for a = 0 and a small b: 1/4 + asin(rho) / 2 pi + b phi(0) / 2 up to order b^2
    small = np.array([0.0, 1e-9, 5e-6, -5e-6])
    closed = 0.25 + np.arcsin(rho) / (2 * np.pi) + small * norm_pdf(np.array(0.0), np) / 2.0
    np.testing.assert_allclose(norm_cdf2(0.0, small, rho, np), closed, rtol=0, atol=1e-11)
    gap = np.concatenate([np.geomspace(1e-7, 1.0, 40), -np.geomspace(1e-7, 1.0, 40)])
    for a in (0.0, 0.7, -2.5):
        ref = np.array([_bivariate_reference(a, -a + d, rho) for d in gap])
        np.testing.assert_allclose(norm_cdf2(a, -a + gap, rho, np), ref, rtol=0, atol=1e-11)


@pytest.mark.parametrize("rho", [-0.5, 0.0, 0.5])
def test_bivariate_normal_takes_infinite_arguments_and_passes_nan_on(rho) -> None:
    inf, half = np.inf, float(norm_cdf(np.array(0.3), np))
    a, b = np.array([inf, 0.3, -inf, 0.3, inf, inf, -inf]), np.array([0.3, inf, 0.3, -inf, inf, -inf, -inf])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = norm_cdf2(a, b, rho, np)
        assert np.isnan(norm_cdf2(np.array([np.nan, 0.3]), np.array([0.3, np.nan]), rho, np)).all()
    np.testing.assert_allclose(out, [half, half, 0.0, 0.0, 1.0, 0.0, 0.0], rtol=0, atol=2e-15)


def test_student_t_quantiles_match_the_printed_tables() -> None:
    # Two-sided 5 % and one-sided 1 % critical values of the usual t tables.
    for p, nu, want in (
        (0.975, 1, 12.7062),
        (0.975, 5, 2.5706),
        (0.99, 5, 3.3649),
        (0.99, 30, 2.4573),
        (0.95, 10, 1.8125),
    ):
        assert student_t_ppf(p, nu) == pytest.approx(want, abs=1e-4)
        assert student_t_ppf(1 - p, nu) == pytest.approx(-want, abs=1e-4)
    assert student_t_ppf(0.5, 4) == 0.0
    assert student_t_ppf(0.75, 1) == pytest.approx(1.0)  # Cauchy: tan(pi / 4)
    assert student_t_sf(0.0, 3) == pytest.approx(0.5)
    for bad in (0.0, 1.0, -1.0, math.nan):
        assert math.isnan(student_t_ppf(bad, 5))


def test_student_t_matches_scipy_and_the_normal_limit() -> None:
    for nu in (2.1, 3.7, 5.0, 40.0, 100.0):
        for p in (1e-6, 0.001, 0.01, 0.3, 0.6, 0.99, 0.9999):
            x = student_t_ppf(p, nu)
            assert student_t_sf(-x, nu) == pytest.approx(p, rel=1e-10)  # round trip on the lower tail
    assert student_t_ppf(0.99, 1e6) == pytest.approx(float(norm_ppf(0.99, np)), abs=1e-4)
    t = pytest.importorskip("scipy.stats").t
    for nu in (0.8, 2.1, 5.0, 33.3, 100.0):
        for p in (1e-6, 0.01, 0.4, 0.95, 0.9999):
            assert student_t_ppf(p, nu) == pytest.approx(float(t.ppf(p, nu)), rel=1e-9)
        for x in (-7.0, -0.3, 0.2, 2.0, 60.0):
            assert student_t_sf(x, nu) == pytest.approx(float(t.sf(x, nu)), rel=1e-11)
            assert student_t_pdf(x, nu) == pytest.approx(float(t.pdf(x, nu)), rel=1e-11)


def test_student_t_at_the_switch_point_of_the_continued_fraction() -> None:
    # At x^2 = 3 nu / (nu + 2) rounding can put both sides of the incomplete beta past their switch point.
    for nu in range(1, 301):
        x = math.sqrt(3 * nu / (nu + 2))
        below, at, above = (student_t_sf(x * f, nu) for f in (1 - 1e-9, 1.0, 1 + 1e-9))
        assert below > at > above
        assert at == pytest.approx(0.5 * (below + above), rel=1e-12)
        assert student_t_ppf(at, nu) == pytest.approx(-x, rel=1e-11)
    assert student_t_sf(1.6383560438182505, 17.0) == pytest.approx(0.05986, abs=1e-5)
    assert student_t_ppf(0.04189143875893511, 1190.0) == pytest.approx(-math.sqrt(3 * 1190 / 1192), rel=1e-11)


def test_student_t_ppf_is_nan_when_newton_cannot_reach_the_quantile() -> None:
    for p, nu in ((1e-12, 0.05), (1e-300, 0.5), (1e-300, 1.0)):  # the last one is -3.2e299 (Cauchy)
        assert math.isnan(student_t_ppf(p, nu))
    for nu in (2.1, 3.0, 10.0, 100.0):  # the range of the GARCH fit, far beyond any VaR level
        for p in (1e-15, 1e-12, 1e-9, 0.4999999, 0.5000001, 1 - 1e-9, 1 - 1e-15):
            x = student_t_ppf(p, nu)
            assert student_t_sf(abs(x), nu) == pytest.approx(min(p, 1 - p), rel=1e-9)

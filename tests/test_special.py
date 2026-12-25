"""Normal distribution special functions on xp, against the standard library."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from commodities_quant import array_module, gpu_available, to_numpy
from commodities_quant.backend import is_device_array
from commodities_quant.special import erfc, norm_cdf, norm_pdf, norm_ppf, student_t_pdf, student_t_ppf, student_t_sf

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


def test_is_device_array() -> None:
    assert not is_device_array(np.zeros(2))
    assert not is_device_array(1.0)
    if gpu_available():
        assert is_device_array(array_module("gpu").zeros(2))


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

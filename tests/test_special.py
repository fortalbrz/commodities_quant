"""Normal distribution special functions on xp, against the standard library."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from commodities_quant import array_module, gpu_available, to_numpy
from commodities_quant.backend import is_device_array
from commodities_quant.errors import ConfigError
from commodities_quant.special import erfc, norm_cdf, norm_cdf2, norm_pdf, norm_ppf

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
    np.testing.assert_allclose(out, ref, atol=1e-11)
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

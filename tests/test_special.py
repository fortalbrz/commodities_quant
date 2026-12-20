"""Normal distribution special functions on xp, against the standard library."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from commodities_quant import array_module, gpu_available, to_numpy
from commodities_quant.backend import is_device_array
from commodities_quant.special import erfc, norm_cdf, norm_pdf, norm_ppf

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

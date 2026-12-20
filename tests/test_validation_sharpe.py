"""Validation: Sharpe inference (PSR, minimum track record, expected maximum, DSR), p-value adjusters, haircut."""

from __future__ import annotations

import logging
import math
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from commodities_quant.validation import (
    DeflatedSharpe,
    _moments,
    deflated_sharpe,
    expected_max_sharpe,
    min_track_record,
    probabilistic_sharpe,
    sharpe_pvalue,
)

N = NormalDist()
EULER = 0.5772156649015329


def test_moments_match_scipy() -> None:
    scipy_stats = pytest.importorskip("scipy.stats")
    x = np.random.default_rng(1).standard_t(5, size=400) * 0.01 + 0.0004
    sr, n, skew, kurt = _moments(x)
    assert n == 400
    assert sr == pytest.approx(x.mean() / x.std(ddof=1), rel=1e-12)
    assert skew == pytest.approx(scipy_stats.skew(x), rel=1e-10)
    assert kurt == pytest.approx(scipy_stats.kurtosis(x, fisher=False), rel=1e-10)


def test_moments_ignore_nan_and_flat() -> None:
    sr, n, _, _ = _moments(np.array([np.nan, 0.01, -0.02, 0.03, np.nan]))
    assert n == 3
    assert np.isfinite(sr)
    sr, n, skew, kurt = _moments(np.zeros(50))
    assert n == 50
    assert math.isnan(sr)
    assert math.isnan(skew)
    assert math.isnan(kurt)


def test_psr_normal_closed_form() -> None:
    sr, b, n = 0.08, 0.03, 500
    expected = N.cdf((sr - b) * math.sqrt(n - 1) / math.sqrt(1 + sr**2 / 2))
    assert probabilistic_sharpe(sr, n, 0.0, 3.0, b) == pytest.approx(expected, rel=1e-7)


def test_psr_at_benchmark_is_half() -> None:
    assert probabilistic_sharpe(0.05, 300, -0.3, 5.0, 0.05) == pytest.approx(0.5, abs=1e-9)


def test_psr_skew_and_kurtosis_matter() -> None:
    plain = probabilistic_sharpe(0.1, 400)
    assert probabilistic_sharpe(0.1, 400, skew=-1.0, kurtosis=8.0) < plain  # negative skew, fat tails: less certain
    assert probabilistic_sharpe(0.1, 400, skew=1.0, kurtosis=3.0) > plain


def test_psr_vectorised_and_nan_radicand() -> None:
    out = probabilistic_sharpe(np.array([0.05, 0.1, 0.5]), 400, skew=-2.0, kurtosis=3.0)
    assert out.shape == (3,)
    assert np.isfinite(out).all()
    assert out[0] < out[1] < out[2]
    bad = probabilistic_sharpe(2.0, 400, skew=2.0, kurtosis=1.0)  # 1 - g3 sr + (g4 - 1) / 4 sr^2 = 1 - 4 + 0 < 0
    assert math.isnan(bad)
    assert math.isnan(probabilistic_sharpe(0.1, 1))


def test_min_track_record_closed_form_and_inf() -> None:
    sr, b, conf = 0.1, 0.0, 0.95
    z = N.inv_cdf(conf)
    expected = 1 + (1 + sr**2 / 2) * (z / (sr - b)) ** 2
    assert min_track_record(sr, 0.0, 3.0, b, conf) == pytest.approx(expected, rel=1e-6)
    assert min_track_record(0.0, 0.0, 3.0, 0.0, 0.95) == math.inf
    assert min_track_record(-0.1, 0.0, 3.0, 0.0, 0.95) == math.inf
    # more track record is needed for a smaller edge
    assert min_track_record(0.05) > min_track_record(0.1)


def test_expected_max_sharpe_known_value() -> None:
    n, v = 10, 1.0
    expected = (1 - EULER) * N.inv_cdf(1 - 1 / n) + EULER * N.inv_cdf(1 - 1 / (n * math.e))
    assert expected_max_sharpe(n, v) == pytest.approx(expected, rel=1e-7)
    assert expected == pytest.approx(1.5746, abs=1e-4)
    assert expected_max_sharpe(4, 0.04) == pytest.approx(0.2 * expected_max_sharpe(4, 1.0), rel=1e-9)  # sqrt(V) scale


def test_expected_max_sharpe_edge_cases_and_monotone() -> None:
    assert expected_max_sharpe(1, 1.0) == 0.0
    assert expected_max_sharpe(0, 1.0) == 0.0
    assert math.isnan(expected_max_sharpe(10, -1.0))
    grid = [expected_max_sharpe(n, 1.0) for n in (2, 5, 20, 100, 1000)]
    assert grid == sorted(grid)


def test_sharpe_pvalue_is_one_minus_psr() -> None:
    assert sharpe_pvalue(0.07, 600, -0.2, 4.0) == pytest.approx(1 - probabilistic_sharpe(0.07, 600, -0.2, 4.0, 0.0))
    assert sharpe_pvalue(0.0, 600) == pytest.approx(0.5)


def _noise(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    return rng.normal(0.0, 0.01, size=(rows, cols))


def test_deflated_sharpe_noise_is_conservative() -> None:
    rng = np.random.default_rng(11)
    hits = sum(deflated_sharpe(pd.DataFrame(_noise(rng, 750, 50))).dsr >= 0.95 for _ in range(200))
    assert hits / 200 <= 0.10  # DSR deflates the *expected* maximum; the best of 50 noise trials rarely clears it


def test_deflated_sharpe_planted_edge() -> None:
    rng = np.random.default_rng(12)
    x = _noise(rng, 750, 50)
    x[:, 7] += 0.0019  # annual Sharpe about 3
    got = deflated_sharpe(pd.DataFrame(x, columns=[f"s{i}" for i in range(50)]))
    assert isinstance(got, DeflatedSharpe)
    assert got.column == "s7"
    assert got.dsr >= 0.95
    assert got.n_trials == 50
    assert got.n_obs == 750
    assert got.annual_sharpe == pytest.approx(got.sharpe * math.sqrt(252))
    assert got.annual_sr0 == pytest.approx(got.sr0 * math.sqrt(252))
    assert got.psr0 >= got.dsr  # deflating never raises the probability


def test_deflated_sharpe_sr0_from_trial_variance() -> None:
    rng = np.random.default_rng(13)
    x = pd.DataFrame(_noise(rng, 600, 20))
    got = deflated_sharpe(x)
    sharpes = [_moments(x[c].to_numpy())[0] for c in x.columns]
    assert got.trial_variance == pytest.approx(np.var(sharpes, ddof=1), rel=1e-10)
    assert got.sr0 == pytest.approx(expected_max_sharpe(20, got.trial_variance), rel=1e-12)
    assert got.sharpe == pytest.approx(max(sharpes), rel=1e-12)


def test_deflated_sharpe_n_trials_override_lowers_dsr() -> None:
    rng = np.random.default_rng(14)
    x = _noise(rng, 750, 10)
    x[:, 0] += 0.0012
    base = deflated_sharpe(pd.DataFrame(x))
    many = deflated_sharpe(pd.DataFrame(x), n_trials=5000)
    assert many.n_trials == 5000
    assert many.dsr < base.dsr


def test_deflated_sharpe_flat_column_ignored(caplog) -> None:  # Review Focus 2
    rng = np.random.default_rng(15)
    x = pd.DataFrame(_noise(rng, 500, 6))
    x["flat"] = 0.0
    with caplog.at_level(logging.INFO, logger="commodities_quant.validation"):
        got = deflated_sharpe(x)
    assert got.n_trials == 6
    assert got.column != "flat"
    assert np.isfinite(got.dsr)


def test_deflated_sharpe_series_is_one_trial() -> None:
    s = pd.Series(np.random.default_rng(16).normal(0.0005, 0.01, 800))
    got = deflated_sharpe(s)
    assert got.n_trials == 1
    assert got.sr0 == 0.0
    assert got.dsr == pytest.approx(got.psr0)


def test_deflated_sharpe_degenerate_is_nan(caplog) -> None:  # Review Focus 1
    got = deflated_sharpe(pd.DataFrame({"a": [0.01], "b": [np.nan]}))
    assert math.isnan(got.dsr)
    assert got.n_trials == 0
    assert got.column is None
    allflat = deflated_sharpe(pd.DataFrame(np.zeros((100, 3))))
    assert math.isnan(allflat.dsr)

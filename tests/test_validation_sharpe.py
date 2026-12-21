"""Validation: Sharpe inference (PSR, minimum track record, expected maximum, DSR), p-value adjusters, haircut."""

from __future__ import annotations

import logging
import math
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.validation import (
    DeflatedSharpe,
    _moments,
    adjust_pvalues,
    deflated_sharpe,
    expected_max_sharpe,
    haircut_sharpe,
    hlz_hurdle,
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


# --- multiple testing --------------------------------------------------------------------------------------------

P4 = [0.01, 0.04, 0.03, 0.005]


def test_adjusters_hand_worked() -> None:
    c4 = 1 + 1 / 2 + 1 / 3 + 1 / 4
    np.testing.assert_allclose(adjust_pvalues(P4, "bonferroni"), [0.04, 0.16, 0.12, 0.02], rtol=1e-12)
    np.testing.assert_allclose(adjust_pvalues(P4, "holm"), [0.03, 0.06, 0.06, 0.02], rtol=1e-12)
    np.testing.assert_allclose(adjust_pvalues(P4, "bh"), [0.02, 0.04, 0.04, 0.02], rtol=1e-12)
    np.testing.assert_allclose(adjust_pvalues(P4, "bhy"), np.array([0.02, 0.04, 0.04, 0.02]) * c4, rtol=1e-12)
    assert list(adjust_pvalues(P4, "BH")) == list(adjust_pvalues(P4, "bh"))  # case-insensitive


def test_adjusters_cap_at_one_and_keep_order() -> None:
    out = adjust_pvalues([0.4, 0.6, 0.9], "bonferroni")
    np.testing.assert_allclose(out, [1.0, 1.0, 1.0])
    assert adjust_pvalues([0.2], "holm")[0] == pytest.approx(0.2)
    assert adjust_pvalues([], "holm").size == 0


@pytest.mark.parametrize(
    ("ours", "theirs"), [("bonferroni", "bonferroni"), ("holm", "holm"), ("bh", "fdr_bh"), ("bhy", "fdr_by")]
)
def test_adjusters_match_statsmodels(ours, theirs) -> None:
    multitest = pytest.importorskip("statsmodels.stats.multitest")
    rng = np.random.default_rng(21)
    for _ in range(50):
        p = rng.uniform(size=int(rng.integers(2, 60))) ** 2
        expected = multitest.multipletests(p, method=theirs)[1]
        np.testing.assert_allclose(adjust_pvalues(p, ours), expected, rtol=1e-10, atol=1e-12)


def test_adjust_nan_passthrough_and_bad_input() -> None:
    got = adjust_pvalues([0.01, np.nan, 0.04, 0.03], "holm")
    assert np.isnan(got[1])
    np.testing.assert_allclose(got[[0, 2, 3]], adjust_pvalues([0.01, 0.04, 0.03], "holm"))
    with pytest.raises(ConfigError, match="method"):
        adjust_pvalues(P4, "sidak")
    with pytest.raises(ConfigError, match="p-values"):
        adjust_pvalues([0.1, 1.5], "holm")


def _hundred(t_values: dict[int, float], n_obs: int = 750, periods: int = 252) -> np.ndarray:
    """Annual Sharpe ratios of 100 trials: the ones in ``t_values`` have that t-statistic, the rest are pure noise (t 0)."""
    out = np.zeros(100) + 1e-9
    for i, t in t_values.items():
        out[i] = t / math.sqrt(n_obs) * math.sqrt(periods)
    return out


def test_haircut_single_test_is_zero() -> None:
    annual = np.array([4.0 / math.sqrt(750) * math.sqrt(252)])
    assert haircut_sharpe(annual, 750, "bonferroni")[0] == pytest.approx(0.0, abs=1e-6)
    assert haircut_sharpe(annual, 750, "holm")[0] == pytest.approx(0.0, abs=1e-6)


def test_haircut_bonferroni_matches_hlz_formula() -> None:
    annual = _hundred({0: 4.0, 1: 5.0, 2: 3.0})
    got = haircut_sharpe(annual, 750, "bonferroni")
    for i, t in ((0, 4.0), (1, 5.0), (2, 3.0)):
        p2 = 2 * (1 - N.cdf(t))
        t_adj = N.inv_cdf(1 - min(100 * p2, 1.0) / 2)
        assert got[i] == pytest.approx(1 - t_adj / t, abs=1e-6), t
    assert got[1] < got[0] < got[2]  # a stronger Sharpe loses a smaller share


def test_haircut_total_loss_and_undefined() -> None:
    annual = _hundred({0: 0.5})
    annual[1] = -1.0
    got = haircut_sharpe(annual, 750, "holm")
    assert got[0] == pytest.approx(1.0)  # adjusted p-value 1: nothing survives
    assert np.isnan(got[1])  # a non-positive Sharpe has nothing to keep
    assert ((got[np.isfinite(got)] >= 0) & (got[np.isfinite(got)] <= 1)).all()


def test_haircut_methods_order_and_scalars() -> None:
    annual = _hundred({0: 4.5, 1: 4.0, 2: 3.6})
    bonf, holm, bhy = (haircut_sharpe(annual, 750, m) for m in ("bonferroni", "holm", "bhy"))
    assert holm[0] == pytest.approx(bonf[0])  # rank 1: Holm = Bonferroni
    assert (holm[:3] <= bonf[:3] + 1e-12).all()
    assert bhy[2] > 0
    arr = haircut_sharpe(annual, np.full(100, 750), "holm")
    np.testing.assert_allclose(arr, holm)


def test_hlz_hurdle() -> None:
    assert hlz_hurdle(1) == pytest.approx(1.959964, abs=1e-5)
    assert hlz_hurdle(100) == pytest.approx(N.inv_cdf(1 - 0.05 / 200), abs=1e-6)
    assert hlz_hurdle(100) == pytest.approx(3.48, abs=0.02)
    assert hlz_hurdle(10) < hlz_hurdle(1000)
    assert hlz_hurdle(100, level=0.01) > hlz_hurdle(100, level=0.05)
    with pytest.raises(ConfigError, match="n_tests"):
        hlz_hurdle(0)
    with pytest.raises(ConfigError, match="level"):
        hlz_hurdle(10, level=1.5)


# --- review fixes: constant columns, n_trials ----------------------------------------------------------------------------


def test_constant_nonzero_column_has_no_sharpe() -> None:
    assert math.isnan(_moments(np.full(600, 0.003))[0])  # the float mean of a constant is inexact: std ~ 1e-19
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {"flat": np.full(600, 0.003), "a": rng.normal(0.001, 0.01, 600), "b": rng.normal(0, 0.01, 600)}
    )
    res = deflated_sharpe(frame)
    assert res.column in {"a", "b"}
    assert res.n_trials == 2


def test_deflated_sharpe_rejects_n_trials_below_one() -> None:
    frame = pd.DataFrame(np.random.default_rng(1).normal(0, 0.01, size=(300, 3)))
    for bad in (0, -5):
        with pytest.raises(ConfigError, match="n_trials"):
            deflated_sharpe(frame, n_trials=bad)

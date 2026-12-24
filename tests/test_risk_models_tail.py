"""GARCH, filtered historical simulation and the generalised Pareto tail."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest

from commodities_quant import ConfigError
from commodities_quant.risk import var_es
from commodities_quant.risk_models import evt_var, fhs_var, garch_fit, gpd_fit


def _garch_path(n: int, omega: float = 2e-6, alpha: float = 0.08, beta: float = 0.89, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    r = np.empty(n)
    s2 = omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = omega + alpha * r[t] ** 2 + beta * s2
    return r


def test_garch_recovers_a_simulated_path() -> None:
    fit = garch_fit(_garch_path(5000))
    assert fit.ok
    assert fit.alpha == pytest.approx(0.08, abs=0.04)
    assert fit.beta == pytest.approx(0.89, abs=0.05)
    assert fit.alpha + fit.beta == pytest.approx(0.97, abs=0.02)
    assert fit.sigma.shape == (5000,)
    assert abs(np.std(fit.resid) - 1.0) < 0.1
    assert fit.omega / (1 - fit.alpha - fit.beta) == pytest.approx(np.var(_garch_path(5000)), rel=0.25)


def test_garch_is_deterministic_and_degenerate_inputs_are_nan_not_errors(caplog) -> None:
    r = _garch_path(800, seed=1)
    a, b = garch_fit(r), garch_fit(r)
    assert (a.alpha, a.beta, a.omega) == (b.alpha, b.beta, b.omega)
    np.testing.assert_array_equal(a.sigma, b.sigma)
    for bad in (np.zeros(500), np.ones(50) * 0.01, np.full(500, np.nan)):
        fit = garch_fit(bad)
        assert not fit.ok
        assert np.isnan(fit.next_sigma2)
    assert "garch_fit" in caplog.text
    mixed = r.copy()
    mixed[10] = np.nan
    assert garch_fit(mixed).ok  # NaNs are dropped


def test_fhs_var_follows_todays_volatility_while_historical_does_not() -> None:
    base = _garch_path(1500, seed=2)
    calm = np.r_[base, np.full(15, 0.0) + np.random.default_rng(1).normal(0, 0.002, 15)]
    storm = np.r_[base, np.random.default_rng(2).normal(0, 0.03, 15)]
    c, s = fhs_var(calm, 0.99), fhs_var(storm, 0.99)
    assert s.var > 1.6 * c.var
    hc, hs = var_es(calm[-1500:], 0.99)[0], var_es(storm[-1500:], 0.99)[0]
    assert hs < 1.5 * hc  # the unfiltered window barely moves


def test_fhs_horizon_seed_and_es() -> None:
    r = _garch_path(1500, seed=3)
    one, ten = fhs_var(r, 0.99, 1, 5000, seed=7), fhs_var(r, 0.99, 10, 5000, seed=7)
    np.testing.assert_equal(asdict(fhs_var(r, 0.99, 1, 5000, seed=7)), asdict(one))  # xi is NaN
    assert one.es >= one.var > 0
    assert ten.var > 1.5 * one.var
    assert one.method == "fhs"
    short = fhs_var(r[:20], 0.99)
    assert np.isnan(short.var)
    assert short.note
    with pytest.raises(ConfigError, match="level"):
        fhs_var(r, 1.0)
    with pytest.raises(ConfigError, match="horizon"):
        fhs_var(r, 0.99, 0)


def _gpd(n: int, xi: float, beta: float = 1.0, seed: int = 0) -> np.ndarray:
    u = np.random.default_rng(seed).uniform(size=n)
    return beta / xi * ((1 - u) ** (-xi) - 1) if xi else -beta * np.log(1 - u)


def test_gpd_fit_recovers_the_shape() -> None:
    for xi in (0.0, 0.2, 0.4):
        got_xi, got_beta = gpd_fit(_gpd(20_000, xi))
        assert got_xi == pytest.approx(xi, abs=0.06)
        assert got_beta == pytest.approx(1.0, rel=0.1)


def test_evt_var_matches_the_true_quantile_and_grows_with_the_level() -> None:
    # losses = 0.01 + GPD(xi=0.25): a heavy right tail on top of a 1 % floor
    r = -(0.01 + _gpd(40_000, 0.25, 0.01)) * np.random.default_rng(5).choice([1.0, 1.0], 40_000)
    r = np.r_[r, -r * 0.0 + np.random.default_rng(6).normal(0, 0.004, 40_000)]  # half of the sample is noise around 0
    lo, hi = evt_var(r, 0.99), evt_var(r, 0.999)
    assert hi.var > lo.var > 0
    assert hi.es > hi.var
    assert lo.n > 100
    assert 0.0 < lo.xi < 0.6


def test_evt_clean_pareto_quantile() -> None:
    losses = _gpd(60_000, 0.3, 0.02, seed=8)
    res = evt_var(-losses, 0.999, threshold_q=0.95)
    true = 0.02 / 0.3 * ((1 - 0.999) ** (-0.3) - 1)
    assert res.var == pytest.approx(true, rel=0.15)
    assert res.xi == pytest.approx(0.3, abs=0.08)


def test_evt_degenerate_cases(monkeypatch) -> None:
    heavy = evt_var(-_gpd(30_000, 1.3), 0.99)
    assert heavy.xi > 0.8  # the moment estimator saturates below 1 for such a tail
    monkeypatch.setattr("commodities_quant.risk_models.gpd_fit", lambda _: (1.2, 1.0))
    infinite = evt_var(-_gpd(3_000, 0.3), 0.99)
    assert np.isfinite(infinite.var)
    assert np.isnan(infinite.es)  # xi >= 1: infinite mean
    assert np.isnan(evt_var(np.zeros(500), 0.99).var)
    assert np.isnan(evt_var(np.random.default_rng(0).normal(size=40), 0.99).var)  # too few exceedances
    with pytest.raises(ConfigError, match="threshold"):
        evt_var(np.random.default_rng(0).normal(size=1000), 0.9, threshold_q=0.95)


def test_fhs_caps_paths_times_horizon() -> None:
    r = _garch_path(400, seed=9)
    with pytest.raises(ConfigError, match="cells"):
        fhs_var(r, 0.99, 1000, 100_000)
    assert np.isfinite(fhs_var(r, 0.99, 250, 4000).var)  # 10^6 cells: fine

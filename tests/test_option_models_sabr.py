"""SABR smiles: Hagan's formulas, their limits, the fit and the density check."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from commodities_quant import ConfigError, option_models
from commodities_quant.option_models import (
    SabrParams,
    bachelier_implied_vol,
    bachelier_price,
    sabr_density,
    sabr_fit,
    sabr_normal_vol,
    sabr_vol,
)
from commodities_quant.options import black76_price, implied_vol

F, T = 80.0, 0.5
STRIKES = np.linspace(50.0, 120.0, 15)


def test_at_the_money_is_the_published_expansion() -> None:
    alpha, beta, rho, nu = 2.5, 0.6, -0.3, 0.7
    level = F ** (1 - beta)
    drift = (
        (1 - beta) ** 2 / 24 * alpha**2 / level**2
        + rho * beta * nu * alpha / (4 * level)
        + (2 - 3 * rho**2) / 24 * nu**2
    )
    atm = sabr_vol(F, F, T, alpha, beta, rho, nu)
    assert atm == pytest.approx(alpha / level * (1 + drift * T), rel=1e-14)
    around = sabr_vol(F, F * np.exp([-1e-7, 1e-7]), T, alpha, beta, rho, nu)
    np.testing.assert_allclose(around, atm, rtol=1e-6)  # no jump where 0 / 0 is replaced by its limit
    steps = sabr_vol(F, F * np.exp(np.linspace(-1e-3, 1e-3, 401)), T, alpha, beta, rho, nu)
    assert np.abs(np.diff(steps, 2)).max() < 1e-10  # the switch between series and formula is smooth


def test_no_vol_of_vol_and_beta_one_is_a_flat_alpha() -> None:
    for nu in (0.0, 1e-9):
        np.testing.assert_allclose(sabr_vol(F, STRIKES, T, 0.25, 1.0, -0.4, nu), 0.25, rtol=1e-8)
        np.testing.assert_allclose(sabr_normal_vol(F, STRIKES, T, 9.0, -0.4, nu), 9.0, rtol=1e-8)
    with_smile = sabr_vol(F, F, T, 0.25, 1.0, 0.0, 0.5)
    assert with_smile == pytest.approx(0.25 * (1 + 2 / 24 * 0.25 * T))  # with vol of vol the level is not alpha


def _simulated_prices(
    beta: float, alpha: float, rho: float, nu: float, f: float, t: float, strikes: np.ndarray
) -> np.ndarray:
    rng = np.random.default_rng(7)
    paths, steps = 200_000, 60
    dt = t / steps
    x, vol = np.full(2 * paths, f), np.full(2 * paths, alpha)
    for _ in range(steps):
        z = rng.normal(size=(2, paths))
        z1, z2 = np.concatenate([z[0], -z[0]]), np.concatenate([z[1], -z[1]])
        local = vol * (np.maximum(x, 0.0) ** beta if beta > 0 else 1.0)
        x += local * np.sqrt(dt) * z1
        vol *= np.exp(nu * np.sqrt(dt) * (rho * z1 + np.sqrt(1 - rho**2) * z2) - 0.5 * nu**2 * dt)
    return np.maximum(x[None, :] - strikes[:, None], 0.0).mean(axis=1)


def test_formulas_match_a_simulation_of_the_model() -> None:
    strikes = np.array([65.0, 75.0, 80.0, 85.0, 95.0])
    sim = implied_vol(_simulated_prices(0.5, 2.7, -0.4, 0.8, F, 0.25, strikes), F, strikes, 0.25)
    np.testing.assert_allclose(sabr_vol(F, strikes, 0.25, 2.7, 0.5, -0.4, 0.8), sim, atol=0.003)
    strikes = np.array([-25.0, -10.0, -5.0, 0.0, 15.0])
    sim = bachelier_implied_vol(_simulated_prices(0.0, 25.0, 0.3, 0.8, -5.0, 0.25, strikes), -5.0, strikes, 0.25)
    np.testing.assert_allclose(sabr_normal_vol(-5.0, strikes, 0.25, 25.0, 0.3, 0.8), sim, atol=0.2)


def test_both_versions_agree_on_prices_for_beta_zero() -> None:
    strikes = np.linspace(65.0, 95.0, 7)
    log_vol, normal = (
        sabr_vol(F, strikes, 0.25, 20.0, 0.0, -0.2, 0.5),
        sabr_normal_vol(F, strikes, 0.25, 20.0, -0.2, 0.5),
    )
    a, b = black76_price(F, strikes, 0.25, log_vol), bachelier_price(F, strikes, 0.25, normal)
    np.testing.assert_allclose(a, b, atol=0.01)


def test_broadcast_nan_and_invalid_rows(caplog) -> None:
    out = sabr_vol(np.array([[80.0], [90.0]]), STRIKES, T, 0.3, 1.0, -0.2, 0.4)
    assert out.shape == (2, 15)
    assert isinstance(sabr_vol(F, 85.0, T, 0.3, 1.0, -0.2, 0.4), float)
    assert isinstance(sabr_normal_vol(-5.0, -8.0, T, 9.0, -0.2, 0.4), float)
    for bad in ({"f": np.nan}, {"k": np.nan}, {"t": np.nan}, {"alpha": np.nan}, {"rho": np.nan}, {"nu": np.nan},
                {"alpha": 0.0}, {"rho": 1.0}, {"rho": -1.0}, {"nu": -0.1}, {"t": -1.0}):  # fmt: skip
        args = {"f": F, "k": 85.0, "t": T, "alpha": 0.3, "rho": -0.2, "nu": 0.4} | bad
        assert np.isnan(sabr_vol(beta=1.0, **args)), bad
        assert np.isnan(sabr_normal_vol(**args)), bad
    assert np.isnan(sabr_vol(-5.0, 85.0, T, 0.3, 0.5, -0.2, 0.4))  # a negative forward needs the normal version
    assert np.isnan(sabr_vol(F, 0.0, T, 0.3, 0.5, -0.2, 0.4))
    assert np.isfinite(sabr_normal_vol(-5.0, 3.0, T, 9.0, -0.2, 0.4))
    assert "invalid" in caplog.text
    for beta in (-0.1, 1.1, np.nan):
        with pytest.raises(ConfigError, match="beta"):
            sabr_vol(F, 85.0, T, 0.3, beta, -0.2, 0.4)


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
@pytest.mark.parametrize(("rho", "nu"), [(-0.6, 0.5), (0.0, 1.2), (0.7, 0.3), (-0.2, 0.05)])
def test_fit_recovers_planted_parameters(beta, rho, nu) -> None:
    alpha = 0.3 * F ** (1 - beta)
    fit = sabr_fit(F, STRIKES, T, sabr_vol(F, STRIKES, T, alpha, beta, rho, nu), beta)
    assert fit.ok
    assert fit.n == 15
    assert fit.params.beta == beta
    np.testing.assert_allclose(
        [fit.params.alpha, fit.params.rho, fit.params.nu], [alpha, rho, nu], rtol=1e-4, atol=1e-5
    )
    assert fit.rmse < 1e-9


@pytest.mark.parametrize(("t", "rho", "nu"), [(1.0, 0.5, 0.6), (1.5, 0.6, 0.6), (1.76, 0.3, 0.81), (2.19, 0.08, 0.25)])
def test_fit_recovers_planted_parameters_from_strikes_near_the_money(t, rho, nu, caplog) -> None:
    strikes = np.linspace(95.0, 105.0, 11)
    fit = sabr_fit(100.0, strikes, t, sabr_vol(100.0, strikes, t, 0.40, 1.0, rho, nu), 1.0)
    np.testing.assert_allclose([fit.params.alpha, fit.params.rho, fit.params.nu], [0.40, rho, nu], rtol=1e-4)
    assert fit.rmse < 1e-9
    assert fit.note == ""
    assert not caplog.records


def test_fit_recovers_random_smiles_with_narrow_strikes() -> None:
    rng = np.random.default_rng(12)
    for i in range(60):
        beta, width = (0.0, 0.5, 1.0)[i % 3], (0.03, 0.05, 0.1)[i // 3 % 3]
        t, alpha = rng.uniform(0.1, 2.0), rng.uniform(0.15, 0.45) * F ** (1 - beta)
        rho, nu = rng.uniform(-0.7, 0.7), rng.uniform(0.2, 1.2)
        strikes = F * np.exp(np.linspace(-width, width, 11))
        assert sabr_fit(F, strikes, t, sabr_vol(F, strikes, t, alpha, beta, rho, nu), beta).rmse < 1e-7, i
        if beta == 0.0:
            vol = sabr_normal_vol(F, strikes, t, alpha, rho, nu)
            assert sabr_fit(F, strikes, t, vol, 0.0, normal=True).rmse < 1e-7 * F, i


def test_a_noisy_fit_is_the_least_squares_minimum() -> None:
    strikes = np.linspace(90.0, 110.0, 11)
    vol = sabr_vol(100.0, strikes, 1.0, 0.4, 1.0, 0.3, 0.8) * (1 + np.random.default_rng(3).normal(0, 0.003, 11))
    fit = sabr_fit(100.0, strikes, 1.0, vol, 1.0)
    p = fit.params
    around = np.array(list(itertools.product((-1e-4, 0.0, 1e-4), repeat=3)))  # no neighbour fits better
    for da, dr, dn in around:
        near = sabr_vol(100.0, strikes, 1.0, p.alpha * (1 + da), 1.0, p.rho + dr, p.nu * (1 + dn))
        assert np.sqrt(np.mean((near - vol) ** 2)) >= fit.rmse * (1 - 1e-9)


def test_a_search_cut_short_is_reported(monkeypatch, caplog) -> None:
    monkeypatch.setattr(option_models, "_SABR_ITER", 2)
    strikes = np.linspace(40.0, 160.0, 13)
    fit = sabr_fit(F, strikes, 5.0, sabr_vol(F, strikes, 5.0, 0.35, 1.0, -0.3, 1.1), 1.0)
    assert fit.ok
    assert "2 iterations" in fit.note
    assert "butterfly" in fit.note  # both reports are kept
    assert "2 iterations" in caplog.text


def test_normal_fit_recovers_planted_parameters_around_zero() -> None:
    strikes = np.linspace(-40.0, 30.0, 12)
    fit = sabr_fit(-5.0, strikes, T, sabr_normal_vol(-5.0, strikes, T, 25.0, 0.35, 0.8), 0.0, normal=True)
    np.testing.assert_allclose([fit.params.alpha, fit.params.rho, fit.params.nu], [25.0, 0.35, 0.8], rtol=1e-5)
    assert fit.butterfly_ok
    assert fit.params.beta == 0.0


def test_fit_with_noise_is_close_and_deterministic() -> None:
    rng = np.random.default_rng(5)
    vol = sabr_vol(F, STRIKES, T, 0.3, 1.0, -0.4, 0.9) * (1 + rng.normal(0, 0.01, 15))
    fit = sabr_fit(F, STRIKES, T, vol, 1.0)
    np.testing.assert_allclose([fit.params.alpha, fit.params.rho, fit.params.nu], [0.3, -0.4, 0.9], atol=0.08)
    assert fit.rmse < 0.005
    assert fit == sabr_fit(F, STRIKES, T, vol, 1.0)
    shuffled = np.random.default_rng(1).permutation(15)
    other = sabr_fit(F, STRIKES[shuffled], T, vol[shuffled], 1.0)
    assert other.params.nu == pytest.approx(fit.params.nu, rel=1e-6)


def test_a_flat_smile_gives_no_vol_of_vol() -> None:
    fit = sabr_fit(F, STRIKES, T, np.full(15, 0.25), 1.0)
    assert fit.params.alpha == pytest.approx(0.25, rel=1e-3)
    assert fit.rmse < 1e-5
    assert fit.butterfly_ok


def test_a_fit_with_a_negative_density_on_a_wing_is_reported(caplog) -> None:
    strikes = np.linspace(40.0, 160.0, 13)
    fit = sabr_fit(F, strikes, 5.0, sabr_vol(F, strikes, 5.0, 0.35, 1.0, -0.3, 1.1), 1.0)
    assert fit.ok  # the smile is matched exactly, and it still allows free money
    assert fit.rmse < 1e-8
    assert not fit.butterfly_ok
    assert fit.min_g < -0.01
    low, high = fit.arbitrage[0]
    assert low < high
    assert "butterfly" in fit.note
    assert "butterfly" in caplog.text
    # independent check: a butterfly inside the reported strikes has a negative price
    middle = np.linspace(low, high, 9)[4]
    wing = middle + np.array([-0.5, 0.0, 0.5])
    p = fit.params
    call = black76_price(F, wing, 5.0, sabr_vol(F, wing, 5.0, p.alpha, p.beta, p.rho, p.nu))
    assert call[0] - 2 * call[1] + call[2] < 0


def test_every_failing_wing_is_reported() -> None:
    strikes = F * np.exp(np.linspace(-0.7, 0.7, 13))
    fit = sabr_fit(F, strikes, 5.0, sabr_vol(F, strikes, 5.0, 0.28, 1.0, -0.3, 0.9), 1.0)
    (low_from, low_to), (high_from, high_to) = fit.arbitrage
    assert low_from < low_to < F < high_from < high_to
    assert fit.note.count(" to ") == 2
    grid = np.geomspace(low_from, high_to, 2000)
    g = sabr_density(fit.params, F, grid, 5.0)
    inside = (grid <= low_to) | (grid >= high_from)
    assert np.all(g[inside] < 1e-3)
    assert np.all(g[~inside] > -1e-3)


def test_density_factor_matches_second_differences_of_prices() -> None:
    k = np.array([60.0, 75.0, 80.0, 90.0, 110.0])
    h = 0.01
    p = SabrParams(0.35, 1.0, -0.3, 0.8)

    def call(x: np.ndarray) -> np.ndarray:
        return black76_price(F, x, T, sabr_vol(F, x, T, p.alpha, p.beta, p.rho, p.nu))

    density = (call(k + h) - 2 * call(k) + call(k - h)) / h**2
    sd = sabr_vol(F, k, T, p.alpha, p.beta, p.rho, p.nu) * np.sqrt(T)
    d2 = np.log(F / k) / sd - 0.5 * sd
    flat = np.exp(-0.5 * d2**2) / np.sqrt(2 * np.pi) / (k * sd)
    np.testing.assert_allclose(sabr_density(p, F, k, T), density / flat, rtol=1e-3)

    q = SabrParams(25.0, 0.0, 0.3, 0.8)
    k = np.array([-30.0, -5.0, 0.0, 20.0])

    def normal_call(x: np.ndarray) -> np.ndarray:
        return bachelier_price(-5.0, x, T, sabr_normal_vol(-5.0, x, T, q.alpha, q.rho, q.nu))

    density = (normal_call(k + h) - 2 * normal_call(k) + normal_call(k - h)) / h**2
    sd = sabr_normal_vol(-5.0, k, T, q.alpha, q.rho, q.nu) * np.sqrt(T)
    flat = np.exp(-0.5 * ((-5.0 - k) / sd) ** 2) / np.sqrt(2 * np.pi) / sd
    np.testing.assert_allclose(sabr_density(q, -5.0, k, T, normal=True), density / flat, rtol=1e-3)


def test_fit_without_usable_data_says_so(caplog) -> None:
    vol = sabr_vol(F, STRIKES, T, 0.3, 1.0, -0.4, 0.9)
    few = np.where(np.arange(15) < 2, vol, np.nan)
    for args in ((F, STRIKES, T, few), (-5.0, STRIKES, T, vol), (np.nan, STRIKES, T, vol), (F, STRIKES, 0.0, vol),
                 (F, np.full(15, 80.0), T, vol)):  # fmt: skip
        fit = sabr_fit(*args, 1.0)
        assert not fit.ok
        assert not fit.butterfly_ok
        assert np.isnan(fit.params.alpha)
        assert np.isnan(fit.rmse)
        assert fit.note
    assert "no fit" in caplog.text
    holes = vol.copy()
    holes[[1, 4]] = np.nan
    assert sabr_fit(F, STRIKES, T, holes, 1.0).n == 13


def test_quotes_that_are_no_smile_still_give_a_reported_fit() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        strikes, vol = np.sort(rng.uniform(20, 300, 8)), rng.uniform(0.05, 2, 8)
        for fit in (
            sabr_fit(F, strikes, 1.0, vol, 0.5),
            sabr_fit(-5.0, strikes - 150, 0.5, vol * 20, 0.0, normal=True),
        ):
            assert fit.ok
            assert np.isfinite(fit.rmse)
            assert fit.butterfly_ok == (fit.arbitrage == ())
    assert np.isnan(sabr_density(SabrParams(np.nan, 1.0, np.nan, np.nan), F, 80.0, T))


def test_fit_arguments() -> None:
    vol = np.full(15, 0.3)
    with pytest.raises(ConfigError, match="same length"):
        sabr_fit(F, STRIKES[:5], T, vol, 1.0)
    with pytest.raises(ConfigError, match="beta"):
        sabr_fit(F, STRIKES, T, vol, 1.5)
    with pytest.raises(ConfigError, match="beta must be 0"):
        sabr_fit(F, STRIKES, T, vol, 0.5, normal=True)

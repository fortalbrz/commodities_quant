"""Student-t GARCH: the fit, its search range, the parametric VaR and the constant-correlation covariance."""

from __future__ import annotations

import math
from dataclasses import fields
from typing import Any

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError, risk_models
from commodities_quant.risk_models import (
    ROLLING_METHODS,
    GarchFit,
    ccc_covariance,
    fhs_var,
    garch_fit,
    garch_t_var,
    kupiec_pof,
    rolling_var,
    var_exceptions,
)
from commodities_quant.special import student_t_ppf


def sim(n: int, alpha: float, beta: float, nu: float | None, seed: int, var: float = 1e-4) -> np.ndarray:
    """GARCH(1,1) returns with unit-variance t shocks (normal when ``nu`` is None), after a burn-in of 500."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n + 500) if nu is None else rng.standard_t(nu, n + 500) * math.sqrt((nu - 2) / nu)
    r, s2 = np.empty(n + 500), var
    for t in range(n + 500):
        r[t] = math.sqrt(s2) * z[t]
        s2 = var * (1 - alpha - beta) + alpha * r[t] ** 2 + beta * s2
    return r[500:]


def old_search(r: np.ndarray) -> tuple[float, float, float]:
    """The search of 1.1.2, copied: ``(alpha, beta, log-likelihood)``."""
    e = r - r.mean()
    e2, v = e * e, float(np.mean(e * e))
    a_lo, a_hi, b_lo, b_hi = 0.005, 0.35, 0.40, 0.995
    best = (0.05, 0.90)
    for _ in range(6):
        ax, bx = np.linspace(a_lo, a_hi, 17), np.linspace(b_lo, b_hi, 17)
        aa, bb = np.meshgrid(ax, bx, indexing="ij")
        aa, bb = aa.ravel(), bb.ravel()
        keep = aa + bb <= 0.9999
        aa, bb = aa[keep], bb[keep]
        s2, total = np.full_like(aa, v), np.zeros_like(aa)
        for x in e2:
            total += np.log(s2) + x / s2
            s2 = v * (1.0 - aa - bb) + aa * x + bb * s2
        i = int(np.argmin(total))
        best = (float(aa[i]), float(bb[i]))
        da, db = (a_hi - a_lo) / 8.0, (b_hi - b_lo) / 8.0
        a_lo, a_hi = max(best[0] - da, 1e-4), best[0] + da
        b_lo, b_hi = max(best[1] - db, 1e-4), min(best[1] + db, 0.9998)
    return *best, float(-0.5 * (e.size * math.log(2 * math.pi) + total[i]))


@pytest.mark.parametrize(("alpha", "beta"), [(0.6, 0.3), (0.1, 0.85)])
def test_t_fit_recovers_the_parameters(alpha: float, beta: float) -> None:
    for seed in range(3):
        fit = garch_fit(sim(8000, alpha, beta, 5.0, seed), dist="t")
        assert fit.ok
        assert fit.dist == "t"
        assert fit.alpha == pytest.approx(alpha, abs=0.1 if alpha > 0.5 else 0.03)
        assert fit.beta == pytest.approx(beta, abs=0.05)
        assert fit.nu == pytest.approx(5.0, abs=0.8)
        assert np.std(fit.resid) == pytest.approx(1.0, abs=0.1)


def test_normal_fit_is_never_worse_than_the_old_search_and_the_same_inside_its_grid() -> None:
    # "Inside" is read from the old answer alone: alpha below 0.35 and beta above 0.40, the first grid of 1.1.2.
    inside = outside = moved = 0
    series = [
        sim(300, alpha, beta, 5.0 if seed % 2 else None, seed)
        for alpha, beta in [(0.1, 0.85), (0.3, 0.6), (0.6, 0.3), (0.8, 0.1), (0.03, 0.96), (0.0, 0.0)]
        for seed in range(12)
    ]
    # Old answers inside the grid although a zoom pass stopped on the edge of its box.
    series += [sim(1500, 0.05, 0.94, 5.0, 5)[945:1195], sim(1000, 0.05, 0.5, None, 28)]
    for r in series:
        a, b, loglik = old_search(r)
        fit = garch_fit(r)
        assert fit.loglik >= loglik - 1e-9
        assert fit.alpha + fit.beta <= 0.9999 + 1e-12
        if a < 0.35 and b > 0.40:
            inside += 1
            assert (fit.alpha, fit.beta) == (a, b)
            assert fit.loglik == pytest.approx(loglik, abs=1e-6)
        else:
            outside += 1
            moved += fit.loglik > loglik + 1e-6
    assert inside > 15
    assert outside > 15
    assert moved > 15


def test_normal_var_moves_when_the_old_search_stopped_at_its_lowest_beta() -> None:
    # The changes listed in the CHANGELOG: an ordinary clustered series, and one without clusters.
    for r, alpha, beta, old_var in (
        (sim(1000, 0.2, 0.7, 4.0, 1), 0.108, 0.840, 0.01944),
        (sim(250, 0.0, 0.0, 4.0, 11), 0.282, 0.0, 0.02626),
    ):
        assert old_search(r)[1] == pytest.approx(0.3009, abs=1e-4)
        fit = garch_fit(r)
        assert (fit.alpha, fit.beta) == pytest.approx((alpha, beta), abs=0.002)
        assert fhs_var(r).var < 0.9 * old_var


def test_normal_search_reaches_a_very_reactive_series() -> None:
    r = sim(4000, 0.8, 0.1, None, 1)
    fit = garch_fit(r)
    assert old_search(r)[0] < 0.41
    assert fit.alpha == pytest.approx(0.8, abs=0.1)
    assert fit.beta == pytest.approx(0.1, abs=0.05)


def test_the_search_shrinks_after_an_improving_pass(monkeypatch) -> None:
    calls = []
    for name in ("_nll", "_nll_t"):
        real = getattr(risk_models, name)
        monkeypatch.setattr(risk_models, name, lambda *a, _real=real: calls.append(1) or _real(*a))
    for dist, fixed in (("normal", 6), ("t", 1)):  # the first search of `normal`; the final likelihood of `t`
        for seed in range(5):
            calls.clear()
            garch_fit(sim(500, 0.6, 0.3, 5.0, seed), dist)
            assert len(calls) - fixed <= 16


def test_new_fields_come_last_with_defaults() -> None:
    assert [f.name for f in fields(GarchFit)][-2:] == ["dist", "nu"]
    empty = np.empty(0)
    old = GarchFit(1e-6, 0.1, 0.8, 0.0, 1.0, empty, empty, 1e-4, 0, True)
    assert old.dist == "normal"
    assert math.isnan(old.nu)
    assert math.isnan(garch_fit(sim(300, 0.1, 0.8, None, 0)).nu)


def test_t_fit_is_deterministic_scale_free_and_nan_on_bad_data(caplog) -> None:
    r = sim(600, 0.1, 0.85, 5.0, 4)
    a, b, scaled = garch_fit(r, "t"), garch_fit(r, "t"), garch_fit(r * 100, "t")
    assert (a.alpha, a.beta, a.nu, a.loglik) == (b.alpha, b.beta, b.nu, b.loglik)
    assert (scaled.alpha, scaled.beta, scaled.nu) == pytest.approx((a.alpha, a.beta, a.nu), abs=1e-3)
    bad = garch_fit(np.zeros(500), "t")
    assert not bad.ok
    assert bad.dist == "t"
    assert math.isnan(bad.nu)
    assert "garch_fit" in caplog.text
    with pytest.raises(ConfigError, match="dist"):
        garch_fit(r, dist="cauchy")


def test_t_search_follows_the_second_mode_of_the_first_grid() -> None:
    # The best point of the first grid leads to alpha 0.008, beta 0.976 (3851.35); the maximum is in the other basin.
    fit = garch_fit(sim(1000, 0.05, 0.5, 2.3, 103), "t")
    assert fit.loglik > 3852.11
    assert (fit.alpha, fit.beta) == pytest.approx((0.054, 0.530), abs=0.01)


def test_local_minima_are_sorted_and_a_flat_run_counts_once() -> None:
    grid = np.array([[3.0, 9.0, 9.0, 9.0], [9.0, 9.0, 1.0, 1.0], [9.0, 9.0, 9.0, 9.0], [2.0, 9.0, 9.0, 9.0]])
    assert risk_models._local_minima(grid) == [(1, 2), (3, 0), (0, 0)]


def test_normal_data_gives_a_large_nu_and_t_data_a_better_t_fit() -> None:
    gauss = sim(3000, 0.1, 0.85, None, 2)
    assert garch_fit(gauss, "t").nu > 25
    fat = sim(3000, 0.1, 0.85, 5.0, 2)
    assert garch_fit(fat, "t").loglik > garch_fit(fat).loglik + 50


@pytest.mark.parametrize(("alpha", "beta"), [(0.1, 0.85), (0.6, 0.3)])
def test_t_fit_agrees_with_arch(alpha: float, beta: float) -> None:
    arch_model = pytest.importorskip("arch").arch_model
    r = sim(8000, alpha, beta, 5.0, 0)
    ours = garch_fit(r, "t")
    # `arch` works on percent returns, estimates omega freely (ours is tied to the sample variance) and starts the
    # variance from its own backcast: the estimates agree within a small part of their standard errors.
    model = arch_model(r * 100, mean="Constant", vol="GARCH", p=1, q=1, dist="t")
    res = model.fit(disp="off")
    shift = r.size * math.log(100)
    assert ours.alpha == pytest.approx(res.params["alpha[1]"], abs=0.02)
    assert ours.beta == pytest.approx(res.params["beta[1]"], abs=0.01)
    assert ours.nu == pytest.approx(res.params["nu"], abs=0.2)
    assert ours.loglik == pytest.approx(res.loglikelihood + shift, abs=1.0)
    # The likelihood function itself: arch evaluated at our parameters (only the first variance differs).
    fixed = model.fix([ours.mean * 100, ours.omega * 1e4, ours.alpha, ours.beta, ours.nu])
    assert ours.loglik == pytest.approx(fixed.loglikelihood + shift, abs=0.5)


def test_garch_t_var_one_day_is_the_closed_form() -> None:
    r = sim(3000, 0.1, 0.85, 5.0, 3)
    fit = garch_fit(r, "t")
    res = garch_t_var(r, 0.99)
    unit = math.sqrt((fit.nu - 2) / fit.nu)
    sigma = math.sqrt(fit.next_sigma2)
    assert res.method == "garch_t"
    assert res.n == 3000
    assert res.var == pytest.approx(-fit.mean + sigma * unit * student_t_ppf(0.99, fit.nu))
    draws = np.random.default_rng(0).standard_t(fit.nu, 4_000_000) * unit * sigma + fit.mean
    q = np.quantile(draws, 0.01)
    assert res.var == pytest.approx(-q, rel=0.01)
    assert res.es == pytest.approx(-draws[draws <= q].mean(), rel=0.02)
    assert res.var > -fit.mean + sigma * 2.3263  # above the normal quantile at 99 %


def test_garch_t_var_over_several_days_is_simulated_and_seeded() -> None:
    r = sim(1500, 0.1, 0.85, 5.0, 3)
    one, ten = garch_t_var(r, 0.99), garch_t_var(r, 0.99, horizon=10, n_sims=20_000, seed=3)
    assert ten.var == garch_t_var(r, 0.99, horizon=10, n_sims=20_000, seed=3).var
    assert ten.var > 1.5 * one.var
    assert ten.es > ten.var
    # the simulated variance over the horizon is the sum of the GARCH variance forecasts
    fit, s2, total = garch_fit(r, "t"), 0.0, 0.0
    for h in range(10):
        s2 = fit.next_sigma2 if h == 0 else fit.omega + (fit.alpha + fit.beta) * s2
        total += s2
    assert ten.var == pytest.approx(-10 * fit.mean + 2.5 * math.sqrt(total), rel=0.12)
    short = garch_t_var(r[:50])
    assert math.isnan(short.var)
    assert short.note
    cases: list[tuple[dict[str, Any], str]] = [
        ({"level": 1.0}, "level"),
        ({"horizon": 0}, "horizon"),
        ({"seed": -1}, "seed"),
        ({"n_sims": 0}, "n_sims"),
        ({"horizon": 1000, "n_sims": 10**5}, "cells"),
    ]
    for kwargs, match in cases:
        with pytest.raises(ConfigError, match=match):
            garch_t_var(r, **kwargs)


def test_fhs_accepts_the_t_filter_and_defaults_to_the_normal_one() -> None:
    r = sim(1200, 0.1, 0.85, 4.0, 5)
    assert fhs_var(r).var == fhs_var(r, dist="normal").var
    t = fhs_var(r, dist="t")
    assert t.method == "fhs"
    assert t.var != fhs_var(r).var
    assert t.var == pytest.approx(fhs_var(r).var, rel=0.15)  # the residuals are empirical: only the filter changes
    with pytest.raises(ConfigError, match="dist"):
        fhs_var(r, dist="x")


def test_t_var_passes_kupiec_where_the_normal_quantile_is_too_low() -> None:
    # P(unit-variance t5 < -2.326) = 1.5 %: about 60 exceptions instead of 40 in 4,000 days.
    n, window = 4750, 750
    r = sim(n, 0.08, 0.90, 5.0, 7)
    t_var = rolling_var(r, "garch_t", 0.99, window=window, refit=125)
    ex_t = kupiec_pof(var_exceptions(r, t_var)[window:], 0.99)
    normal = np.full(n, np.nan)
    for start in range(window, n, 125):  # the same filter with the normal likelihood and the normal quantile
        fit = garch_fit(r[start - window : start])
        s2 = fit.next_sigma2
        for t in range(start, min(start + 125, n)):
            normal[t] = -fit.mean + 2.3263 * math.sqrt(s2)
            s2 = fit.omega + fit.alpha * (r[t] - fit.mean) ** 2 + fit.beta * s2
    ex_n = kupiec_pof(var_exceptions(r, normal)[window:], 0.99)
    assert ex_t.n == ex_n.n == n - window
    assert ex_t.pvalue > 0.05
    assert ex_n.pvalue < 0.01
    assert ex_n.exceptions > 1.25 * 0.01 * ex_n.n


def test_rolling_var_with_dist_is_point_in_time() -> None:
    assert ROLLING_METHODS[:4] == ("historical", "normal", "ewma", "fhs")
    r = pd.Series(sim(420, 0.1, 0.85, 5.0, 6), index=pd.bdate_range("2020-01-01", periods=420))
    for method in ("fhs", "garch_t"):
        base = rolling_var(r, method, 0.99, window=250, refit=40, dist="t")
        assert base.iloc[:250].isna().all()
        assert base.iloc[250:].notna().all()
        assert base.name == f"{method}_var"
        bumped = r.copy()
        bumped.iloc[330] = -0.3
        after = rolling_var(bumped, method, 0.99, window=250, refit=40, dist="t")
        pd.testing.assert_series_equal(base.iloc[:331], after.iloc[:331])
        assert after.iloc[331] > base.iloc[331]
        # on a refit day the rolling figure is the one-shot figure of the same window
    first = rolling_var(r, "garch_t", 0.99, window=250, refit=40).iloc[250]
    assert first == pytest.approx(garch_t_var(r.iloc[:250], 0.99).var)
    assert not rolling_var(r, "fhs", window=250, dist="t").equals(rolling_var(r, "fhs", window=250))
    with pytest.raises(ConfigError, match="dist"):
        rolling_var(r, "historical", dist="x")


def test_ccc_equals_the_sample_covariance_when_volatility_is_constant() -> None:
    # Returns of +-c with mean zero: every squared shock is the variance, so any GARCH keeps it constant.
    rng = np.random.default_rng(0)
    base = np.repeat([1.0, -1.0], 200)
    x = rng.permutation(base)
    y = np.where(rng.random(400) < 0.8, x, -x)
    y[np.flatnonzero(y == np.sign(y.sum()))[: abs(int(y.sum())) // 2]] *= -1.0  # back to mean zero
    r = pd.DataFrame({"A": 0.01 * x, "B": 0.02 * y, "C": 0.005 * rng.permutation(base)})
    cov = ccc_covariance(r)
    assert list(cov.index) == list(cov.columns) == ["A", "B", "C"]
    np.testing.assert_allclose(cov.to_numpy(), np.cov(r.to_numpy(), rowvar=False, ddof=0), rtol=1e-9, atol=1e-15)
    # Gaussian draws: the fits find a little spurious clustering, the correlation stays within 0.03.
    chol = np.linalg.cholesky(np.array([[1.0, 0.7, -0.3], [0.7, 1.0, 0.1], [-0.3, 0.1, 1.0]]))
    g = 0.01 * rng.standard_normal((2000, 3)) @ chol.T
    c = ccc_covariance(g)
    assert isinstance(c, np.ndarray)
    d = np.sqrt(np.diag(c))
    np.testing.assert_allclose(c / np.outer(d, d), np.corrcoef(g, rowvar=False), atol=0.03)


def test_ccc_is_positive_semidefinite_and_follows_todays_volatility() -> None:
    rng = np.random.default_rng(1)
    common = sim(400, 0.1, 0.85, 5.0, 11)
    r = pd.DataFrame({f"A{i}": common + 0.002 * rng.standard_normal(400) * (i % 3) for i in range(12)})
    r.iloc[::17, 3] = np.nan  # a different holiday calendar
    for dist in ("normal", "t"):
        cov = ccc_covariance(r, dist=dist).to_numpy()
        np.testing.assert_array_equal(cov, cov.T)
        assert np.linalg.eigvalsh(cov).min() > -1e-12 * np.trace(cov)
        assert cov[3, 3] == pytest.approx(garch_fit(r["A3"], dist).next_sigma2)
    storm = r[["A1", "A2"]].copy()
    storm.iloc[-5:, 0] = 0.06
    assert ccc_covariance(storm).loc["A1", "A1"] > 3 * ccc_covariance(r).loc["A1", "A1"]


def test_ccc_bad_columns_are_nan_with_a_log_line(caplog) -> None:
    r = pd.DataFrame(sim(1200, 0.1, 0.8, None, 3).reshape(300, 4), columns=list("ABCD"))
    r["B"] = 0.0
    r.loc[50:, "C"] = np.nan
    cov = ccc_covariance(r)
    assert cov.loc[["B", "C"]].isna().all().all()
    assert cov[["B", "C"]].isna().all().all()
    assert cov.loc[["A", "D"], ["A", "D"]].notna().all().all()
    assert "B" in caplog.text
    assert "C" in caplog.text
    split = pd.DataFrame({"A": r["A"].where(r.index < 150), "D": r["D"].where(r.index >= 150)})
    assert ccc_covariance(split).isna().all().all()  # no common day: no correlation
    assert "common" in caplog.text
    assert ccc_covariance(r[["A"]]).shape == (1, 1)
    assert ccc_covariance(r[["B"]]).isna().all().all()
    with pytest.raises(ConfigError, match="dist"):
        ccc_covariance(r, dist="x")
    with pytest.raises(ConfigError, match="2-D"):
        ccc_covariance(np.zeros(5))

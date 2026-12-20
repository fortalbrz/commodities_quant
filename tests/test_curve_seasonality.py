"""Seasonal premium of futures curves by delivery month, expanding premium, Sørensen model, seasonal PCA."""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
import pytest

from commodities_quant import curve_seasonality as cs
from commodities_quant.backend import gpu_available
from commodities_quant.contracts import listed_contracts, parse_code
from commodities_quant.errors import ConfigError, DependencyError
from commodities_quant.instruments import load_instruments
from tests.conftest import seasonal_history

SPECS = load_instruments()
ZC = SPECS["ZC"]  # listed months H K N U Z = 3, 5, 7, 9, 12
CL = SPECS["CL"]  # 12 listed months; each contract matures in the month before delivery
PLANTED = {3: 0.02, 5: 0.03, 7: 0.01, 9: -0.04, 12: -0.02}


def test_premium_recovers_planted() -> None:
    fit = cs.seasonal_premium(seasonal_history(ZC, premium=PLANTED), ZC)
    for month, value in PLANTED.items():
        assert fit.premium[month] == pytest.approx(value, abs=0.005), month
    assert fit.premium[[3, 5, 7, 9, 12]].sum() == pytest.approx(0.0, abs=1e-12)
    assert fit.premium.drop([3, 5, 7, 9, 12]).isna().all()
    assert list(fit.premium.index) == list(range(1, 13))
    assert fit.dates_used == 1044
    assert fit.dates_skipped == 0
    assert fit.basis == "months"


def test_fourier_basis_smooth() -> None:
    planted = {m: 0.03 * np.cos(2 * np.pi * m / 12) for m in range(1, 13)}
    fit = cs.seasonal_premium(seasonal_history(CL, years=3, premium=planted), CL, basis="fourier", harmonics=1)
    np.testing.assert_allclose(fit.premium.to_numpy(), [planted[m] for m in range(1, 13)], atol=0.005)


def test_premium_invariant_to_date_scaling() -> None:
    history = seasonal_history(ZC, years=2, premium=PLANTED, seed=3)
    base = cs.seasonal_premium(history, ZC)
    day = history["base_date"].iloc[500]
    scaled = history.copy()
    scaled.loc[scaled["base_date"] == day, "last_price"] *= 1.3
    shuffled = scaled.sample(frac=1.0, random_state=1)
    again = cs.seasonal_premium(shuffled, ZC)
    pd.testing.assert_series_equal(again.premium, base.premium, atol=1e-12, rtol=0)


def test_premium_skips_thin_dates(caplog) -> None:
    history = seasonal_history(ZC, years=2, premium=PLANTED, seed=4)
    days = history["base_date"].drop_duplicates().to_numpy()
    two = history[history["base_date"] != days[0]]
    thin = history[history["base_date"] == days[0]].iloc[:2]
    bad_price = history[history["base_date"] == days[1]].copy()
    bad_price.loc[bad_price.index[0], "last_price"] = 0.0
    one_month = history[(history["base_date"] == days[2]) & (history["contract"].str[2] == "Z")]
    frame = pd.concat([two[~two["base_date"].isin(days[1:3])], thin, bad_price, one_month])
    with caplog.at_level(logging.WARNING):
        fit = cs.seasonal_premium(frame, ZC)
    assert fit.dates_skipped == 2  # the two-contract date and the one-month date
    assert fit.dates_used == len(days) - 2
    assert "non-positive" in caplog.text
    assert np.isfinite(fit.premium[3])
    with caplog.at_level(logging.WARNING):
        empty = cs.seasonal_premium(thin, ZC)
    assert empty.premium.isna().all()
    assert empty.dates_used == 0


def test_delivery_month_from_code() -> None:
    history = seasonal_history(CL, years=1)
    points = cs.curve_points(history, CL)
    row = points[points["contract"] == "CLG19"].iloc[0]
    assert row["month"] == 2  # matures 2019-01-22, delivers in February
    assert set(points.columns) == {"base_date", "contract", "month", "tau", "log_price"}
    assert (points["tau"] > 0).all()
    assert (points["tau"] <= 2.0).all()


def test_missing_maturity_uses_expiry_rule() -> None:
    history = seasonal_history(ZC, years=1)
    gaps = history.assign(maturity=pd.Series(pd.NaT, index=history.index, dtype="datetime64[ns]"))
    np.testing.assert_allclose(cs.curve_points(gaps, ZC)["tau"], cs.curve_points(history, ZC)["tau"])


def _cluster_se(history: pd.DataFrame) -> np.ndarray:
    """Date-clustered sandwich, computed directly: residualize per date on [1, tau], pooled least squares."""
    points = cs.curve_points(history, ZC)
    months = list(ZC.months)
    rows_z, rows_y, dates = [], [], []
    for day, group in points.groupby("base_date"):
        design = np.column_stack([np.ones(len(group)), group["tau"]])
        hat = design @ np.linalg.pinv(design)
        dummies = (group["month"].to_numpy()[:, None] == np.array(months)[None, :]).astype(float)
        rows_z.append(dummies - hat @ dummies)
        rows_y.append(group["log_price"].to_numpy() - hat @ group["log_price"].to_numpy())
        dates.append(day)
    z, y = np.vstack(rows_z), np.concatenate(rows_y)
    bread = np.linalg.pinv(z.T @ z, rcond=1e-10)  # the ones direction is null (absorbed by the date level)
    coef = bread @ z.T @ y
    meat = sum(
        np.outer(zd.T @ (yd - zd @ coef), zd.T @ (yd - zd @ coef)) for zd, yd in zip(rows_z, rows_y, strict=True)
    )
    return np.sqrt(np.diag(bread @ meat @ bread))


def test_driscoll_kraay_lag0_is_date_cluster() -> None:
    history = seasonal_history(ZC, years=1, premium=PLANTED, seed=5)
    fit = cs.seasonal_premium(history, ZC, se_lags=0)
    np.testing.assert_allclose(fit.se[list(ZC.months)].to_numpy(), _cluster_se(history), rtol=1e-8)


def test_dk_se_covers() -> None:
    covered = 0
    for rep in range(200):
        history = seasonal_history(ZC, years=2, premium=PLANTED, seed=1000 + rep, noise=0.004, noise_ar=0.9)
        fit = cs.seasonal_premium(history, ZC)
        covered += abs(fit.premium[9] - PLANTED[9]) <= 1.96 * fit.se[9]
    assert covered >= 164  # 82 %; the rule-of-thumb bandwidth (5 lags) gives about 62 %


def test_deseasonalize_curve_columns() -> None:
    history = seasonal_history(ZC, years=2, premium=PLANTED, seed=6)
    fit = cs.seasonal_premium(history, ZC)
    out = cs.deseasonalize_curve(history, ZC, fit.premium)
    assert {"seasonal", "deseasonalized_price"} <= set(out.columns)
    row = out[out["contract"].str[2] == "U"].iloc[0]
    assert row["seasonal"] == pytest.approx(fit.premium[9])
    assert row["deseasonalized_price"] == pytest.approx(row["last_price"] * np.exp(-fit.premium[9]))


@pytest.mark.skipif(not gpu_available(), reason="no usable GPU")
def test_gpu_equals_cpu() -> None:
    history = seasonal_history(ZC, years=2, premium=PLANTED, seed=7)
    cpu = cs.seasonal_premium(history, ZC, device="cpu")
    gpu = cs.seasonal_premium(history, ZC, device="gpu")
    pd.testing.assert_series_equal(gpu.premium, cpu.premium, rtol=1e-9, atol=1e-12)


# --- expanding premium (no look-ahead) -----------------------------------------------------------------------------


def test_expanding_premium_no_lookahead() -> None:
    history = seasonal_history(ZC, years=2, premium=PLANTED, seed=8)
    days = np.sort(history["base_date"].unique())
    cut = days[300]
    base = cs.expanding_premium(history, ZC, min_dates=100)
    altered = history.copy()
    later = altered["base_date"] > cut
    altered.loc[later, "last_price"] *= np.exp(np.random.default_rng(3).normal(0, 0.05, int(later.sum())))
    again = cs.expanding_premium(altered, ZC, min_dates=100)
    pd.testing.assert_frame_equal(again.loc[:cut], base.loc[:cut], atol=1e-12, rtol=0)
    assert base.loc[:cut].notna().any().any()
    assert np.isfinite(base.loc[days[100], 3])  # the first value uses exactly min_dates dates
    assert np.isnan(base.loc[days[99], 3])


def test_expanding_premium_last_equals_full() -> None:
    history = seasonal_history(ZC, years=2, premium=PLANTED, seed=9)
    last_day = history["base_date"].max()
    expanding = cs.expanding_premium(history, ZC)
    full = cs.seasonal_premium(history[history["base_date"] < last_day], ZC)
    np.testing.assert_allclose(expanding.loc[last_day].to_numpy(dtype=float), full.premium.to_numpy(), atol=1e-10)
    assert list(expanding.columns) == list(range(1, 13))


def test_expanding_premium_chunk_invariant(monkeypatch) -> None:
    history = seasonal_history(CL, years=2, seed=10)
    full = cs.expanding_premium(history, CL, basis="fourier")
    monkeypatch.setattr(cs, "CURVE_SEASON_MAX_BYTES", 2**14)
    pd.testing.assert_frame_equal(cs.expanding_premium(history, CL, basis="fourier"), full, atol=1e-12, rtol=0)


def test_deseasonalize_curve_with_expanding() -> None:
    history = seasonal_history(ZC, years=2, premium=PLANTED, seed=11)
    expanding = cs.expanding_premium(history, ZC)
    out = cs.deseasonalize_curve(history, ZC, expanding)
    row = out[out["base_date"] == history["base_date"].max()].iloc[0]
    month = {"H": 3, "K": 5, "N": 7, "U": 9, "Z": 12}[row["contract"][2]]
    assert row["seasonal"] == pytest.approx(expanding.loc[row["base_date"], month])
    assert out.loc[out["base_date"] == history["base_date"].min(), "seasonal"].isna().all()


# --- Sørensen two-factor seasonal model -----------------------------------------------------------------------------

TRUE = {"kappa": 1.5, "sigma_chi": 0.3, "sigma_xi": 0.15, "rho": 0.3, "mu": 0.0, "lam": 0.05, "mu_star": 0.01}


def _a_tau(tau: np.ndarray, p: dict[str, float]) -> np.ndarray:
    k, sc, sx, rho = p["kappa"], p["sigma_chi"], p["sigma_xi"], p["rho"]
    return (p["mu_star"] * tau - (1 - np.exp(-k * tau)) * p["lam"] / k
            + 0.5 * ((1 - np.exp(-2 * k * tau)) * sc**2 / (2 * k) + sx**2 * tau
                     + 2 * (1 - np.exp(-k * tau)) * rho * sc * sx / k))  # fmt: skip


def _simulate_sorensen(
    spec, years: int = 3, a1: float = 0.03, positions: int = 6, seed: int = 0, days: pd.DatetimeIndex | None = None
) -> pd.DataFrame:
    """Stored-format history simulated from the Sørensen model with s(m) = a1 cos(2πm/12)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-02", periods=261 * years) if days is None else days
    k, sc, sx, rho = TRUE["kappa"], TRUE["sigma_chi"], TRUE["sigma_xi"], TRUE["rho"]
    chi, xi, rows = 0.0, 4.0, []
    for i, day in enumerate(days):
        if i:
            dt = (day - days[i - 1]).days / 365.25
            decay = np.exp(-k * dt)
            cov = np.array([[sc**2 * (1 - decay**2) / (2 * k), rho * sc * sx * (1 - decay) / k],
                            [rho * sc * sx * (1 - decay) / k, sx**2 * dt]])  # fmt: skip
            shock = np.linalg.cholesky(cov) @ rng.standard_normal(2)
            chi, xi = decay * chi + shock[0], xi + TRUE["mu"] * dt + shock[1]
        for code in listed_contracts(day.date(), positions, spec):
            maturity = pd.Timestamp(spec.maturity(code))
            tau = (maturity - day).days / 365.25
            month = parse_code(code).month
            log_price = (np.exp(-k * tau) * chi + xi + _a_tau(np.array(tau), TRUE)
                         + a1 * np.cos(2 * np.pi * month / 12) + 0.005 * rng.standard_normal())  # fmt: skip
            rows.append((day, code, maturity, float(np.exp(log_price))))
    return pd.DataFrame(rows, columns=["base_date", "contract", "maturity", "last_price"]).astype(
        {"base_date": "datetime64[ns]", "maturity": "datetime64[ns]", "last_price": "float64"}
    )


@pytest.fixture(scope="module")
def sorensen_case() -> tuple[pd.DataFrame, cs.SorensenFit]:
    history = _simulate_sorensen(CL)
    return history, cs.sorensen(history, CL, harmonics=1, max_contracts=6)


def test_sorensen_recovers_parameters(sorensen_case) -> None:
    _, fit = sorensen_case
    assert fit.converged
    assert fit.params["kappa"] == pytest.approx(TRUE["kappa"], rel=0.35)
    expected = 0.03 * np.cos(2 * np.pi * np.arange(1, 13) / 12)
    np.testing.assert_allclose(fit.premium.to_numpy(), expected, atol=0.01)
    assert list(fit.factors.columns) == ["chi", "xi"]
    assert np.isfinite(fit.loglike)
    assert {"kappa", "sigma_chi", "sigma_xi", "rho", "mu", "lam", "mu_star", "a1", "b1", "s1", "s6"} <= set(
        fit.params.index
    )


def test_sorensen_premium_matches_seasonal_premium(sorensen_case) -> None:
    history, fit = sorensen_case
    reduced = cs.seasonal_premium(history, CL, basis="fourier", harmonics=1)
    np.testing.assert_allclose(fit.premium.to_numpy(), reduced.premium.to_numpy(), atol=0.01)


def test_sorensen_short_history_nan(caplog) -> None:
    short = _simulate_sorensen(CL, years=1).pipe(lambda h: h[h["base_date"] < h["base_date"].unique()[40]])
    flat = short.assign(last_price=100.0)
    with caplog.at_level(logging.WARNING):
        for frame in (short, flat):
            fit = cs.sorensen(frame, CL, harmonics=1, max_contracts=6)
            assert not fit.converged
            assert fit.params.isna().all()
            assert fit.premium.isna().all()
    assert "sorensen" in caplog.text


def test_sorensen_missing_extra(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "statsmodels.tsa.statespace.mlemodel", None)
    with pytest.raises(DependencyError, match=r"commodities-quant\[stats\]"):
        cs.sorensen(seasonal_history(ZC, years=1), ZC)


# --- constant-maturity seasonal PCA ---------------------------------------------------------------------------------


def test_pca_adjusted_removes_seasonal_component() -> None:
    history = seasonal_history(ZC, years=4, premium=PLANTED, seed=12)
    fit = cs.seasonal_premium(history, ZC)
    pca = cs.seasonal_pca(history, ZC, fit.premium)
    assert pca.explained_raw.iloc[:3].sum() < pca.explained_adjusted.iloc[:3].sum()
    level = pca.loadings_adjusted["pc1"]
    assert (np.sign(level) == np.sign(level.iloc[0])).all()
    np.testing.assert_allclose(pca.tenors, np.arange(1, 7) * 1.5 / 6)
    assert list(pca.loadings_raw.columns) == ["pc1", "pc2", "pc3"]
    assert pca.n > 900


def test_pca_no_cross_date_interpolation() -> None:
    history = seasonal_history(ZC, years=1, seed=13)
    day = history["base_date"].unique()[10]
    thin = pd.concat([history[history["base_date"] != day], history[history["base_date"] == day].iloc[:1]])
    grid = cs.constant_maturity(thin, ZC, None, tenors=6, max_tau=2.0)
    assert grid.loc[day].isna().all()  # one contract: nothing to interpolate, nothing borrowed from other dates
    assert grid.drop(index=day).notna().any(axis=None)


def test_pca_too_few_rows_nan(caplog) -> None:
    history = seasonal_history(ZC, years=1, seed=14)
    short = history[history["base_date"] < history["base_date"].unique()[10]]
    with caplog.at_level(logging.WARNING):
        pca = cs.seasonal_pca(short, ZC, pd.Series(0.0, index=range(1, 13)))
    assert pca.explained_raw.isna().all()
    assert pca.loadings_adjusted.isna().all(axis=None)
    assert "seasonal pca" in caplog.text


def test_unobserved_months_are_nan() -> None:
    history = seasonal_history(ZC, years=2, premium=PLANTED, seed=15)
    kept = history[history["contract"].str[2].isin(["H", "U", "Z"])]  # no K or N contracts
    fit = cs.seasonal_premium(kept, ZC)
    assert fit.premium[[5, 7]].isna().all()
    assert fit.se[[5, 7]].isna().all()
    assert fit.premium[[3, 9, 12]].notna().all()
    assert fit.premium[[3, 9, 12]].sum() == pytest.approx(0.0, abs=1e-12)
    assert fit.premium[9] - fit.premium[3] == pytest.approx(PLANTED[9] - PLANTED[3], abs=0.006)


def test_sorensen_standard_errors_sane(sorensen_case) -> None:
    _, fit = sorensen_case
    assert fit.se[["kappa", "sigma_chi", "sigma_xi", "rho", "a1"]].notna().all()
    assert fit.se["kappa"] < 0.5  # the estimate is within 0.35 of the truth; a numerical Hessian must agree
    assert fit.se["sigma_chi"] < 0.1
    assert fit.se["a1"] < 0.005


# --- final review fixes ---------------------------------------------------------------------------------------------


def test_sorensen_irregular_gaps_recovered() -> None:
    steps = np.tile([1, 21], 150)  # alternating 1 and 21 calendar days: a gap applied one step late shows up
    days = pd.DatetimeIndex(pd.Timestamp("2010-01-04") + pd.to_timedelta(np.concatenate([[0], np.cumsum(steps)]), "D"))
    history = _simulate_sorensen(CL, days=days, seed=3)
    fit = cs.sorensen(history, CL, harmonics=1, max_contracts=6)
    assert fit.converged
    assert fit.params["sigma_chi"] == pytest.approx(TRUE["sigma_chi"], abs=0.08)
    assert fit.params["sigma_xi"] == pytest.approx(TRUE["sigma_xi"], abs=0.04)


def test_sorensen_not_converged_is_nan(sorensen_case, caplog) -> None:
    history, _ = sorensen_case
    with caplog.at_level(logging.WARNING):
        fit = cs.sorensen(history, CL, harmonics=1, max_contracts=6, maxiter=2)
    assert not fit.converged
    assert fit.params.isna().all()
    assert fit.premium.isna().all()
    assert "converge" in caplog.text


def test_sorensen_flat_long_history_nan(caplog) -> None:
    flat = _simulate_sorensen(CL, years=1).assign(last_price=100.0)  # 261 dates
    with caplog.at_level(logging.WARNING):
        fit = cs.sorensen(flat, CL, harmonics=1, max_contracts=6)
    assert not fit.converged
    assert fit.params.isna().all()
    assert "flat" in caplog.text


def test_sorensen_rejects_unidentified_harmonics() -> None:
    history = seasonal_history(ZC, years=1)
    with pytest.raises(ConfigError, match="harmonics"):
        cs.sorensen(history, ZC, harmonics=3)  # 6 seasonal terms on 5 listed months
    with pytest.raises(ConfigError, match="harmonics"):
        cs.sorensen(history, CL, harmonics=6)


def test_fourier_premium_centred_over_listed_months() -> None:
    history = seasonal_history(ZC, years=2, premium=PLANTED, seed=16)
    months = cs.seasonal_premium(history, ZC)
    listed = sorted(ZC.months)
    for k in (2, 3, 6):
        fit = cs.seasonal_premium(history, ZC, basis="fourier", harmonics=k)
        assert fit.premium[listed].sum() == pytest.approx(0.0, abs=1e-10), k
    spanning = cs.seasonal_premium(history, ZC, basis="fourier", harmonics=3)  # 6 terms span the 5 months
    np.testing.assert_allclose(spanning.premium[listed], months.premium[listed], atol=1e-6)
    np.testing.assert_allclose(spanning.se[listed], months.se[listed], rtol=1e-4)
    expanding = cs.expanding_premium(history, ZC, basis="fourier", harmonics=2)
    assert expanding.iloc[-1][listed].sum() == pytest.approx(0.0, abs=1e-10)


def test_pca_flat_changes_nan(caplog) -> None:
    flat = seasonal_history(ZC, years=1, seed=17).assign(last_price=50.0)
    with caplog.at_level(logging.WARNING):
        pca = cs.seasonal_pca(flat, ZC, pd.Series(0.0, index=range(1, 13)))
    assert pca.explained_raw.isna().all()
    assert "seasonal pca" in caplog.text

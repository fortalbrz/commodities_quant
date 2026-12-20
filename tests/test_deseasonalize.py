"""Harmonic seasonal, expanding seasonal, MSTL, unobserved components and seasonality tests."""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
import pytest

from commodities_quant import deseasonalize
from commodities_quant.backend import gpu_available
from commodities_quant.errors import ConfigError, DependencyError

TWO_PI = 2 * np.pi


def _planted(seed: int = 0, years: int = 6, sigma: float = 0.002, start: str = "2015-01-01") -> pd.Series:
    """A random walk in calendar time plus 0.05 cos(2πu) + 0.03 sin(4πu), on weekdays."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=261 * years)
    u = deseasonalize.calendar_years(idx)
    walk = np.cumsum(sigma * rng.standard_normal(len(idx)))
    return pd.Series(walk + 0.05 * np.cos(TWO_PI * u) + 0.03 * np.sin(2 * TWO_PI * u), index=idx, name="x")


def _walk(seed: int, years: int = 6, sigma: float = 0.005) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=261 * years)
    return pd.Series(np.cumsum(sigma * rng.standard_normal(len(idx))), index=idx, name="w")


def test_calendar_years_origin() -> None:
    u = deseasonalize.calendar_years(pd.DatetimeIndex(["2000-01-01", "2001-01-01"]))
    np.testing.assert_allclose(u, [0.0, 366 / 365.25])


def test_planted_seasonal_recovered() -> None:
    fit = deseasonalize.harmonic_seasonal(_planted())
    coef = fit.coef["x"]
    assert fit.harmonics["x"] == 2
    assert coef["a1"] == pytest.approx(0.05, abs=0.01)
    assert coef["b1"] == pytest.approx(0.0, abs=0.01)
    assert coef["a2"] == pytest.approx(0.0, abs=0.01)
    assert coef["b2"] == pytest.approx(0.03, abs=0.01)
    grid = pd.date_range("2001-01-01", "2001-12-31")
    u = deseasonalize.calendar_years(grid)
    truth = 0.05 * np.cos(TWO_PI * u) + 0.03 * np.sin(2 * TWO_PI * u)
    assert fit.amplitude["x"] == pytest.approx(np.ptp(truth), rel=0.1)
    np.testing.assert_allclose(fit.adjusted["x"] + fit.seasonal["x"], _planted(), atol=1e-12)


def test_levels_on_random_walk_is_spurious_differences_is_not() -> None:
    walk = _walk(3)
    diff = deseasonalize.harmonic_seasonal(walk)
    assert diff.r2["w"] < 0.01
    one = deseasonalize.harmonic_seasonal(walk, harmonics=1)
    assert abs(one.coef["w"]["a1"]) < 0.02
    assert abs(one.coef["w"]["b1"]) < 0.02
    levels = deseasonalize.harmonic_seasonal(walk, on="levels")
    assert levels.amplitude["w"] > diff.amplitude["w"]


def test_gaps_do_not_move_seasonal() -> None:
    full = _planted(seed=1)
    keep = np.random.default_rng(9).random(len(full)) > 0.2
    a = deseasonalize.harmonic_seasonal(full, harmonics=2).coef["x"]
    b = deseasonalize.harmonic_seasonal(full[keep], harmonics=2).coef["x"]
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=0.01)


def test_constant_shift_invariant() -> None:
    frame = _planted(seed=2).to_frame()
    a = deseasonalize.harmonic_seasonal(frame)
    b = deseasonalize.harmonic_seasonal(frame + 7.0)
    pd.testing.assert_frame_equal(a.coef, b.coef, atol=1e-10, rtol=0)
    pd.testing.assert_frame_equal(a.seasonal, b.seasonal, atol=1e-10, rtol=0)
    pd.testing.assert_frame_equal(a.adjusted, b.adjusted - 7.0, atol=1e-10, rtol=0)


def test_batched_equals_loop() -> None:
    frame = pd.concat([_planted(seed=s).rename(f"c{s}") for s in range(3)], axis=1)
    rng = np.random.default_rng(5)
    frame = frame.mask(rng.random(frame.shape) < np.array([0.0, 0.1, 0.3]))
    batch = deseasonalize.harmonic_seasonal(frame)
    for col in frame.columns:
        alone = deseasonalize.harmonic_seasonal(frame[col])
        np.testing.assert_allclose(batch.coef[col], alone.coef[col], rtol=1e-10, atol=1e-14)
        assert batch.harmonics[col] == alone.harmonics[col]
        assert batch.nobs[col] == alone.nobs[col]


def test_short_or_constant_column_nan(caplog) -> None:
    frame = _planted(seed=4).to_frame()
    frame["short"] = frame["x"].where(frame.index < frame.index[0] + pd.Timedelta(days=548))
    frame["flat"] = 1.0
    with caplog.at_level(logging.WARNING):
        fit = deseasonalize.harmonic_seasonal(frame)
    assert fit.coef["short"].isna().all()
    assert fit.coef["flat"].isna().all()
    assert np.isnan(fit.amplitude["flat"])
    assert fit.coef["x"].notna().all()
    assert "short" in caplog.text
    assert "flat" in caplog.text


@pytest.mark.parametrize(
    "kwargs", [{"on": "returns"}, {"harmonics": 0}, {"harmonics": 13}, {"max_harmonics": 0}, {"max_harmonics": 13}]
)
def test_bad_options_config_error(kwargs) -> None:
    with pytest.raises(ConfigError):
        deseasonalize.harmonic_seasonal(_planted(), **kwargs)


def test_non_datetime_index_config_error() -> None:
    with pytest.raises(ConfigError, match="datetime"):
        deseasonalize.harmonic_seasonal(pd.Series([1.0, 2.0, 3.0]))


def test_by_month_shape() -> None:
    fit = deseasonalize.harmonic_seasonal(_planted())
    table = deseasonalize.by_month(fit)
    assert list(table.index) == list(range(1, 13))
    assert abs(float(table["x"].mean())) < 0.002
    grid = pd.date_range("2001-01-01", "2001-12-31")
    u = deseasonalize.calendar_years(grid)
    truth = pd.Series(0.05 * np.cos(TWO_PI * u) + 0.03 * np.sin(2 * TWO_PI * u), index=grid)
    np.testing.assert_allclose(table["x"], truth.groupby(grid.month).mean(), atol=0.01)


def test_seasonal_at_matches_fit() -> None:
    fit = deseasonalize.harmonic_seasonal(_planted())
    again = deseasonalize.seasonal_at(fit, pd.DatetimeIndex(fit.seasonal.index[:10]))
    pd.testing.assert_frame_equal(again, fit.seasonal.iloc[:10], atol=1e-14, rtol=0)


@pytest.mark.skipif(not gpu_available(), reason="no usable GPU")
def test_gpu_equals_cpu() -> None:
    frame = pd.concat([_planted(seed=s).rename(f"c{s}") for s in range(4)], axis=1)
    cpu = deseasonalize.harmonic_seasonal(frame, device="cpu")
    gpu = deseasonalize.harmonic_seasonal(frame, device="gpu")
    np.testing.assert_allclose(gpu.coef, cpu.coef, rtol=1e-9, atol=1e-13)


# --- expanding (no look-ahead) ------------------------------------------------------------------------------------


def test_expanding_no_lookahead() -> None:
    frame = _planted(seed=6).to_frame()
    cut = frame.index[900]
    base = deseasonalize.expanding_harmonic(frame)
    noisy = frame.copy()
    noisy.loc[noisy.index > cut, "x"] = np.random.default_rng(1).standard_normal(int((noisy.index > cut).sum()))
    altered = deseasonalize.expanding_harmonic(noisy)
    dropped = deseasonalize.expanding_harmonic(frame.loc[:cut])
    np.testing.assert_array_equal(altered.loc[:cut, "x"], base.loc[:cut, "x"])
    np.testing.assert_allclose(dropped["x"], base.loc[:cut, "x"], rtol=0, atol=1e-12)
    assert base.loc[:cut, "x"].notna().any()


def test_expanding_converges_to_full() -> None:
    frame = _planted(seed=7).to_frame()
    expanding = deseasonalize.expanding_harmonic(frame)
    full = deseasonalize.harmonic_seasonal(frame.iloc[:-1], harmonics=2)
    last = deseasonalize.seasonal_at(full, pd.DatetimeIndex(frame.index[-1:]))
    assert expanding["x"].iloc[-1] == pytest.approx(float(last["x"].iloc[0]), abs=1e-8)


def test_expanding_chunk_invariant(monkeypatch) -> None:
    frame = pd.concat([_planted(seed=s).rename(f"c{s}") for s in range(3)], axis=1)
    full = deseasonalize.expanding_harmonic(frame)
    monkeypatch.setattr(deseasonalize, "DESEASON_MAX_BYTES", 2**16)
    pd.testing.assert_frame_equal(deseasonalize.expanding_harmonic(frame), full, atol=1e-12, rtol=0)


def test_expanding_nan_before_min_years() -> None:
    frame = _planted(seed=8).to_frame()
    out = deseasonalize.expanding_harmonic(frame, min_years=3.0)
    first = out["x"].first_valid_index()
    assert first is not None
    assert (first - frame.index[0]).days >= 3 * 365
    assert out.loc[: frame.index[0] + pd.Timedelta(days=3 * 365 - 5), "x"].isna().all()


# --- MSTL, unobserved components, tests (stats extra) ---------------------------------------------------------------


def test_mstl_columns_and_reconstruction() -> None:
    series = _planted(seed=10, years=5)
    out = deseasonalize.mstl(series)
    assert list(out.columns) == ["trend", "seasonal_5", "seasonal_252", "resid"]
    np.testing.assert_allclose(out.sum(axis=1), series, atol=1e-8)


def test_uc_filtered_has_no_lookahead() -> None:
    series = _planted(seed=11, years=3)
    first = deseasonalize.unobserved_seasonal(series)
    params = first.attrs["params"]
    cut = 500
    altered = series.copy()
    altered.iloc[cut + 1 :] += np.random.default_rng(2).standard_normal(len(series) - cut - 1) * 0.05
    a = deseasonalize.unobserved_seasonal(series, params=params)
    b = deseasonalize.unobserved_seasonal(altered, params=params)
    np.testing.assert_allclose(a["filtered"].iloc[: cut + 1], b["filtered"].iloc[: cut + 1], atol=1e-10)
    assert list(first.columns) == ["filtered", "smoothed"]


def test_tests_size_and_power() -> None:
    size = sum(bool(deseasonalize.seasonality_tests(_walk(100 + s, sigma=0.002)).at["harmonic_wald", "reject_5"])
               for s in range(100))  # fmt: skip
    assert size <= 10
    power = sum(deseasonalize.season_verdict(deseasonalize.seasonality_tests(_planted(seed=200 + s))) == "seasonal"
                for s in range(30))  # fmt: skip
    assert power >= 27
    table = deseasonalize.seasonality_tests(_planted())
    assert list(table.index) == ["kruskal_month", "harmonic_wald", "month_f"]
    assert list(table.columns) == ["stat", "pvalue", "df", "reject_5"]


def test_verdict_rules() -> None:
    def table(k: bool, h: bool, m: bool) -> pd.DataFrame:
        return pd.DataFrame({"reject_5": [k, h, m]}, index=["kruskal_month", "harmonic_wald", "month_f"])

    assert deseasonalize.season_verdict(table(True, True, False)) == "seasonal"
    assert deseasonalize.season_verdict(table(False, False, False)) == "not seasonal"
    assert deseasonalize.season_verdict(table(True, False, True)) == "inconclusive"
    assert deseasonalize.season_verdict(table(False, True, False)) == "inconclusive"


@pytest.mark.parametrize("module", ["statsmodels.tsa.seasonal", "statsmodels.tsa.statespace.structural", "scipy.stats"])
def test_missing_stats_extra(monkeypatch, module: str) -> None:
    monkeypatch.setitem(sys.modules, module, None)
    call = {
        "statsmodels.tsa.seasonal": lambda: deseasonalize.mstl(_planted()),
        "statsmodels.tsa.statespace.structural": lambda: deseasonalize.unobserved_seasonal(_planted()),
        "scipy.stats": lambda: deseasonalize.seasonality_tests(_planted()),
    }[module]
    with pytest.raises(DependencyError, match=r"commodities-quant\[stats\]"):
        call()


def test_short_series_nan_frames(caplog) -> None:
    short = _planted(seed=12).iloc[:300]
    with caplog.at_level(logging.WARNING):
        m = deseasonalize.mstl(short)
        u = deseasonalize.unobserved_seasonal(short.iloc[:100])
        t = deseasonalize.seasonality_tests(short)
    assert m.isna().all().all()
    assert u.isna().all().all()
    assert t["pvalue"].isna().all()
    assert deseasonalize.season_verdict(t) == "inconclusive"
    assert "mstl" in caplog.text
    assert "unobserved" in caplog.text
    assert "seasonality tests" in caplog.text


# --- final review fixes ---------------------------------------------------------------------------------------------


def test_random_walk_gets_no_seasonal() -> None:
    walks = pd.concat([_walk(100 + i, sigma=0.015).rename(i) for i in range(40)], axis=1)
    fit = deseasonalize.harmonic_seasonal(walks)
    assert (fit.harmonics == 0).mean() >= 0.8  # BIC may choose no seasonal at all
    zero = fit.harmonics == 0
    assert (fit.amplitude[zero] == 0).all()
    assert (fit.coef.loc[:, zero] == 0).all(axis=None)
    assert (fit.r2[zero] == 0).all()
    planted = deseasonalize.harmonic_seasonal(_planted().to_frame())
    assert int(planted.harmonics["x"]) == 2


def test_mstl_boundary_length_nan(caplog) -> None:
    pytest.importorskip("statsmodels")
    series = _planted().iloc[:504]  # exactly two annual periods
    with caplog.at_level(logging.WARNING):
        out = deseasonalize.mstl(series)
    assert out["seasonal_252"].isna().all()
    assert "mstl" in caplog.text


def _failing_fit(monkeypatch, failing: set[str]) -> None:
    """Make the UC optimizer report non-convergence for the methods in ``failing`` (as L-BFGS does on Linux CI)."""
    structural = pytest.importorskip("statsmodels.tsa.statespace.structural")
    original = structural.UnobservedComponents.fit

    def fit(self, *args, **kwargs):
        res = original(self, *args, **kwargs)
        if kwargs.get("method", "lbfgs") in failing:
            res.mle_retvals["converged"] = False
        return res

    monkeypatch.setattr(structural.UnobservedComponents, "fit", fit)


def test_uc_falls_back_when_lbfgs_fails(monkeypatch) -> None:
    _failing_fit(monkeypatch, {"lbfgs"})
    out = deseasonalize.unobserved_seasonal(_planted(seed=11, years=3))
    assert out["smoothed"].notna().all()
    assert "params" in out.attrs


def test_uc_nan_when_every_optimizer_fails(monkeypatch, caplog) -> None:
    _failing_fit(monkeypatch, {"lbfgs", "powell"})
    with caplog.at_level(logging.WARNING):
        out = deseasonalize.unobserved_seasonal(_planted(seed=11, years=3))
    assert out["smoothed"].isna().all()
    assert "did not converge" in caplog.text

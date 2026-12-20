"""Seasonal profiles, paths and the expanding (no-look-ahead) seasonal mean."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.seasonality import BUCKETS, expanding_seasonal, seasonal_paths, seasonal_profile

DAYS = pd.bdate_range("2020-01-01", "2024-12-31")


def jan_up_jul_down() -> pd.Series:
    """Daily increments: every January sums to +1.0, every July to -0.5, other months 0."""
    s = pd.Series(0.0, index=DAYS)
    for year in range(2020, 2025):
        jan = (DAYS.year == year) & (DAYS.month == 1)
        jul = (DAYS.year == year) & (DAYS.month == 7)
        s[jan] = 1.0 / jan.sum()
        s[jul] = -0.5 / jul.sum()
    return s


def test_profile_known_means() -> None:
    prof = seasonal_profile(jan_up_jul_down(), by="month")
    assert list(prof.columns) == ["years", "mean", "median", "std", "q25", "q75", "hit_rate"]
    assert list(prof.index) == list(range(1, 13))
    assert prof.loc[1, "mean"] == pytest.approx(1.0)
    assert prof.loc[1, "median"] == pytest.approx(1.0)
    assert prof.loc[7, "mean"] == pytest.approx(-0.5)
    assert prof.loc[1, "hit_rate"] == 1.0
    assert prof.loc[7, "hit_rate"] == 0.0
    assert (prof["years"] == 5).all()
    assert prof.loc[1, "std"] == pytest.approx(0.0, abs=1e-12)


def test_week_and_doy_buckets() -> None:
    s = pd.Series(1.0, index=pd.date_range("2020-12-25", "2021-01-10"))
    weeks = seasonal_profile(s, by="week")
    assert 53 in weeks.index  # 2020-12-28..2021-01-03 is ISO week 53 of 2020
    doy = seasonal_profile(pd.Series(1.0, index=pd.DatetimeIndex(["2020-12-31", "2021-12-31"])), by="dayofyear")
    assert set(doy.index) == {365, 366}
    assert BUCKETS == ("month", "week", "dayofyear")


def test_paths_rebased() -> None:
    level = pd.Series(np.arange(len(DAYS), dtype=float), index=DAYS)
    paths = seasonal_paths(level, by="dayofyear")
    assert list(paths.columns) == [2020, 2021, 2022, 2023, 2024]
    for year in paths.columns:
        col = paths[year].dropna()
        assert col.iloc[0] == 0.0
        assert col.is_monotonic_increasing


def test_expanding_uses_only_earlier_years() -> None:
    s = jan_up_jul_down()
    exp = expanding_seasonal(s, by="month", min_years=2)
    assert exp.index.equals(s.index)
    assert exp[pd.DatetimeIndex(exp.index).year < 2022].isna().all()  # 2020: 0 earlier years, 2021: 1
    assert exp[(pd.DatetimeIndex(exp.index).year == 2022) & (pd.DatetimeIndex(exp.index).month == 1)].eq(1.0).all()
    assert exp[(pd.DatetimeIndex(exp.index).year == 2023) & (pd.DatetimeIndex(exp.index).month == 7)].eq(-0.5).all()
    changed = s.copy()
    changed[pd.DatetimeIndex(changed.index).year == 2023] *= 10
    exp2 = expanding_seasonal(changed, by="month", min_years=2)
    pd.testing.assert_series_equal(
        exp[pd.DatetimeIndex(exp.index).year <= 2023], exp2[pd.DatetimeIndex(exp2.index).year <= 2023]
    )
    assert not exp[pd.DatetimeIndex(exp.index).year == 2024].equals(exp2[pd.DatetimeIndex(exp2.index).year == 2024])


def test_bad_bucket_or_index_raises() -> None:
    with pytest.raises(ConfigError, match="by"):
        seasonal_profile(jan_up_jul_down(), by="quarter")
    with pytest.raises(ConfigError, match="datetime"):
        seasonal_profile(pd.Series([1.0, 2.0]))
    with pytest.raises(ConfigError, match="min_years"):
        expanding_seasonal(jan_up_jul_down(), min_years=0)


def test_nan_increments_skipped() -> None:
    s = jan_up_jul_down()
    holed = s.copy()
    holed.iloc[::7] = np.nan
    prof = seasonal_profile(holed, by="month")
    assert prof["years"].eq(5).all()
    assert np.isfinite(prof["mean"]).all()
    assert seasonal_profile(pd.Series(dtype=float, index=pd.DatetimeIndex([]))).empty


def test_paths_do_not_depend_on_row_order() -> None:
    level = pd.Series(np.arange(len(DAYS), dtype=float), index=DAYS)
    shuffled = level.sample(frac=1.0, random_state=np.random.default_rng(1))
    pd.testing.assert_frame_equal(seasonal_paths(shuffled), seasonal_paths(level))

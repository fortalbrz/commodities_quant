"""Seasonality: profiles by month / ISO week / day of year, per-year paths, and an expanding seasonal mean.

Inputs are plain pandas Series on a ``DatetimeIndex``. Profiles take **increments** (spread pnl, log returns): they
are summed per (year, bucket) first, then described across years. ``expanding_seasonal`` is the no-look-ahead
variant for signals: the value on a date uses only years strictly before that date's year.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError

#: Supported buckets.
BUCKETS = ("month", "week", "dayofyear")
PROFILE_COLUMNS = ("years", "mean", "median", "std", "q25", "q75", "hit_rate")


def _keys(index: pd.Index, by: str) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(index, pd.DatetimeIndex):
        raise ConfigError(f"seasonality needs a datetime index (DatetimeIndex), got {type(index).__name__}")
    if by not in BUCKETS:
        raise ConfigError(f"by must be one of {BUCKETS}, got {by!r}")
    if by == "week":
        iso = index.isocalendar()
        return iso["year"].to_numpy(dtype=int), iso["week"].to_numpy(dtype=int)
    bucket = index.month if by == "month" else index.day_of_year
    return index.year.to_numpy(dtype=int), np.asarray(bucket, dtype=int)


def _yearly(increments: pd.Series, by: str) -> pd.DataFrame:
    """Bucket x year sums of the finite increments (NaN where a year has no data in the bucket)."""
    years, buckets = _keys(increments.index, by)
    frame = pd.DataFrame({"year": years, "bucket": buckets, "x": increments.to_numpy(dtype=float)})
    frame = frame[np.isfinite(frame["x"])]
    return frame.groupby(["bucket", "year"])["x"].sum().unstack("year")


def seasonal_profile(increments: pd.Series, by: str = "month") -> pd.DataFrame:
    """Across-year statistics of per-(year, bucket) sums of ``increments``.

    Args:
        increments: Additive increments (pnl, log returns) on a DatetimeIndex; NaNs are skipped.
        by: ``"month"`` (1-12), ``"week"`` (ISO week 1-53, ISO year) or ``"dayofyear"`` (1-366).

    Returns:
        Frame indexed by bucket with :data:`PROFILE_COLUMNS`; ``hit_rate`` is the share of years with a positive sum.
        Empty (with the columns) for an empty input.
    """
    table = _yearly(increments, by)
    if table.empty:
        return pd.DataFrame(columns=list(PROFILE_COLUMNS))
    out = pd.DataFrame(
        {
            "years": table.notna().sum(axis=1),
            "mean": table.mean(axis=1),
            "median": table.median(axis=1),
            "std": table.std(axis=1, ddof=1),
            "q25": table.quantile(0.25, axis=1),
            "q75": table.quantile(0.75, axis=1),
            "hit_rate": (table > 0).sum(axis=1) / table.notna().sum(axis=1),
        }
    )
    out.index.name = by
    return out


def seasonal_paths(level: pd.Series, by: str = "dayofyear") -> pd.DataFrame:
    """Per-year paths of a level series, each year rebased to its first observation (for seasonal charts).

    Args:
        level: Level series (spread value, adjusted price) on a DatetimeIndex.
        by: Bucket of the rows, as in :func:`seasonal_profile`.

    Returns:
        Frame bucket x year of ``level - first level of that year`` (last observation per bucket).
    """
    level = level.sort_index()
    years, buckets = _keys(level.index, by)
    frame = pd.DataFrame({"year": years, "bucket": buckets, "x": level.to_numpy(dtype=float)}).dropna()
    frame["x"] -= frame.groupby("year")["x"].transform("first")
    out = frame.groupby(["bucket", "year"])["x"].last().unstack("year")
    out.index.name = by
    out.columns.name = None
    return out


def expanding_seasonal(increments: pd.Series, by: str = "month", min_years: int = 3) -> pd.Series:
    """Seasonal mean known on each date: the mean per-year bucket sum over strictly earlier years.

    Args:
        increments: Additive increments on a DatetimeIndex.
        by: Bucket, as in :func:`seasonal_profile`.
        min_years: Earlier years required before a value is given (NaN before; ``ConfigError`` if < 1).

    Returns:
        Series on the input index.
    """
    years, buckets = _keys(increments.index, by)
    values = lookup_expanding(_expanding_table(increments, by, min_years), buckets, years)
    return pd.Series(values, index=increments.index, name="seasonal_mean")


def _expanding_table(increments: pd.Series, by: str, min_years: int) -> pd.DataFrame:
    """Bucket x year: mean per-year bucket sum over the years strictly before each column's year.

    Columns are the input's years plus the year after the last one (whose value uses every year of the input).
    NaN where fewer than ``min_years`` earlier years exist.

    Raises:
        ConfigError: If ``min_years < 1``.
    """
    if min_years < 1:
        raise ConfigError(f"min_years must be >= 1, got {min_years}")
    table = _yearly(increments, by)
    if table.empty:
        return table
    cols = [*table.columns, int(max(table.columns)) + 1]
    sums = table.fillna(0.0).cumsum(axis=1).reindex(columns=cols).shift(1, axis=1)
    counts = table.notna().astype(int).cumsum(axis=1).reindex(columns=cols).shift(1, axis=1)
    return (sums / counts).where(counts >= min_years)


def lookup_expanding(known: pd.DataFrame, buckets: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Values of an expanding table at ``(bucket, year)`` keys (NaN where absent).

    Args:
        known: Table from ``_expanding_table``.
        buckets: Bucket per key.
        years: Year per key (ISO year for weeks).

    Returns:
        Float array.
    """
    if known.empty:
        return np.full(len(buckets), np.nan)
    lookup = known.stack(future_stack=True)
    return lookup.reindex(pd.MultiIndex.from_arrays([buckets, years])).to_numpy(dtype=float)

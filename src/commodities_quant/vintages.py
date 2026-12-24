"""Point-in-time handling of revised fundamentals: a series published in several vintages.

Stocks, production and balance-sheet estimates are revised after their first release. A table of **vintages** has one
row per publication of one observation: the period it describes (``observed``), the day this value was published
(``vintage``) and the ``value``. Reading it point in time means that on a given day only the vintages published by
then exist. Reading the final revised values on the day of the first release (the usual mistake) uses the future.

Nothing is downloaded: the caller brings the table. Data problems (unparsable dates, missing values) are dropped
with a log line; only bad arguments raise :class:`~commodities_quant.errors.ConfigError`.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError

logger = logging.getLogger(__name__)

#: Columns of a vintage table.
VINTAGE_COLUMNS = ("observed", "vintage", "value")
_MIN_T = 3


def _far_bound(value: Any, lo: pd.Timestamp, hi: pd.Timestamp) -> Any:
    """The bound for a readable date outside ``lo``..``hi``, NaT for anything else."""
    try:
        year = pd.Timestamp(value).year
    except (TypeError, ValueError):  # not a date
        return pd.NaT
    if year > hi.year:
        return hi
    return lo if year < lo.year else pd.NaT


def parse_dates(values: pd.Series) -> pd.Series:
    """Dates of mixed formats and time zones as naive UTC datetimes (NaT where unparsable).

    A date beyond the nanosecond range (a ``9999-12-31`` sentinel) is clipped to the nearest bound, not rejected.
    """
    raw = pd.to_datetime(values, errors="coerce", format="mixed", utc=True).dt.tz_convert(None)
    lo, hi = pd.Timestamp("1678-01-01"), pd.Timestamp("2261-12-31")
    out = raw.mask(raw > hi, hi).mask(raw < lo, lo).dt.as_unit("ns").copy()
    rejected = out.isna() & values.notna()  # pandas 2 also rejects the dates beyond the nanosecond range
    if rejected.any():
        out[rejected] = pd.to_datetime([_far_bound(v, lo, hi) for v in values[rejected]])
    return out


def read_table(source: str | Path | pd.DataFrame, what: str) -> pd.DataFrame:
    """A CSV path or frame as a frame; a missing or empty file is a ``ConfigError``."""
    if not isinstance(source, str | Path):
        return source.copy()
    if not Path(source).is_file():
        raise ConfigError(f"no such {what} file: {source}")
    try:
        return pd.read_csv(source)
    except pd.errors.EmptyDataError:
        raise ConfigError(f"the {what} file is empty: {source}") from None


def load_vintages(source: str | Path | pd.DataFrame, columns: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Read a vintage table (CSV path or frame) into ``observed``, ``vintage``, ``value`` sorted by vintage.

    Args:
        source: CSV path or frame, one row per publication of one observation.
        columns: Our column name -> the file's column name, for the names that differ.

    Returns:
        Frame with datetime ``observed`` and ``vintage`` and float ``value``. Rows with an unparsable date or a
        missing value are dropped (logged); two rows of the same observation and vintage keep the last.

    Raises:
        ConfigError: If the file does not exist or is empty, or a column is missing.
    """
    frame = read_table(source, "vintage")
    names = {c: (columns or {}).get(c, c) for c in VINTAGE_COLUMNS}
    missing = [theirs for theirs in names.values() if theirs not in frame.columns]
    if missing:
        raise ConfigError(f"vintage table lacks column(s): {', '.join(missing)}")
    table = pd.DataFrame(
        {
            "observed": parse_dates(frame[names["observed"]]),
            "vintage": parse_dates(frame[names["vintage"]]),
            "value": pd.to_numeric(frame[names["value"]], errors="coerce"),
        }
    )
    bad = table.isna().any(axis=1) | ~np.isfinite(table["value"].to_numpy(dtype=float))
    if bad.any():
        logger.warning("load_vintages: %d row(s) without a date or a finite value dropped", int(bad.sum()))
    table = table[~bad].drop_duplicates(["observed", "vintage"], keep="last")
    return table.sort_values(["vintage", "observed"], kind="stable").reset_index(drop=True)


def as_of(vintages: pd.DataFrame, when: str | pd.Timestamp) -> pd.Series:
    """What was known on ``when``: each observation with its latest vintage published on or before that day.

    Args:
        vintages: Table from :func:`load_vintages`.
        when: The day.

    Returns:
        Series of values indexed by ``observed`` (observations not yet published are absent).
    """
    day = pd.Timestamp(when)
    day = day.tz_convert(None) if day.tzinfo is not None else day  # naive UTC, like the table
    known = vintages[vintages["vintage"] <= day]
    last = known.sort_values(["observed", "vintage"], kind="stable").drop_duplicates("observed", keep="last")
    return pd.Series(last["value"].to_numpy(dtype=float), index=pd.DatetimeIndex(last["observed"]), name="value")


def _walk(vintages: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """For each date: the newest observation published by then, its value and the vintage of that value."""
    if index.tz is not None or not index.is_monotonic_increasing:
        raise ConfigError("index must be a sorted, timezone-naive DatetimeIndex")
    obs = vintages["observed"].to_numpy(dtype="datetime64[ns]")
    vin = vintages["vintage"].to_numpy(dtype="datetime64[ns]")
    val = vintages["value"].to_numpy(dtype=float)
    order = np.argsort(vin, kind="stable")
    n_events, k = len(order), 0
    state: dict[np.datetime64, tuple[float, np.datetime64]] = {}
    best = None
    out_obs = np.full(len(index), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    out_val = np.full(len(index), np.nan)
    out_vin = np.full(len(index), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    for i, day in enumerate(index.to_numpy(dtype="datetime64[ns]")):
        while k < n_events and vin[order[k]] <= day:
            e = order[k]
            state[obs[e]] = (float(val[e]), vin[e])
            best = obs[e] if best is None or obs[e] > best else best
            k += 1
        if best is not None:
            out_obs[i], (out_val[i], out_vin[i]) = best, state[best]
    return pd.DataFrame({"observed": out_obs, "value": out_val, "vintage": out_vin}, index=index)


def pit_series(vintages: pd.DataFrame, index: pd.DatetimeIndex, max_age_days: int | None = None) -> pd.Series:
    """The point-in-time input of a signal: on each date, the newest observation known then, as revised then.

    Args:
        vintages: Table from :func:`load_vintages`.
        index: Dates (sorted, timezone-naive), e.g. a panel's index.
        max_age_days: A value last published more than this many days before a date is stale (NaN there); ``None``
            keeps it for ever.

    Returns:
        Series on ``index`` (NaN before the first publication).

    ``ConfigError`` if ``index`` is not a sorted, timezone-naive DatetimeIndex.
    """
    walk = _walk(vintages, pd.DatetimeIndex(index))
    value = walk["value"].to_numpy(dtype=float)
    if max_age_days is not None:
        age = (
            walk.index.to_numpy(dtype="datetime64[ns]") - walk["vintage"].to_numpy(dtype="datetime64[ns]")
        ) / np.timedelta64(1, "D")
        value = np.where(age > max_age_days, np.nan, value)
    return pd.Series(value, index=index, name="value")


def _by_observation(vintages: pd.DataFrame, which: str) -> pd.Series:
    ordered = vintages.sort_values(["observed", "vintage"], kind="stable")
    kept = ordered.drop_duplicates("observed", keep=which)  # type: ignore[arg-type]
    return pd.Series(kept["value"].to_numpy(dtype=float), index=pd.DatetimeIndex(kept["observed"]), name="value")


def first_release(vintages: pd.DataFrame) -> pd.Series:
    """The first published value of each observation (what a trader saw on release day)."""
    return _by_observation(vintages, "first")


def final_values(vintages: pd.DataFrame) -> pd.Series:
    """The last published value of each observation (what a database shows today)."""
    return _by_observation(vintages, "last")


def lookahead_gap(vintages: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """The point-in-time series against the two naive reads, on the dates of ``index``.

    Args:
        vintages: Table from :func:`load_vintages`.
        index: Dates (sorted, timezone-naive).

    Returns:
        Frame with ``pit`` (as known then), ``first`` (the same observation at its first release), ``final`` (the
        same observation as finally revised) and ``gap = final - pit``: the future a naive backtest imports.
    """
    walk = _walk(vintages, pd.DatetimeIndex(index))
    seen = pd.DatetimeIndex(walk["observed"])
    final = final_values(vintages).reindex(seen).to_numpy(dtype=float)
    first = first_release(vintages).reindex(seen).to_numpy(dtype=float)
    pit = walk["value"].to_numpy(dtype=float)
    return pd.DataFrame({"pit": pit, "first": first, "final": final, "gap": final - pit}, index=index)


@dataclass(frozen=True)
class RevisionStats:
    """How much a series is revised after its first release.

    Attributes:
        table: Per observation with at least two vintages: ``first``, ``last``, ``revision`` (last - first) and
            ``n_vintages``.
        n: Observations in ``table``.
        mean: Mean revision (a value away from 0 means the first estimates are biased).
        std: Sample standard deviation of the revisions.
        up_share: Share of observations revised upward.
        t_stat: ``mean / (std / sqrt(n))``; NaN for fewer than 3 observations or no spread.
    """

    table: pd.DataFrame
    n: int
    mean: float
    std: float
    up_share: float
    t_stat: float


def revision_stats(vintages: pd.DataFrame) -> RevisionStats:
    """Revision of each observation (last minus first vintage) and its summary.

    Args:
        vintages: Table from :func:`load_vintages`.

    Returns:
        :class:`RevisionStats`; NaN summary when no observation was revised or re-published.
    """
    grouped = vintages.sort_values(["observed", "vintage"], kind="stable").groupby("observed")["value"]
    table = pd.DataFrame({"first": grouped.first(), "last": grouped.last(), "n_vintages": grouped.size()})
    table = table[table["n_vintages"] >= 2].copy()
    table["revision"] = table["last"] - table["first"]
    table = table[["first", "last", "revision", "n_vintages"]]
    n = len(table)
    if n == 0:
        return RevisionStats(table, 0, math.nan, math.nan, math.nan, math.nan)
    rev = table["revision"].to_numpy(dtype=float)
    mean = float(rev.mean())
    std = float(rev.std(ddof=1)) if n > 1 else math.nan
    t = mean / (std / math.sqrt(n)) if n >= _MIN_T and std > 0.0 else math.nan
    return RevisionStats(table, n, mean, std, float((rev > 0.0).mean()), t)

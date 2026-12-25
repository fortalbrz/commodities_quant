"""Exogenous signals from user-supplied files, aligned point in time: positioning (COT), fundamentals and weather.

Nothing is downloaded here (see :mod:`~commodities_quant.public_data`): the caller brings files or frames with a
documented schema. Every series enters a panel through
:func:`align_release`, so a value is visible only from its **release** date (the explicit ``release_col``, or the
observation date plus ``lag_days``), never from the date it describes. A series that is revised after release is not
modelled: pass the first-release values.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.panel import AssetPanel

logger = logging.getLogger(__name__)

#: CFTC disaggregated futures-only report: our column -> CFTC column.
CFTC_DISAGGREGATED = {
    "report_date": "Report_Date_as_YYYY-MM-DD",
    "market": "Market_and_Exchange_Names",
    "open_interest": "Open_Interest_All",
    "prod_long": "Prod_Merc_Positions_Long_All",
    "prod_short": "Prod_Merc_Positions_Short_All",
    "mm_long": "M_Money_Positions_Long_All",
    "mm_short": "M_Money_Positions_Short_All",
}
#: Tuesday positions are published on Friday afternoon, after the close: usable from the next trading day (Monday).
#: The Monday and Wednesday reports that started in December 2026 come out within the same four days.
COT_LAG_DAYS = 4
#: Weekly data older than this many days is stale.
COT_MAX_AGE_DAYS = 21
_COT_COLUMNS = ("hedging", "speculative")
_MIN_ENSO_RUN = 2


def _need(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ConfigError(f"missing column(s) {', '.join(missing)}; the frame has {', '.join(map(str, frame.columns))}")


def align_release(
    frame: pd.DataFrame,
    index: pd.Index,
    value: str,
    date_col: str,
    release_col: str | None = None,
    lag_days: int = 0,
    max_age_days: int | None = None,
) -> pd.Series:
    """The latest value released on or before each date of ``index``.

    Args:
        frame: One row per observation.
        index: Dates to align to (sorted), e.g. the panel's index.
        value: Column holding the value (NaN rows are dropped: they never replace a known value).
        date_col: Column with the date the value describes.
        release_col: Column with the release date; when given it wins over ``lag_days``.
        lag_days: Days from the observation to its release (>= 0) when there is no ``release_col``.
        max_age_days: Values released more than this many days before a date are stale (NaN there); ``None`` keeps
            them for ever.

    Returns:
        Series on ``index`` (NaN before the first release). ``ConfigError`` on a missing column or ``lag_days < 0``.
    """
    if lag_days < 0:
        raise ConfigError(f"lag_days must be >= 0, got {lag_days}")
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None or not idx.is_monotonic_increasing:
        raise ConfigError("index must be a sorted, timezone-naive DatetimeIndex")
    _need(frame, [value, date_col] + ([release_col] if release_col else []))
    observed = pd.to_datetime(frame[date_col], errors="coerce")
    released = (
        pd.to_datetime(frame[release_col], errors="coerce") if release_col else observed + pd.Timedelta(days=lag_days)
    )
    table = pd.DataFrame(
        {
            "release": released.astype("datetime64[ns]"),
            "observed": observed,
            "value": pd.to_numeric(frame[value], errors="coerce"),
        }
    )
    bad = table[["release", "value"]].isna().any(axis=1)
    if bad.any():
        logger.info("align_release: %d row(s) without a date or a value dropped", int(bad.sum()))
    table = table[~bad].sort_values(["release", "observed"], kind="stable").drop_duplicates("release", keep="last")
    left = pd.DataFrame({"date": idx.astype("datetime64[ns]")})
    tol = None if max_age_days is None else pd.Timedelta(days=max_age_days)
    merged = pd.merge_asof(left, table, left_on="date", right_on="release", direction="backward", tolerance=tol)
    return pd.Series(merged["value"].to_numpy(dtype=float), index=index, name=value)


def load_cot(source: str | Path | pd.DataFrame, columns: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Read a CFTC Commitments of Traders table (CSV path or frame) into standard column names.

    Args:
        source: A CSV path or a frame with the CFTC disaggregated columns (see :data:`CFTC_DISAGGREGATED`).
        columns: Overrides of the mapping ``our column -> file column`` (e.g. for the legacy report).

    Returns:
        Frame ``report_date, market, open_interest, prod_long, prod_short, mm_long, mm_short`` sorted by date and
        market; ``ConfigError`` when the file or a column is missing.
    """
    mapping = {**CFTC_DISAGGREGATED, **(columns or {})}
    if isinstance(source, pd.DataFrame):
        raw = source
    else:
        path = Path(source)
        if not path.is_file():
            raise ConfigError(f"COT file not found: {path}")
        raw = pd.read_csv(path)
    _need(raw, list(mapping.values()))
    out = raw[list(mapping.values())].set_axis(list(mapping), axis=1)
    out["report_date"] = pd.to_datetime(out["report_date"], errors="coerce")
    for col in ("open_interest", "prod_long", "prod_short", "mm_long", "mm_short"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    dropped = int(out["report_date"].isna().sum())
    if dropped:
        logger.warning("load_cot: %d row(s) with an unreadable date dropped", dropped)
    return (
        out.dropna(subset=["report_date"]).sort_values(["report_date", "market"], kind="stable").reset_index(drop=True)
    )


def _market(cot: pd.DataFrame, pattern: str) -> pd.DataFrame:
    if "code" in cot.columns:
        exact = cot[cot["code"].astype(str) == pattern]
        if not exact.empty:
            return exact
    hit = cot[cot["market"].astype(str).str.contains(pattern, case=False, regex=False)]
    names = hit["market"].value_counts()
    if names.empty:
        raise ConfigError(f"no market matches {pattern!r} in the COT table")
    if len(names) > 1:
        logger.warning("cot: %r matches %d markets; using %r", pattern, len(names), names.index[0])
    return hit[hit["market"] == names.index[0]]


def cot_pressure(cot: pd.DataFrame, market: str) -> pd.DataFrame:
    """Hedging pressure ``(producer long - short) / open interest`` and speculative pressure (managed money).

    Args:
        cot: :func:`load_cot` frame.
        market: A CFTC contract code when the frame has a ``code`` column, else text matched (case-insensitively) in
            the market names; the best-covered match is used.

    Returns:
        Frame ``report_date, hedging, speculative`` (NaN where the open interest is not positive), and
        ``release_date`` when the input has it. A ``market`` that matches nothing raises ``ConfigError``.
    """
    sub = _market(cot, market)
    oi = sub["open_interest"].where(sub["open_interest"] > 0)
    out = pd.DataFrame(
        {
            "report_date": sub["report_date"].to_numpy(),
            "hedging": ((sub["prod_long"] - sub["prod_short"]) / oi).to_numpy(),
            "speculative": ((sub["mm_long"] - sub["mm_short"]) / oi).to_numpy(),
        }
    )
    if "release_date" in sub.columns:
        out["release_date"] = sub["release_date"].to_numpy()
    return out


def _percentile() -> Callable[[np.ndarray], float]:
    def rank(x: np.ndarray) -> float:
        last = x[-1]
        finite = x[np.isfinite(x)]
        return (
            float((finite < last).sum() + 0.5 * (finite == last).sum()) / len(finite) if np.isfinite(last) else np.nan
        )

    return rank


def _weekly_percentile(values: pd.Series, window: int) -> np.ndarray:
    """Percentile of each observation among the last ``window`` weeks, each week counted once (its last report)."""
    v = values.to_numpy(dtype=float)
    day = pd.DatetimeIndex(values.index).to_numpy("datetime64[D]").astype(np.int64)
    week = (day + 3) // 7  # weeks start on Monday (1970-01-01 was a Thursday)
    last_of_week = np.flatnonzero(np.append(week[1:] != week[:-1], True)) if len(v) else np.empty(0, dtype=int)
    rank = _percentile()
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        earlier = last_of_week[: np.searchsorted(last_of_week, i)]
        earlier = earlier[week[earlier] != week[i]][-(window - 1) :]
        x = np.append(v[earlier], v[i])
        if np.isfinite(x).sum() >= window // 2:
            out[i] = rank(x)
    return out


def cot_signal(
    cot: pd.DataFrame,
    panel: AssetPanel,
    markets: Mapping[str, str],
    column: str = "hedging",
    window: int = 156,
    lag_days: int = COT_LAG_DAYS,
    max_age_days: int | None = COT_MAX_AGE_DAYS,
) -> pd.DataFrame:
    """Centred trailing percentile ``2 * pct - 1`` of a COT pressure, visible from its release date.

    The percentile ranks each pressure within the last ``window`` weeks (half of them needed). Since December 2026 the
    report comes twice a week: an earlier week counts once, with its last report, so ``window`` still means weeks.
    Whether high hedging or speculative pressure is a buy or a sell signal is a hypothesis for the caller to test (the
    literature has hedging pressure positive and speculators crowded), so the sign is not chosen here.

    Args:
        cot: :func:`load_cot` frame.
        panel: The assets.
        markets: Asset -> CFTC code or text (see :func:`cot_pressure`).
        column: ``hedging`` or ``speculative``.
        window: Weeks ranked (>= 4).
        lag_days: Days from the report date to its usable day (>= 0); 4 = the Monday after a Friday release. Ignored
            when the frame has ``release_date`` (:func:`~commodities_quant.public_data.cot_table`).
        max_age_days: A score older than this is stale (NaN); ``None`` keeps it for ever.

    Returns:
        Score frame on the panel; NaN (and a warning) for an asset whose market is not in the table, or that has no
        entry in ``markets``.
    """
    if column not in _COT_COLUMNS or window < 4:
        raise ConfigError(f"column must be one of {', '.join(_COT_COLUMNS)} and window >= 4; got {column!r}, {window}")
    out = pd.DataFrame(np.nan, index=panel.pnl.index, columns=panel.pnl.columns)
    for asset in panel.pnl.columns:
        pattern = markets.get(str(asset))
        if pattern is None:
            logger.warning("cot_signal: no COT market given for %s; NaN scores", asset)
            continue
        try:
            pressure = cot_pressure(cot, pattern)
        except ConfigError as exc:
            logger.warning("cot_signal: %s; NaN scores for %s", exc, asset)
            continue
        pct = _weekly_percentile(pressure.set_index("report_date")[column], window)
        released = "release_date" if "release_date" in pressure.columns else None
        out[asset] = align_release(
            pressure.assign(score=2.0 * pct - 1.0),
            panel.pnl.index,
            "score",
            "report_date",
            release_col=released,
            lag_days=lag_days,
            max_age_days=max_age_days,
        ).where(panel.traded[asset])
    return out


def stocks_to_use(stocks: pd.Series, use: pd.Series) -> pd.Series:
    """Ending stocks over total use (NaN where the use is not positive).

    Args:
        stocks: Ending stocks.
        use: Total use (same index).

    Returns:
        The ratio.
    """
    return stocks / use.where(use > 0)


def seasonal_anomaly(series: pd.Series, years: int = 5, tol_days: int = 15) -> pd.Series:
    """The value minus the mean of the same time of year (within ``tol_days``) over the last ``years`` years.

    Args:
        series: Observations on a sorted date index.
        years: Earlier years averaged (>= 1); a row needs all of them.
        tol_days: Half-width in days of the same-time-of-year match (>= 0).

    Returns:
        Series on the same index; NaN while fewer than ``years`` earlier years (each with an observation inside the
        tolerance) exist. Only earlier observations are used.
    """
    if years < 1 or tol_days < 0:
        raise ConfigError(f"need years >= 1 and tol_days >= 0; got {years}, {tol_days}")
    s = series.dropna()
    t = s.index.to_numpy(dtype="datetime64[D]")
    v = s.to_numpy(dtype=float)
    out = pd.Series(np.nan, index=series.index, dtype=float)
    for i, d in enumerate(t):
        means = []
        for k in range(1, years + 1):
            centre = (pd.Timestamp(d) - pd.DateOffset(years=k)).to_datetime64().astype("datetime64[D]")
            lo = np.searchsorted(t, centre - np.timedelta64(tol_days, "D"))
            hi = min(np.searchsorted(t, centre + np.timedelta64(tol_days, "D"), side="right"), i)  # strictly earlier
            if hi <= lo:
                break
            means.append(v[lo:hi].mean())
        else:
            out.loc[s.index[i]] = v[i] - float(np.mean(means))
    return out


def surprise_z(actual: pd.Series, expected: pd.Series, min_obs: int = 12) -> pd.Series:
    """``(actual - expected)`` over the standard deviation of the *earlier* surprises (a report-day shock in sigmas).

    Args:
        actual: Reported values.
        expected: Consensus or model expectation (same index).
        min_obs: Earlier surprises needed (>= 2).

    Returns:
        Series on the common index (NaN until ``min_obs`` earlier surprises exist).
    """
    if min_obs < 2:
        raise ConfigError(f"min_obs must be >= 2, got {min_obs}")
    surprise = actual - expected.reindex(actual.index)
    sd = surprise.expanding(min_periods=min_obs).std().shift(1)
    return surprise / sd.where(sd > 0)


def degree_days(temperature: pd.Series, base: float = 18.3) -> pd.DataFrame:
    """Heating and cooling degree days relative to ``base`` (18.3 C = 65 F).

    Args:
        temperature: Mean temperature per period.
        base: Balance temperature.

    Returns:
        Frame ``hdd`` (``max(base - T, 0)``) and ``cdd`` (``max(T - base, 0)``).
    """
    return pd.DataFrame(
        {"hdd": (base - temperature).clip(lower=0.0), "cdd": (temperature - base).clip(lower=0.0)}
    ).where(temperature.notna())


def enso_regime(oni: pd.Series, threshold: float = 0.5, min_run: int = 5) -> pd.Series:
    """El Nino (+1) / La Nina (-1) / neutral (0) from the Oceanic Nino Index, confirmed after ``min_run`` periods.

    A period is in an episode only once it and the ``min_run - 1`` periods before it all reach ``threshold`` (NOAA's
    five-season rule), so a regime is never assigned before it can be known. Align the result with
    :func:`align_release` (the ONI is published about a month after the season).

    Args:
        oni: Index values per period.
        threshold: Absolute ONI that counts (> 0).
        min_run: Consecutive periods required (>= 2).

    Returns:
        Int series of +1 / -1 / 0 (0 while a run is not confirmed or the index is missing).
    """
    if not threshold > 0 or min_run < _MIN_ENSO_RUN:
        raise ConfigError(f"threshold must be > 0 and min_run >= {_MIN_ENSO_RUN}; got {threshold}, {min_run}")
    warm = (oni >= threshold).astype(float).rolling(min_run).min().fillna(0.0)
    cold = (oni <= -threshold).astype(float).rolling(min_run).min().fillna(0.0)
    return (warm - cold).astype(int).rename("enso")

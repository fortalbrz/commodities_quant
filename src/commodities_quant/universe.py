"""A survivorship-aware universe: which roots were tradable on each date.

A universe built from the roots that exist today leaves out the contracts that were delisted or stopped trading, so
the past looks better than it was. A **universe table** has one row per listing spell of a root: ``root``, ``listed``
(empty: before the data starts), ``delisted`` (empty: still listed) and an optional ``reason``. A root that was
relisted has two rows. The universe is a *mask* on positions: delisted roots keep their price history.

Nothing is discovered automatically: the caller brings the table. A root is tradable from ``listed`` plus ``lag``
sessions (so a listing is not anticipated) and stops being tradable on its ``delisted`` day.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError

logger = logging.getLogger(__name__)

#: Columns of a universe table (``reason`` is optional).
UNIVERSE_COLUMNS = ("root", "listed", "delisted")


def load_universe(source: str | Path | pd.DataFrame, columns: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Read a universe table (CSV path or frame): ``root``, ``listed``, ``delisted``, ``reason``.

    Args:
        source: CSV path or frame, one row per listing spell.
        columns: Our column name -> the file's column name, for the names that differ.

    Returns:
        Frame sorted by root and listing date; roots upper-cased. Rows without a root, or whose ``delisted`` is on or
        before ``listed`` (an empty spell), are dropped with a log line.

    Raises:
        ConfigError: If the file does not exist or ``root``, ``listed`` or ``delisted`` is missing.
    """
    if isinstance(source, str | Path) and not Path(source).is_file():
        raise ConfigError(f"no such universe file: {source}")
    frame = pd.read_csv(source) if isinstance(source, str | Path) else source.copy()
    names = {c: (columns or {}).get(c, c) for c in (*UNIVERSE_COLUMNS, "reason")}
    missing = [names[c] for c in UNIVERSE_COLUMNS if names[c] not in frame.columns]
    if missing:
        raise ConfigError(f"universe table lacks column(s): {', '.join(missing)}")
    reason = frame[names["reason"]].fillna("").astype(str) if names["reason"] in frame.columns else ""
    table = pd.DataFrame(
        {
            "root": frame[names["root"]].astype("string").str.strip().str.upper(),
            "listed": pd.to_datetime(frame[names["listed"]], errors="coerce"),
            "delisted": pd.to_datetime(frame[names["delisted"]], errors="coerce"),
            "reason": reason,
        }
    )
    empty = table["delisted"].notna() & table["listed"].notna() & (table["delisted"] <= table["listed"])
    bad = table["root"].isna() | table["root"].eq("") | empty
    if bad.any():
        logger.warning("load_universe: %d row(s) without a root or with an empty spell dropped", int(bad.sum()))
    out = table[~bad].astype({"root": str}).sort_values(["root", "listed"], kind="stable")
    return out.reset_index(drop=True)


def _need_lag(lag: int) -> None:
    if lag < 0:
        raise ConfigError(f"lag must be >= 0, got {lag}")


def membership(universe: pd.DataFrame, index: pd.DatetimeIndex, lag: int = 1) -> pd.DataFrame:
    """Date x root booleans: whether the root is tradable on each date of ``index``.

    A spell is tradable from its listing date plus ``lag`` sessions of ``index`` (no lag when it was listed before the
    index starts) up to, but not including, its delisting date.

    Args:
        universe: Table from :func:`load_universe`.
        index: Dates (sorted, timezone-naive).
        lag: Sessions between a listing and the first tradable day (>= 0).

    Returns:
        Frame with one column per root of the universe, sorted by name.

    Raises:
        ConfigError: If ``lag < 0`` or ``index`` is not a sorted, timezone-naive DatetimeIndex.
    """
    _need_lag(lag)
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None or not idx.is_monotonic_increasing:
        raise ConfigError("index must be a sorted, timezone-naive DatetimeIndex")
    roots = sorted(universe["root"].unique())
    mask = np.zeros((len(idx), len(roots)), dtype=bool)
    col = {r: i for i, r in enumerate(roots)}
    for root, listed, delisted in zip(universe["root"], universe["listed"], universe["delisted"], strict=True):
        start = 0 if pd.isna(listed) or (len(idx) and listed < idx[0]) else int(idx.searchsorted(listed, "left")) + lag
        end = len(idx) if pd.isna(delisted) else int(idx.searchsorted(delisted, "left"))
        if start < end:
            mask[start:end, col[root]] = True
    return pd.DataFrame(mask, index=idx, columns=roots)


def members(universe: pd.DataFrame, when: str | pd.Timestamp, lag: int = 0) -> list[str]:
    """Roots tradable on ``when`` (a listing plus ``lag`` calendar days; the delisting day is already out)."""
    _need_lag(lag)
    day = pd.Timestamp(when)
    started = universe["listed"].isna() | (universe["listed"] + pd.Timedelta(days=lag) <= day)
    open_ = universe["delisted"].isna() | (universe["delisted"] > day)
    return sorted(universe.loc[started & open_, "root"].unique())


def survivors(universe: pd.DataFrame, when: str | pd.Timestamp) -> list[str]:
    """Roots still listed on ``when``: the universe a survivor-only study would use."""
    return members(universe, when)


def apply_membership(weights: pd.DataFrame, member: pd.DataFrame) -> pd.DataFrame:
    """Zero the positions of roots that are not tradable on a date (a root outside the universe is always 0).

    Args:
        weights: Date x root positions.
        member: Output of :func:`membership`.

    Returns:
        Frame shaped like ``weights``.
    """
    ok = member.reindex(index=weights.index, columns=weights.columns, fill_value=False)
    return weights.where(ok, 0.0)


@dataclass(frozen=True)
class SurvivorshipBias:
    """Equal-weight returns of the point-in-time universe against the survivors only.

    Attributes:
        table: By calendar year: ``pit`` (members on each day), ``survivor`` (only roots still listed at the end),
            ``bias`` = survivor - pit, all as the year's sum of the daily mean return.
        mean_bias: Mean of the yearly ``bias`` (NaN without survivors or data).
        note: What is missing, else empty.
    """

    table: pd.DataFrame
    mean_bias: float
    note: str = ""


def _daily_mean(returns: pd.DataFrame, member: pd.DataFrame) -> pd.Series:
    """Equal-weight daily return of the members (NaN on a day with no member that has a return)."""
    r = returns.where(member.reindex_like(returns).fillna(False).astype(bool))
    return r.mean(axis=1, skipna=True)


def survivorship_bias(returns: pd.DataFrame, universe: pd.DataFrame, lag: int = 1) -> SurvivorshipBias:
    """How much a survivors-only study overstates the equal-weight return of the roots that were tradable.

    Args:
        returns: Date x root daily returns (NaN where a root has no price); roots outside the universe are ignored.
        universe: Table from :func:`load_universe`.
        lag: Sessions between a listing and the first tradable day (>= 0).

    Returns:
        :class:`SurvivorshipBias`; with no survivor at the end of ``returns`` the survivor series and the bias are
        NaN with a note and a warning.
    """
    cols = [c for c in returns.columns if c in set(universe["root"])]
    r = returns[cols]
    member = membership(universe, pd.DatetimeIndex(r.index), lag)
    pit = _daily_mean(r, member)
    alive = set(survivors(universe, r.index.max())) if len(r) else set()
    keep = [c for c in member.columns if c in alive]
    note = ""
    if keep:
        survivor = _daily_mean(r, member[keep])
    else:
        survivor = pd.Series(math.nan, index=r.index)
        note = "no survivor at the end of the returns"
        logger.warning("survivorship_bias: %s", note)
    year = pd.DatetimeIndex(r.index).year
    table = pd.DataFrame(
        {"pit": pit.groupby(year).sum(min_count=1), "survivor": survivor.groupby(year).sum(min_count=1)}
    )
    table["bias"] = table["survivor"] - table["pit"]
    mean = float(table["bias"].mean()) if table["bias"].notna().any() else math.nan
    return SurvivorshipBias(table, mean, note)

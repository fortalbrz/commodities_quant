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
from commodities_quant.vintages import parse_dates, read_table

logger = logging.getLogger(__name__)

#: Columns of a universe table (``reason`` is optional).
UNIVERSE_COLUMNS = ("root", "listed", "delisted")
#: Sessions a year, to state the survivorship bias per year.
SESSIONS_PER_YEAR = 252


def load_universe(source: str | Path | pd.DataFrame, columns: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Read a universe table (CSV path or frame): ``root``, ``listed``, ``delisted``, ``reason``.

    Args:
        source: CSV path or frame, one row per listing spell.
        columns: Our column name -> the file's column name, for the names that differ.

    Returns:
        Frame sorted by root and listing date; roots upper-cased. Rows without a root, or whose ``delisted`` is on or
        before ``listed`` (an empty spell), or with a date that is given but cannot be read, are dropped with a log
        line (never read as "always listed" or "still listed").

    Raises:
        ConfigError: If the file does not exist or is empty, or ``root``, ``listed`` or ``delisted`` is missing.
    """
    frame = read_table(source, "universe")
    names = {c: (columns or {}).get(c, c) for c in (*UNIVERSE_COLUMNS, "reason")}
    missing = [names[c] for c in UNIVERSE_COLUMNS if names[c] not in frame.columns]
    if missing:
        raise ConfigError(f"universe table lacks column(s): {', '.join(missing)}")
    reason = frame[names["reason"]].fillna("").astype(str) if names["reason"] in frame.columns else ""
    table = pd.DataFrame(
        {
            "root": frame[names["root"]].astype("string").str.strip().str.upper(),
            "listed": parse_dates(frame[names["listed"]]),
            "delisted": parse_dates(frame[names["delisted"]]),
            "reason": reason,
        }
    )
    unparsable = pd.Series(False, index=table.index)
    for col in ("listed", "delisted"):  # a given but unreadable date must not become "always listed" / "still listed"
        given = frame[names[col]].astype("string").str.strip().ne("").fillna(False)
        unparsable |= given & table[col].isna()
    if unparsable.any():
        logger.warning("load_universe: %d row(s) with an unparsable date dropped", int(unparsable.sum()))
    empty = table["delisted"].notna() & table["listed"].notna() & (table["delisted"] <= table["listed"])
    bad = table["root"].isna() | table["root"].eq("") | empty | unparsable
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
    """Roots tradable on ``when``: listed ``lag`` business days earlier (no holidays); the delisting day is out.

    :func:`membership` counts the sessions of a real index and is the exact one; this is the date query.
    """
    _need_lag(lag)
    day = pd.Timestamp(when)
    first = universe["listed"] + pd.offsets.BDay(0) + pd.offsets.BDay(lag)  # a weekend listing counts from Monday
    started = universe["listed"].isna() | (first <= day)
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
        mean_bias: ``bias`` per session, times 252: a partial first or last year weighs by its sessions (NaN without
            survivors or data).
        note: What is missing, else empty.
    """

    table: pd.DataFrame
    mean_bias: float
    note: str = ""


def _daily_mean(returns: pd.DataFrame, member: pd.DataFrame) -> pd.Series:
    """Equal-weight daily return of a position held from the close before: the members of the previous session.

    A root delisted on day D was held at the close of D-1, so it earns D's return (the crash on the last day counts);
    a root first tradable on L earns from L+1. NaN on a day with no member that has a return.
    """
    held = member.reindex(index=returns.index, columns=returns.columns, fill_value=False).astype(bool)
    prev = held.shift(1, fill_value=False)
    if len(held):
        prev.iloc[0] = held.iloc[0]  # no earlier session is known: those already listed were held
    return returns.where(prev).mean(axis=1, skipna=True)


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
    known = set(universe["root"])
    named = returns.rename(columns=lambda c: str(c).strip().upper())
    cols = [c for c in named.columns if c in known]
    ignored = [str(c) for c in returns.columns if str(c).strip().upper() not in known]
    if ignored:
        logger.warning("survivorship_bias: %s not in the universe, ignored", ", ".join(ignored))
    r = named[cols]
    if not cols:
        note = f"{', '.join(ignored) or 'no root'} not in the universe: nothing to measure"
        return SurvivorshipBias(pd.DataFrame(columns=["pit", "survivor", "bias"], dtype=float), math.nan, note)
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
    measured = table["bias"].notna()
    sessions = int(pit.groupby(year).count()[measured].sum())
    mean = SESSIONS_PER_YEAR * float(table.loc[measured, "bias"].sum()) / sessions if sessions else math.nan
    return SurvivorshipBias(table, mean, note)

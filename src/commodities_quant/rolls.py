"""Roll schedule: which contract a continuous position holds on each date.

Holding convention: the position over ``(t, t+1]`` is :func:`held_contract` ``(spec, t)``. A contract is held until
the close of its roll date (:meth:`ContractSpec.roll_date`); from that close on, the next contract of the roll cycle
(:attr:`ContractSpec.roll_cycle`) is held. Roll dates come from the calendar and the metadata only, never from prices,
so the schedule carries no look-ahead.
"""

from __future__ import annotations

import bisect
import datetime as dt
from collections.abc import Sequence

import pandas as pd

from commodities_quant.contracts import ContractSpec
from commodities_quant.errors import ContractError

#: Deepest roll-cycle position served (several years of contracts for any listing); deeper is a ``ContractError``.
MAX_DEPTH = 36


def _check_depth(depth: int) -> None:
    if not 1 <= depth <= MAX_DEPTH:
        raise ContractError(f"depth must be in 1..{MAX_DEPTH} (1 = front of the roll cycle), got {depth}")


def _as_date(day: dt.date) -> dt.date:
    """A plain date (``pd.Timestamp`` and ``datetime`` are ``date`` subclasses but do not compare with dates)."""
    return day.date() if isinstance(day, dt.datetime) else day


def _years_ahead(spec: ContractSpec, depth: int) -> int:
    """Contract years to generate past the last day: depth beyond one cycle, plus the longest roll lead (in years)."""
    lead = max((spec.maturity(c) - spec.roll_date(c)).days for c in (spec.code(2030, m) for m in spec.roll_cycle))
    return 2 + depth // max(len(spec.roll_cycle), 1) + lead // 365


def _cycle(spec: ContractSpec, first_year: int, last_year: int) -> tuple[list[dt.date], list[str]]:
    """Roll dates and codes of every cycle contract between two years, ordered by roll date.

    Args:
        spec: The product.
        first_year: First contract year (inclusive).
        last_year: Last contract year (inclusive).

    Returns:
        ``(roll_dates, codes)``.
    """
    codes = sorted(
        (spec.code(y, m) for y in range(first_year, last_year + 1) for m in spec.roll_cycle),
        key=spec.maturity,
    )
    return [spec.roll_date(c) for c in codes], codes


def held_contracts(spec: ContractSpec, days: Sequence[dt.date], depth: int = 1) -> list[str]:
    """Vectorised :func:`held_contract` over many days (one cycle computation).

    Args:
        spec: The product.
        days: Dates, any order.
        depth: 1 = front of the roll cycle, 2 = the next cycle contract, ... (``ContractError`` if < 1).

    Returns:
        The held contract per day, in the order of ``days``.
    """
    _check_depth(depth)
    if not days:
        return []
    days = [_as_date(d) for d in days]
    rolls, codes = _cycle(spec, min(days).year - 1, max(days).year + _years_ahead(spec, depth))
    return [codes[bisect.bisect_right(rolls, day) + depth - 1] for day in days]


def held_contract(spec: ContractSpec, day: dt.date, depth: int = 1) -> str:
    """Contract a continuous position of ``spec`` holds after the close of ``day``.

    Args:
        spec: The product.
        day: Calendar date.
        depth: 1 = front of the roll cycle (first cycle contract whose roll date is after ``day``), 2 = the next one
            (``ContractError`` if < 1).

    Returns:
        The contract code.
    """
    _check_depth(depth)
    return held_contracts(spec, [day], depth)[0]


def roll_schedule(spec: ContractSpec, start: dt.date, end: dt.date, depth: int = 1) -> pd.DataFrame:
    """Contracts held at ``depth`` between two dates, with the interval each is held.

    Args:
        spec: The product.
        start: First date of interest.
        end: Last date of interest.
        depth: Cycle depth, as in :func:`held_contract` (``ContractError`` if < 1).

    Returns:
        Frame ``contract``, ``start`` (first day held: the calendar day after the previous front roll), ``roll_date``
        (the front contract's roll date, at whose close this contract is left), one row per holding interval that
        intersects ``[start, end]``.
    """
    _check_depth(depth)
    start, end = _as_date(start), _as_date(end)
    ahead = _years_ahead(spec, depth)
    rolls, codes = _cycle(spec, start.year - 2, end.year + ahead)
    rows = []
    for i in range(1, len(rolls)):
        first, last = rolls[i - 1] + dt.timedelta(days=1), rolls[i]
        if last >= start and first <= end and i + depth - 1 < len(codes):
            rows.append({"contract": codes[i + depth - 1], "start": first, "roll_date": last})
    return pd.DataFrame(rows, columns=["contract", "start", "roll_date"])

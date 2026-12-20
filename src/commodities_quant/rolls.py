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


def _check_depth(depth: int) -> None:
    if depth < 1:
        raise ContractError(f"depth must be >= 1 (1 = front of the roll cycle), got {depth}")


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
        depth: 1 = front of the roll cycle, 2 = the next cycle contract, ...

    Returns:
        The held contract per day, in the order of ``days``.

    Raises:
        ContractError: If ``depth < 1``.
    """
    _check_depth(depth)
    if not days:
        return []
    years_ahead = 2 + depth // max(len(spec.roll_cycle), 1)
    rolls, codes = _cycle(spec, min(days).year - 1, max(days).year + years_ahead)
    return [codes[bisect.bisect_right(rolls, day) + depth - 1] for day in days]


def held_contract(spec: ContractSpec, day: dt.date, depth: int = 1) -> str:
    """Contract a continuous position of ``spec`` holds after the close of ``day``.

    Args:
        spec: The product.
        day: Calendar date.
        depth: 1 = front of the roll cycle (first cycle contract whose roll date is after ``day``), 2 = the next one.

    Returns:
        The contract code.

    Raises:
        ContractError: If ``depth < 1``.
    """
    _check_depth(depth)
    return held_contracts(spec, [day], depth)[0]


def roll_schedule(spec: ContractSpec, start: dt.date, end: dt.date, depth: int = 1) -> pd.DataFrame:
    """Contracts held at ``depth`` between two dates, with the interval each is held.

    Args:
        spec: The product.
        start: First date of interest.
        end: Last date of interest.
        depth: Cycle depth, as in :func:`held_contract`.

    Returns:
        Frame ``contract``, ``start`` (first day held: the calendar day after the previous front roll), ``roll_date``
        (the front contract's roll date, at whose close this contract is left), one row per holding interval that
        intersects ``[start, end]``.

    Raises:
        ContractError: If ``depth < 1``.
    """
    _check_depth(depth)
    years_ahead = 2 + depth // max(len(spec.roll_cycle), 1)
    rolls, codes = _cycle(spec, start.year - 2, end.year + years_ahead)
    rows = []
    for i in range(1, len(rolls)):
        first, last = rolls[i - 1] + dt.timedelta(days=1), rolls[i]
        if last >= start and first <= end and i + depth - 1 < len(codes):
            rows.append({"contract": codes[i + depth - 1], "start": first, "roll_date": last})
    return pd.DataFrame(rows, columns=["contract", "start", "roll_date"])

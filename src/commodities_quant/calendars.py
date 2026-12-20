"""Named exchange holiday calendars: ``us``, ``b3`` and ``weekdays``.

Instruments refer to a calendar by name (``calendar = "us"`` in ``instruments.toml``); :data:`CALENDARS` maps the name
to a session predicate. Calendars are pure and cached per year.
"""

from __future__ import annotations

import datetime as dt
import functools
from types import MappingProxyType
from typing import TYPE_CHECKING

from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

_SATURDAY = 5


class UsExchangeHolidayCalendar(AbstractHolidayCalendar):
    """Full-day closures of the CME (CBOT) grain markets, used for every US exchange.

    US federal holidays WITHOUT Columbus Day and Veterans Day, plus Good Friday. New Year's Day only moves forward
    (a Saturday Jan 1 does not close the preceding Friday); the other fixed dates use the nearest weekday.
    Verified against CBOT soybean data; for NYMEX, COMEX and ICE US it is an approximation (same full-day closures,
    no early closes, no unscheduled closures).
    """

    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-06-19", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
    ]


def is_weekday(day: dt.date) -> bool:
    """Whether ``day`` is Monday to Friday (the ``weekdays`` calendar: no holidays).

    Args:
        day: Calendar date.

    Returns:
        True on weekdays.
    """
    return day.weekday() < _SATURDAY


@functools.cache
def us_holidays(year: int) -> frozenset[dt.date]:
    """Weekdays without a US exchange session in ``year``.

    Args:
        year: Calendar year.

    Returns:
        Holidays of :class:`UsExchangeHolidayCalendar` in that year.
    """
    days = UsExchangeHolidayCalendar().holidays(dt.datetime(year, 1, 1), dt.datetime(year, 12, 31))
    return frozenset(d.date() for d in days)


def is_us_session(day: dt.date) -> bool:
    """Whether US exchanges (calendar ``us``) hold a session on ``day``.

    Args:
        day: Calendar date.

    Returns:
        True on weekdays that are not US exchange holidays.
    """
    return is_weekday(day) and day not in us_holidays(day.year)


def easter(year: int) -> dt.date:
    """Gregorian Easter Sunday (anonymous Meeus/Jones/Butcher algorithm).

    Args:
        year: Calendar year.

    Returns:
        Easter Sunday.
    """
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    g = (b - (b + 8) // 25 + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    el = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * el) // 451
    month, day = divmod(h + el - 7 * m + 114, 31)
    return dt.date(year, month, day + 1)


@functools.cache
def b3_holidays(year: int) -> frozenset[dt.date]:
    """Days without a B3 trading session in ``year`` (weekends excluded).

    Args:
        year: Calendar year.

    Returns:
        National holidays, Carnival, Good Friday, Corpus Christi, Black Awareness Day (from 2024), and the
        no-session days Dec 24 and Dec 31.
    """
    easter_day = easter(year)
    days = {
        dt.date(year, 1, 1),
        dt.date(year, 4, 21),
        dt.date(year, 5, 1),
        dt.date(year, 9, 7),
        dt.date(year, 10, 12),
        dt.date(year, 11, 2),
        dt.date(year, 11, 15),
        dt.date(year, 12, 24),
        dt.date(year, 12, 25),
        dt.date(year, 12, 31),
        easter_day - dt.timedelta(days=48),  # Carnival Monday
        easter_day - dt.timedelta(days=47),  # Carnival Tuesday
        easter_day - dt.timedelta(days=2),  # Good Friday
        easter_day + dt.timedelta(days=60),  # Corpus Christi
    }
    if year >= 2024:
        days.add(dt.date(year, 11, 20))
    return frozenset(days)


def is_b3_session(day: dt.date) -> bool:
    """Whether B3 holds a trading session on ``day``.

    Args:
        day: Calendar date.

    Returns:
        True on weekdays that are not B3 holidays.
    """
    return is_weekday(day) and day not in b3_holidays(day.year)


#: Calendar name (as used in ``instruments.toml``) -> session predicate.
CALENDARS: Mapping[str, Callable[[dt.date], bool]] = MappingProxyType(
    {"us": is_us_session, "b3": is_b3_session, "weekdays": is_weekday},
)

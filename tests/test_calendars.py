"""Tests for the named exchange holiday calendars."""

import datetime as dt

import pytest

from commodities_quant.calendars import (
    CALENDARS,
    b3_holidays,
    easter,
    is_b3_session,
    is_us_session,
    is_weekday,
    us_holidays,
)

D = dt.date


@pytest.mark.parametrize(
    "day",
    [
        "2025-07-04",  # Independence Day
        "2025-09-01",  # Labor Day
        "2025-11-27",  # Thanksgiving
        "2026-01-19",  # MLK
        "2026-05-25",  # Memorial Day
        "2026-06-19",  # Juneteenth
        "2026-07-03",  # Independence Day observed (Jul 4 is a Saturday)
        "2026-11-26",  # Thanksgiving
        "2026-04-03",  # Good Friday
        "2026-02-16",  # Presidents Day
        "2026-01-01",
        "2026-12-25",
        "2026-12-05",  # Saturday
    ],
)
def test_us_holidays_are_not_sessions(day):
    assert not is_us_session(D.fromisoformat(day))


@pytest.mark.parametrize(
    "day",
    [
        "2025-10-13",  # Columbus Day: grains trade
        "2025-11-11",  # Veterans Day: grains trade
        "2026-11-27",  # day after Thanksgiving
        "2021-12-31",  # New Year 2022 fell on a Saturday: no Friday closure
        "2025-01-09",  # Carter day of mourning: real ZS closes exist
        "2026-12-08",
    ],
)
def test_us_sessions(day):
    assert is_us_session(D.fromisoformat(day))


def test_us_holidays_is_a_frozenset():
    assert D(2026, 4, 3) in us_holidays(2026)
    assert isinstance(us_holidays(2026), frozenset)


@pytest.mark.parametrize(
    ("year", "expected"),
    [(2024, D(2024, 3, 31)), (2025, D(2025, 4, 20)), (2026, D(2026, 4, 5)), (2027, D(2027, 3, 28))],
)
def test_easter(year, expected):
    assert easter(year) == expected


def test_b3_holidays_include_movable_and_closed_days():
    h = b3_holidays(2026)
    assert D(2026, 2, 16) in h  # Carnival Monday
    assert D(2026, 2, 17) in h  # Carnival Tuesday
    assert D(2026, 4, 3) in h  # Good Friday
    assert D(2026, 6, 4) in h  # Corpus Christi
    assert D(2026, 12, 24) in h
    assert D(2026, 12, 31) in h
    assert D(2026, 11, 20) in h  # Black Awareness Day (from 2024)
    assert D(2023, 11, 20) not in b3_holidays(2023)


def test_b3_sessions():
    assert not is_b3_session(D(2026, 2, 16))
    assert not is_b3_session(D(2026, 12, 5))
    assert is_b3_session(D(2026, 12, 4))


def test_weekdays_calendar_has_no_holidays():
    assert is_weekday(D(2026, 12, 25))
    assert not is_weekday(D(2026, 12, 26))


def test_calendars_registry_is_read_only():
    assert set(CALENDARS) == {"us", "b3", "weekdays"}
    assert CALENDARS["b3"] is is_b3_session
    with pytest.raises(TypeError):
        CALENDARS["xx"] = is_weekday  # type: ignore[index]

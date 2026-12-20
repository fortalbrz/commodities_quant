"""Held contract and roll schedule."""

from __future__ import annotations

import dataclasses
import datetime as dt
import itertools
from typing import cast

import pandas as pd
import pytest

from commodities_quant import ContractError
from commodities_quant.contracts import RollRule
from commodities_quant.rolls import held_contract, held_contracts, roll_schedule

D = dt.date


def test_held_across_roll(instruments) -> None:
    zs = instruments["ZS"]
    assert zs.roll_date("ZSN27") == D(2027, 6, 24)
    assert held_contract(zs, D(2027, 6, 23)) == "ZSN27"
    assert held_contract(zs, D(2027, 6, 24)) == "ZSQ27"  # the new contract is held from the roll date's close
    assert held_contract(zs, D(2027, 6, 25)) == "ZSQ27"


def test_depth_two(instruments) -> None:
    zs = instruments["ZS"]
    assert held_contract(zs, D(2027, 6, 23), depth=2) == "ZSQ27"
    assert held_contract(zs, D(2027, 6, 24), depth=2) == "ZSU27"


def test_roll_months_subset(instruments) -> None:
    zs = dataclasses.replace(instruments["ZS"], roll_months=(7, 11))
    assert held_contract(zs, D(2027, 6, 23)) == "ZSN27"
    assert held_contract(zs, D(2027, 7, 1)) == "ZSX27"
    assert held_contract(zs, D(2027, 7, 1), depth=2) == "ZSN28"


def test_year_boundary(instruments) -> None:
    zc = instruments["ZC"]
    assert zc.roll_date("ZCZ26") == D(2026, 11, 23)  # 30, 27, (26 Thanksgiving), 25, 24, 23
    assert held_contract(zc, D(2026, 11, 20)) == "ZCZ26"
    assert held_contract(zc, D(2026, 11, 24)) == "ZCH27"


def test_cl_previous_month_expiry(instruments) -> None:
    cl = instruments["CL"]
    assert cl.roll_date("CLF27") == D(2026, 12, 14)  # five sessions before 2026-12-21
    assert held_contract(cl, D(2026, 12, 14)) == "CLG27"
    assert held_contract(cl, D(2027, 1, 11)) == "CLG27"
    assert held_contract(cl, D(2027, 1, 12)) == "CLH27"


def test_depth_must_be_positive(instruments) -> None:
    with pytest.raises(ContractError, match="depth"):
        held_contract(instruments["ZS"], D(2027, 1, 4), depth=0)
    with pytest.raises(ContractError, match="depth"):
        roll_schedule(instruments["ZS"], D(2027, 1, 4), D(2027, 2, 4), depth=-1)


def test_held_contracts_matches_scalar(instruments) -> None:
    zs = instruments["ZS"]
    days = [ts.date() for ts in pd.bdate_range("2026-11-01", "2027-12-31")]
    for depth in (1, 3):
        assert held_contracts(zs, days, depth) == [held_contract(zs, d, depth) for d in days]
    assert held_contracts(zs, [], 1) == []


def _rows(sched: pd.DataFrame) -> list[tuple[str, dt.date, dt.date]]:
    return [
        (str(c), cast("dt.date", s), cast("dt.date", r))
        for c, s, r in zip(sched["contract"], sched["start"], sched["roll_date"], strict=True)
    ]


def test_schedule_contiguous(instruments) -> None:
    zs = instruments["ZS"]
    sched = roll_schedule(zs, D(2027, 1, 1), D(2027, 12, 31))
    assert list(sched.columns) == ["contract", "start", "roll_date"]
    # ZSF27 rolls before Christmas 2026, so 2027 opens on ZSH27; ZSF28 rolls in December 2027, so it closes on ZSH28
    assert list(sched["contract"]) == ["ZSH27", "ZSK27", "ZSN27", "ZSQ27", "ZSU27", "ZSX27", "ZSF28", "ZSH28"]
    rows = _rows(sched)
    for (_, _, prev_roll), (_, start, _) in itertools.pairwise(rows):
        assert start == prev_roll + dt.timedelta(days=1)
    assert rows[0][1] <= D(2027, 1, 1) <= rows[0][2]
    assert rows[-1][1] <= D(2027, 12, 31) <= rows[-1][2]
    for contract, start, roll in rows:
        assert held_contract(zs, start) == contract
        assert held_contract(zs, roll - dt.timedelta(days=1)) == contract


def test_schedule_depth_two(instruments) -> None:
    zs = instruments["ZS"]
    front = roll_schedule(zs, D(2027, 1, 1), D(2027, 6, 30))
    second = roll_schedule(zs, D(2027, 1, 1), D(2027, 6, 30), depth=2)
    assert list(second["roll_date"]) == list(front["roll_date"])
    assert list(second["contract"]) == ["ZSK27", "ZSN27", "ZSQ27", "ZSU27"]


def test_timestamps_and_datetimes_are_dates(instruments) -> None:  # final review: Timestamp is a date subclass
    zs = instruments["ZS"]
    for day in (pd.Timestamp("2027-06-24"), dt.datetime(2027, 6, 24, 18, 30)):
        assert held_contract(zs, day) == "ZSQ27"
        assert held_contracts(zs, [day, D(2027, 6, 23)]) == ["ZSQ27", "ZSN27"]
    assert list(roll_schedule(zs, pd.Timestamp("2027-06-01"), pd.Timestamp("2027-06-30"))["contract"]) == [
        "ZSN27",
        "ZSQ27",
    ]


def test_long_lead_roll_has_enough_contracts(instruments) -> None:  # final review: before_expiry ~ a year or more
    for lead in (600, 1000):  # sessions: the held contract expires years after the day
        zs = dataclasses.replace(instruments["ZS"], roll=RollRule(before_expiry=lead))
        for day in (D(2027, 1, 4), D(2027, 12, 31)):
            for depth in (1, 2, 9):
                code = held_contract(zs, day, depth)
                assert zs.roll_date(code) > day
        sched = roll_schedule(zs, D(2027, 1, 1), D(2027, 12, 31), depth=3)
        assert sched.iloc[0]["start"] <= D(2027, 1, 1)
        assert sched.iloc[-1]["roll_date"] >= D(2027, 12, 31)


def test_depth_beyond_max_is_a_contract_error() -> None:
    # final review M5: an unbounded depth grew the contract list without limit (and wrapped two-digit years)
    from commodities_quant.errors import ContractError
    from commodities_quant.instruments import load_instruments
    from commodities_quant.rolls import MAX_DEPTH, held_contract, held_contracts, roll_schedule

    spec = load_instruments()["ZS"]
    day = dt.date(2026, 12, 8)
    assert held_contract(spec, day, MAX_DEPTH)
    for call in (
        lambda: held_contract(spec, day, MAX_DEPTH + 1),
        lambda: held_contracts(spec, [day], 10**20),
        lambda: roll_schedule(spec, day, day, MAX_DEPTH + 1),
    ):
        with pytest.raises(ContractError, match="depth"):
            call()

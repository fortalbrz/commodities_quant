"""Annualised roll yield between two contracts of the roll cycle."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ContractError
from commodities_quant.carry import CARRY_COLUMNS, roll_yield
from tests.helpers import make_spec
from tests.test_continuous import _long_history, history

ZS = make_spec()  # ZSF27 (expiry 2027-01-14) rolls on 2027-01-07
DAY = pd.Timestamp("2027-01-04")


def _days(a: str, b: str) -> int:
    return (ZS.maturity(b) - ZS.maturity(a)).days


def test_backwardation_positive() -> None:
    out = roll_yield(history({"ZSF27": {DAY: 110.0}, "ZSH27": {DAY: 100.0}}), ZS)
    assert list(out.columns) == list(CARRY_COLUMNS)
    r = out.iloc[0]
    assert (r["near"], r["far"]) == ("ZSF27", "ZSH27")
    assert r["days"] == _days("ZSF27", "ZSH27")
    assert r["roll_yield"] == pytest.approx(math.log(1.1) * 365.25 / _days("ZSF27", "ZSH27"))


def test_contango_negative() -> None:
    out = roll_yield(history({"ZSF27": {DAY: 100.0}, "ZSH27": {DAY: 105.0}}), ZS)
    assert out["roll_yield"].iloc[0] < 0


def test_far_two_positions_out() -> None:
    out = roll_yield(history({"ZSF27": {DAY: 100.0}, "ZSK27": {DAY: 95.0}}), ZS, near=1, far=3)
    assert (out["near"].iloc[0], out["far"].iloc[0]) == ("ZSF27", "ZSK27")
    assert out["roll_yield"].iloc[0] == pytest.approx(math.log(100 / 95) * 365.25 / _days("ZSF27", "ZSK27"))


def test_missing_far_gives_nan_row(caplog) -> None:
    out = roll_yield(history({"ZSF27": {DAY: 100.0}, "ZSK27": {DAY: 95.0}}), ZS)
    assert len(out) == 1
    assert out["far"].iloc[0] == "ZSH27"
    assert pd.isna(out["far_price"].iloc[0])
    assert pd.isna(out["roll_yield"].iloc[0])
    assert "NaN" in caplog.text


def test_near_follows_roll_cycle() -> None:
    after_roll = pd.Timestamp("2027-01-08")  # ZSF27 still trades until 2027-01-14, but the position has rolled
    out = roll_yield(
        history({"ZSF27": {after_roll: 1.0}, "ZSH27": {after_roll: 100.0}, "ZSK27": {after_roll: 99.0}}), ZS
    )
    assert (out["near"].iloc[0], out["far"].iloc[0]) == ("ZSH27", "ZSK27")


def test_carry_ignores_backfilled_rows() -> None:  # Review Focus 3
    actual = history({"ZSF27": {DAY: 110.0}, "ZSH27": {DAY: 100.0}}).rename(columns={"last_price": "price"})
    actual = actual.assign(source="actual")
    fake = actual.assign(source="backfilled", price=1.0)
    out = roll_yield(pd.concat([fake, actual], ignore_index=True), ZS)
    assert out["near_price"].iloc[0] == 110.0


@pytest.mark.parametrize("cut", ["2026-09-15", "2027-01-07", "2027-06-24"])
def test_no_look_ahead_carry(cut) -> None:  # Review Focus 4
    base = _long_history()
    stamp = pd.Timestamp(cut)
    bumped = base.assign(last_price=np.where(base["base_date"] > stamp, base["last_price"] * 0.61, base["last_price"]))
    a, b = roll_yield(base, ZS), roll_yield(bumped, ZS)
    pd.testing.assert_frame_equal(a.loc[a["base_date"] <= stamp], b.loc[b["base_date"] <= stamp])


@pytest.mark.parametrize(("near", "far"), [(0, 2), (2, 2), (3, 1)])
def test_bad_near_far_raise(near, far) -> None:
    with pytest.raises(ContractError, match="near"):
        roll_yield(history({}), ZS, near=near, far=far)


def test_empty_input() -> None:
    out = roll_yield(None, ZS)
    assert out.empty
    assert list(out.columns) == list(CARRY_COLUMNS)


def test_timezone_aware_dates_are_accepted() -> None:  # final review, Important 1
    plain = history({"ZSF27": {DAY: 110.0}, "ZSH27": {DAY: 100.0}})
    aware = plain.assign(base_date=plain["base_date"].dt.tz_localize("America/Chicago"))
    pd.testing.assert_frame_equal(roll_yield(aware, ZS), roll_yield(plain, ZS))

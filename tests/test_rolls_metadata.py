"""Roll rules as instrument metadata (``roll``, ``roll_months``)."""

from __future__ import annotations

import datetime as dt

import pytest

from commodities_quant import ConfigError
from commodities_quant.contracts import DEFAULT_ROLL, ROLL_CHECK_YEARS, ExpiryRule, RollRule
from commodities_quant.instruments import load_instruments
from tests.helpers import make_spec

D = dt.date


def test_default_roll_is_five_sessions_before_expiry() -> None:
    spec = make_spec()
    assert spec.roll == DEFAULT_ROLL == RollRule(before_expiry=5)
    assert spec.maturity("ZSF27") == D(2027, 1, 14)
    assert spec.roll_date("ZSF27") == D(2027, 1, 7)  # 13, 12, 11, 8, 7


def test_starter_rolls_2027(instruments) -> None:
    assert instruments["ZS"].roll_date("ZSN27") == D(2027, 6, 24)  # fifth-last June session: 30 29 28 25 24
    assert instruments["KC"].roll_date("KCN27") == D(2027, 6, 16)  # nine before June 30, Juneteenth (Fri 18) closed
    assert instruments["SB"].roll_date("SBH27") == D(2027, 2, 19)  # five sessions before 2027-02-26
    assert instruments["CL"].maturity("CLG27") == D(2027, 1, 20)
    assert instruments["CL"].roll_date("CLG27") == D(2027, 1, 12)  # 19, (18 MLK), 15, 14, 13, 12


def test_roll_on_or_before_expiry_for_all_starters(instruments) -> None:
    for spec in instruments.values():
        for year in ROLL_CHECK_YEARS:
            for month in spec.roll_cycle:
                code = spec.code(year, month)
                roll = spec.roll_date(code)
                assert roll <= spec.maturity(code), code
                assert spec.is_session(roll), code


def test_roll_after_expiry_rejected() -> None:
    with pytest.raises(ConfigError, match="roll"):
        make_spec(roll=RollRule(rule=ExpiryRule("day_of_month", day=28)))


def test_roll_months_must_be_listed() -> None:
    with pytest.raises(ConfigError, match="roll_months"):
        make_spec(roll_months=(2,))


def test_roll_months_subset_cycle() -> None:
    assert make_spec(roll_months=(7, 11)).roll_cycle == (7, 11)
    assert make_spec().roll_cycle == (1, 3, 5, 7, 8, 9, 11)


@pytest.mark.parametrize(
    "roll",
    [
        {"rule": "business_days_before_month_end", "before_expiry": 3},
        {},
        {"before_expiry": -1},
        {"before_expiry": 2, "colour": "red"},
        {"before_expiry": "5"},
        "5",
    ],
)
def test_roll_table_validation(roll) -> None:
    with pytest.raises(ConfigError, match="roll"):
        load_instruments({"ZS": {"roll": roll}})


def test_roll_rule_object_validation() -> None:
    with pytest.raises(ConfigError):
        RollRule()
    with pytest.raises(ConfigError):
        RollRule(rule=ExpiryRule("day_of_month"), before_expiry=1)
    with pytest.raises(ConfigError):
        RollRule(before_expiry=-2)


def test_roll_keys_from_toml() -> None:
    specs = load_instruments(
        {
            "ZS": {
                "roll": {"rule": "business_days_before_month_end", "n": 2, "month_offset": -1},
                "roll_months": "NX",
            },
            "ZC": {"roll": {"before_expiry": 0}},
        }
    )
    zs = specs["ZS"]
    assert zs.roll == RollRule(rule=ExpiryRule("business_days_before_month_end", n=2, month_offset=-1))
    assert zs.roll_cycle == (7, 11)
    assert zs.roll_date("ZSN27") == D(2027, 6, 28)  # third-last June session: 30 29 28
    assert specs["ZC"].roll_date("ZCH27") == specs["ZC"].maturity("ZCH27")


def test_roll_months_invalid_text() -> None:
    with pytest.raises(ConfigError, match="roll_months"):
        load_instruments({"ZS": {"roll_months": "Q?"}})

"""Tests for contract codes, parametric expiry rules, ContractSpec and listing."""

from __future__ import annotations

import dataclasses
import datetime as dt
from typing import Any

import pytest

from commodities_quant import ConfigError, ContractError
from commodities_quant.contracts import (
    ContractId,
    ContractSpec,
    ExpiryRule,
    contract_code,
    expiry_date,
    listed_contracts,
    parse_code,
    parse_months,
    same_month_previous_year,
)

D = dt.date

ZS_RULE = ExpiryRule("business_days_before", day=15, n=1)
SJC_RULE = ExpiryRule("business_days_before", day=1, n=2)
SOY_RULE = ExpiryRule("day_of_month", day=16, month_offset=-1)


def _spec(**kw) -> ContractSpec:
    base: dict[str, Any] = {
        "root": "ZS",
        "name": "Soybeans",
        "exchange": "CBOT",
        "calendar": "us",
        "months": (1, 3, 5, 7, 8, 9, 11),
        "expiry_rule": ZS_RULE,
        "unit": "USc/bu",
        "currency": "USD",
        "symbols": {"yahoo": "{root}{month}{yy}.CBT"},
        "providers": ("yahoo",),
        "backfill": True,
        "position_prefix": "SB",
        "mirror": None,
    }
    base.update(kw)
    if isinstance(base["months"], str):
        base["months"] = parse_months(base["months"])
    return ContractSpec(**base)


# --- codes ---------------------------------------------------------------------------------------------------------


def test_contract_code_two_digit_year():
    assert contract_code("ZS", 2027, 1) == "ZSF27"
    assert contract_code("ZS", 2105, 11) == "ZSX05"
    assert contract_code("ZS", 27, 7) == "ZSN27"


def test_parse_code_roundtrip():
    cid = parse_code("zsn29 ")
    assert (cid.root, cid.year, cid.month) == ("ZS", 2029, 7)
    assert cid.code == "ZSN29"


def test_parse_code_roots_of_any_length():
    assert parse_code("KCH27") == ContractId("KC", 2027, 3)
    assert parse_code("SJCF27").root == "SJC"
    assert parse_code("CLF27").month == 1
    assert parse_code("CCMH27").root == "CCM"


@pytest.mark.parametrize("bad", ["", "ZSF2027", "ZSF2", "ZS27", "ZSA27", "F27", "ZSFXX", "Z-F27", "1ZSF27"])
def test_parse_code_errors(bad):
    with pytest.raises(ContractError):
        parse_code(bad)


def test_contract_error_is_a_value_error():
    with pytest.raises(ValueError, match="invalid contract code"):
        parse_code("nope")


def test_same_month_previous_year():
    assert same_month_previous_year("ZSN29") == "ZSN28"
    assert same_month_previous_year("ZSF00") == "ZSF99"
    assert same_month_previous_year("KCH27") == "KCH26"


# --- months --------------------------------------------------------------------------------------------------------


def test_parse_months():
    assert parse_months("FHKNQUX") == (1, 3, 5, 7, 8, 9, 11)
    assert parse_months("fghjkmnquvxz") == tuple(range(1, 13))


@pytest.mark.parametrize("bad", ["", "FHA", "HF", "FF", 7])
def test_parse_months_errors(bad):
    with pytest.raises(ConfigError):
        parse_months(bad)


# --- expiry rules --------------------------------------------------------------------------------------------------


def test_zs_rule():
    assert expiry_date(ZS_RULE, "us", 2027, 1) == D(2027, 1, 14)
    # 15th is a Saturday (2026-08-15): last business day before is Friday the 14th.
    assert expiry_date(ZS_RULE, "us", 2026, 8) == D(2026, 8, 14)


@pytest.mark.parametrize(
    ("year", "month", "expected"),
    [
        (2026, 1, D(2025, 12, 29)),  # Dec 31 has no B3 session
        (2027, 1, D(2026, 12, 29)),
        (2026, 3, D(2026, 2, 26)),
        (2026, 5, D(2026, 4, 29)),  # May 1 holiday
        (2026, 7, D(2026, 6, 29)),
        (2026, 8, D(2026, 7, 30)),
        (2026, 9, D(2026, 8, 28)),
        (2026, 11, D(2026, 10, 29)),
        (2025, 9, D(2025, 8, 28)),
        (2025, 11, D(2025, 10, 30)),
    ],
)
def test_sjc_rule_second_session_before_month(year, month, expected):
    assert expiry_date(SJC_RULE, "b3", year, month) == expected


@pytest.mark.parametrize(
    ("year", "month", "expected"),
    [
        (2026, 3, D(2026, 2, 18)),  # Feb 16-17 2026 Carnival: rolls to Wed (SOYH26 last listed 2026-02-18)
        (2026, 5, D(2026, 4, 16)),  # SOYK26 last listed 2026-04-16
        (2025, 11, D(2025, 10, 16)),
        (2026, 11, D(2026, 10, 16)),
        (2027, 3, D(2027, 2, 16)),
        (2027, 11, D(2027, 10, 18)),  # Oct 16 2027 is a Saturday -> Monday
        (2027, 1, D(2026, 12, 16)),  # offset crosses the year
    ],
)
def test_soy_rule_16th_of_previous_month_next_session(year, month, expected):
    assert expiry_date(SOY_RULE, "b3", year, month) == expected


def test_cl_style_rule_counts_four_when_25th_is_holiday():
    rule = ExpiryRule("business_days_before", day=25, n=3, month_offset=-1, n_if_holiday=4)
    assert expiry_date(rule, "us", 2026, 1) == D(2025, 12, 19)  # Dec 25 closed -> 4 sessions back
    assert expiry_date(rule, "us", 2026, 12) == D(2026, 11, 20)  # Nov 25 2026 is a Wednesday -> 3 sessions back


def test_month_end_rule():
    third_last = ExpiryRule("business_days_before_month_end", n=2)
    assert expiry_date(third_last, "us", 2026, 12) == D(2026, 12, 29)
    last_of_previous = ExpiryRule("business_days_before_month_end", n=0, month_offset=-1)
    assert expiry_date(last_of_previous, "us", 2027, 3) == D(2027, 2, 26)  # Feb 28 2027 is a Sunday


def test_unknown_calendar_raises():
    with pytest.raises(ConfigError, match="calendar"):
        expiry_date(ZS_RULE, "moon", 2027, 1)


def test_unknown_rule_kind_raises():
    with pytest.raises(ConfigError, match="rule"):
        ExpiryRule("third_friday")  # type: ignore[arg-type]


# --- ContractSpec --------------------------------------------------------------------------------------------------


def test_spec_expiry_and_maturity():
    spec = _spec()
    assert spec.expiry(2027, 1) == D(2027, 1, 14)
    assert spec.maturity("ZSF27") == D(2027, 1, 14)
    assert spec.code(2027, 3) == "ZSH27"
    assert spec.is_session(D(2026, 4, 3)) is False


def test_maturity_rejects_other_root():
    with pytest.raises(ContractError, match="ZC"):
        _spec().maturity("ZCH27")


def test_maturity_of_unlisted_month_follows_the_rule():
    assert _spec().maturity("ZSG27") == D(2027, 2, 12)  # rules are month-agnostic; listing only drives enumeration


def test_parse_symbol():
    spec = _spec(root="SJC", calendar="b3", expiry_rule=SJC_RULE, symbols={"b3": "{code}", "x": "S {month}{yyyy}"})
    assert spec.parse_symbol("b3", "SJCF27") == "SJCF27"
    assert spec.parse_symbol("b3", "SJCF27X") is None
    assert spec.parse_symbol("b3", "SOYF27") is None
    assert spec.parse_symbol("x", "S H2027") == "SJCH27"
    assert spec.parse_symbol("yahoo", "SJCF27") is None


@pytest.mark.parametrize(
    "template",
    ["{root}{mon}{yy}", "{root}.CBT", "{root}{month}", 7, "{root"],
)
def test_bad_symbol_templates_raise(template):
    with pytest.raises(ConfigError):
        _spec(symbols={"yahoo": template})


@pytest.mark.parametrize(
    "kw",
    [{"root": "zs"}, {"root": "1Z"}, {"calendar": "moon"}, {"months": ()}, {"months": (3, 1)}, {"months": (13,)}],
)
def test_invalid_spec_fields_raise(kw):
    with pytest.raises(ConfigError):
        _spec(**kw)


@pytest.mark.parametrize(
    "kw",
    [{"day": 0}, {"day": 32}, {"n": -1}, {"n": 0}, {"n_if_holiday": 0, "n": 3}, {"month_offset": 13}],
)
def test_invalid_rule_parameters_raise(kw):
    with pytest.raises(ConfigError):
        ExpiryRule("business_days_before", **{"day": 15, "n": 1, **kw})


def test_position_prefix_defaults_to_root():
    assert _spec(position_prefix="").position_prefix == "ZS"
    assert _spec().position_prefix == "SB"


def test_symbol_and_pattern_round_trip():
    spec = _spec(root="KC", months="HKNUZ", symbols={"yahoo": "{root}{month}{yy}.NYB"})
    assert spec.symbol("yahoo", "KCH27") == "KCH27.NYB"
    assert spec.symbol("b3", "KCH27") is None
    pattern = spec.symbol_pattern("yahoo")
    assert pattern is not None
    match = pattern.fullmatch("KCH27.NYB")
    assert match is not None
    assert (match["month"], match["yy"]) == ("H", "27")
    assert pattern.fullmatch("KCAH27.NYB") is None
    assert pattern.fullmatch("KCH27XNYB") is None  # the dot is literal
    assert spec.symbol_pattern("b3") is None


def test_symbol_template_fields():
    spec = _spec(symbols={"x": "{code}|{root}|{month}|{yy}|{yyyy}"})
    assert spec.symbol("x", "ZSF27") == "ZSF27|ZS|F|27|2027"
    pattern = spec.symbol_pattern("x")
    assert pattern is not None
    match = pattern.fullmatch("ZSF27|ZS|F|27|2027")
    assert match is not None
    assert match["yyyy"] == "2027"


def test_spec_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        _spec().root = "XX"  # type: ignore[misc]


# --- listing -------------------------------------------------------------------------------------------------------


def test_listed_contracts_on_2026_12_08():
    got = listed_contracts(D(2026, 12, 8), 9, _spec())
    assert got[:3] == ["ZSF27", "ZSH27", "ZSK27"]
    assert got[-2:] == ["ZSF28", "ZSH28"]
    assert len(got) == 9


def test_seven_contracts_per_year():
    got = listed_contracts(D(2026, 12, 8), 14, _spec())
    assert [x[-2:] for x in got].count("27") == 7
    assert got[7] == "ZSF28"


def test_roll_on_expiry_day_boundary():
    spec = _spec()
    expiry = spec.maturity("ZSF27")
    assert listed_contracts(expiry, 1, spec) == ["ZSF27"]
    assert listed_contracts(expiry + dt.timedelta(days=1), 1, spec) == ["ZSH27"]
    assert listed_contracts(expiry - dt.timedelta(days=1), 1, spec) == ["ZSF27"]


def test_listed_contracts_zero():
    assert listed_contracts(D(2026, 1, 1), 0, _spec()) == []


def test_listed_contracts_uses_spec_months_and_root():
    sjc = _spec(root="SJC", calendar="b3", expiry_rule=SJC_RULE)
    assert listed_contracts(D(2026, 12, 7), 3, sjc) == ["SJCF27", "SJCH27", "SJCK27"]


def test_listed_contracts_crosses_year_with_negative_offset():
    spec = _spec(
        root="XX",
        months="FG",
        expiry_rule=ExpiryRule("business_days_before_month_end", n=0, month_offset=-1),
    )
    assert listed_contracts(D(2026, 12, 15), 2, spec) == ["XXF27", "XXG27"]
    assert listed_contracts(D(2027, 1, 1), 1, spec) == ["XXG27"]  # XXF27 expired 2026-12-31

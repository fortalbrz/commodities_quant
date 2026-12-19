"""Tests for instrument metadata: the built-in instruments.toml, overrides and validation."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from commodities_quant import ConfigError, ContractError
from commodities_quant.calendars import CALENDARS
from commodities_quant.contracts import ExpiryRule
from commodities_quant.instruments import get_spec, load_instruments

D = dt.date
ROOT = Path(__file__).resolve().parents[1]

ZR: dict[str, Any] = {
    "name": "Rough rice",
    "exchange": "CBOT",
    "calendar": "us",
    "months": "FHKNUX",
    "unit": "US$/cwt",
    "expiry": {"rule": "business_days_before", "day": 15, "n": 1},
    "symbols": {"yahoo": "{root}{month}{yy}.CBT"},
    "providers": ["yahoo"],
}


@pytest.fixture(scope="module")
def instruments():
    return load_instruments()


def test_every_builtin_loads(instruments):
    assert {"ZS", "SJC", "SOY"} <= set(instruments)
    for root, spec in instruments.items():
        assert spec.root == root
        assert spec.months
        assert spec.calendar in CALENDARS
        assert spec.unit
        for month in spec.months:
            expiry = spec.expiry(2027, month)
            assert D(2026, 1, 1) <= expiry <= D(2027, 12, 31), (root, month)
        assert spec.providers, root


def test_zs_matches_reference(instruments):
    zs = instruments["ZS"]
    assert zs.months == (1, 3, 5, 7, 8, 9, 11)
    assert zs.symbol("yahoo", "ZSF27") == "ZSF27.CBT"
    assert zs.providers == ("yahoo", "b3_mirror")
    assert zs.position_prefix == "SB"
    assert zs.expiry_rule == ExpiryRule("business_days_before", day=15, n=1)
    assert zs.unit == "USc/bu"
    assert zs.backfill
    assert zs.mirror is not None
    assert zs.mirror.spec.root == "SJC"
    assert zs.mirror.factor == 45.36
    assert zs.mirror.tick == 0.25


def test_b3_soybeans(instruments):
    sjc, soy = instruments["SJC"], instruments["SOY"]
    assert sjc.symbol("b3", "SJCF27") == "SJCF27"
    assert sjc.months == instruments["ZS"].months
    assert soy.months == tuple(range(1, 13))
    assert not soy.backfill
    assert soy.calendar == sjc.calendar == "b3"


@pytest.mark.parametrize("name", ["zs", "sjc", "soy"])
def test_seed_maturities_match_rules(instruments, name):
    path = ROOT / "data" / "curves" / f"{name}_curve_history.parquet"
    if not path.exists():
        pytest.skip("seed data not present")
    stored = pd.read_parquet(path).drop_duplicates("contract").set_index("contract")["maturity"]
    spec = instruments[name.upper()]
    mismatches = {c: (spec.maturity(c), m.date()) for c, m in stored.items() if spec.maturity(c) != m.date()}
    assert not mismatches


def test_get_spec_is_case_insensitive(instruments):
    assert get_spec(instruments, " zs ").root == "ZS"


def test_get_spec_unknown_root_raises(instruments):
    with pytest.raises(ContractError, match="unknown root"):
        get_spec(instruments, "XX")


def test_result_is_read_only(instruments):
    with pytest.raises(TypeError):
        instruments["XX"] = instruments["ZS"]  # type: ignore[index]


# --- overrides -----------------------------------------------------------------------------------------------------


def test_override_merges_key_by_key():
    specs = load_instruments({"ZS": {"providers": ["csv", "yahoo"]}})
    zs = specs["ZS"]
    assert zs.providers == ("csv", "yahoo")
    assert zs.months == (1, 3, 5, 7, 8, 9, 11)
    assert zs.mirror is not None


def test_new_root_from_overrides():
    zr = load_instruments({"zr": ZR})["ZR"]
    assert zr.months == (1, 3, 5, 7, 9, 11)
    assert zr.name == "Rough rice"
    assert zr.currency == "USD"
    assert zr.position_prefix == "ZR"
    assert zr.backfill
    assert zr.mirror is None
    assert zr.symbol("yahoo", "ZRF27") == "ZRF27.CBT"


def test_override_mirror_is_resolved_after_merge():
    with pytest.raises(ConfigError, match="mirror"):
        load_instruments({"SJC": {"months": "FHKN"}})


def test_overridden_mirror_target_is_used():
    specs = load_instruments({"SJC": {"symbols": {"b3": "XSJ{month}{yy}"}}})
    mirror = specs["ZS"].mirror
    assert mirror is not None
    assert mirror.spec.symbols["b3"] == "XSJ{month}{yy}"


def test_expiry_override_replaces_the_rule():
    zs = load_instruments({"ZS": {"expiry": {"rule": "day_of_month", "day": 10}}})["ZS"]
    assert zs.expiry_rule == ExpiryRule("day_of_month", day=10)


@pytest.mark.parametrize(
    ("table", "match"),
    [
        ({**ZR, "colour": "red"}, "unknown key"),
        ({k: v for k, v in ZR.items() if k != "months"}, "missing"),
        ({**ZR, "calendar": "moon"}, "calendar"),
        ({**ZR, "months": "FA"}, "month"),
        ({**ZR, "expiry": {"rule": "third_friday"}}, "rule"),
        ({**ZR, "expiry": {"rule": "day_of_month", "hour": 3}}, "expiry"),
        ({**ZR, "expiry": "15th"}, "expiry"),
        ({**ZR, "symbols": {"yahoo": "{root}{mon}{yy}"}}, "field"),
        ({**ZR, "symbols": ["yahoo"]}, "symbols"),
        ({**ZR, "providers": "yahoo"}, "providers"),
        ({**ZR, "backfill": "yes"}, "backfill"),
        ({**ZR, "unit": 3}, "unit"),
        ({**ZR, "mirror": {"root": "XX", "factor": 1.0}}, "mirror"),
        ({**ZR, "mirror": {"root": "SJC", "factor": 1.0}}, "mirror"),  # different months
        ({**ZR, "months": "FHKNQUX", "mirror": {"root": "SJC", "factor": -1.0}}, "factor"),
        ({**ZR, "months": "FHKNQUX", "mirror": {"root": "SJC", "factor": 1.0, "lot": 2}}, "mirror"),
        ({**ZR, "months": "FHKNQUX", "mirror": {"root": "SJC", "factor": 1.0, "tick": 0}}, "tick"),
    ],
)
def test_invalid_metadata_raises(table, match):
    with pytest.raises(ConfigError, match=match):
        load_instruments({"ZR": table})


def test_override_must_be_a_table():
    with pytest.raises(ConfigError, match="table"):
        load_instruments({"ZR": "rice"})  # type: ignore[dict-item]


def test_valid_mirror_on_new_root():
    spec = load_instruments({"ZR": {**ZR, "months": "FHKNQUX", "mirror": {"root": "sjc", "factor": 2.0}}})["ZR"]
    assert spec.mirror is not None
    assert spec.mirror.tick is None
    assert spec.mirror.factor == 2.0

"""Spreads as metadata: spreads.toml + config.toml [spreads]."""

from __future__ import annotations

from typing import Any, cast

import pytest

from commodities_quant import ConfigError
from commodities_quant.config import load_settings
from commodities_quant.instruments import load_instruments
from commodities_quant.spreads import SpreadLeg, get_spread, load_spreads

SPREADS = load_spreads()

XX = {  # a config root rolling 20 sessions before its expiry (last session of the month before delivery)
    "exchange": "NYMEX",
    "calendar": "us",
    "months": "FGHJKMNQUVXZ",
    "unit": "US$/gal",
    "expiry": {"rule": "business_days_before_month_end", "n": 0, "month_offset": -1},
    "roll": {"before_expiry": 20},
}
BRL = {
    "exchange": "B3",
    "calendar": "b3",
    "months": "HKNUX",
    "unit": "R$/sc",
    "currency": "BRL",
    "expiry": {"rule": "business_days_before", "day": 15, "n": 1},
}


def test_builtin_spreads_load() -> None:
    assert {"crush", "fob_premium"} <= set(SPREADS)
    crush = SPREADS["crush"]
    assert crush.unit == "US$/bu"
    assert crush.title == "Soybean board crush"
    assert crush.coefficients == pytest.approx((-0.01, 0.022, 0.11))
    assert SPREADS["fob_premium"].coefficients == pytest.approx((1.0, -0.367437))
    assert [leg.root for leg in crush.legs] == ["ZS", "ZM", "ZL"]
    assert crush.driver.root == "ZS"


def test_crush_pairing() -> None:
    crush = SPREADS["crush"]
    assert crush.package("ZSX27") == ("ZSX27", "ZMZ27", "ZLZ27")
    assert crush.package("ZSF27") == ("ZSF27", "ZMF27", "ZLF27")
    assert crush.package("ZSQ27") == ("ZSQ27", "ZMQ27", "ZLQ27")


def test_fob_pairing() -> None:
    fob = SPREADS["fob_premium"]
    assert fob.driver.roll_cycle == (3, 5, 11)
    assert fob.package("SOYK27") == ("SOYK27", "ZSK27")
    assert fob.package("SOYX27") == ("SOYX27", "ZSX27")


def test_offset_leg() -> None:
    table = {
        "cal": {
            "unit": "USc/bu",
            "legs": [{"root": "ZS", "qty": 1, "unit": "bu"}, {"root": "ZS", "qty": -1, "unit": "bu", "offset": 1}],
        }
    }
    cal = load_spreads(table)["cal"]
    assert cal.package("ZSN27") == ("ZSN27", "ZSQ27")
    assert cal.package("ZSX27") == ("ZSX27", "ZSF28")
    assert cal.legs[1] == SpreadLeg(root="ZS", qty=-1.0, unit="bu", offset=1)
    assert cal.title == "cal"


def test_package_rejects_a_code_outside_the_driver_cycle() -> None:
    with pytest.raises(ConfigError, match="fob_premium"):
        SPREADS["fob_premium"].package("ZSN27")


def test_override_merges_and_config_only_spread(tmp_path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        """
[instruments.XX]
exchange = "NYMEX"
calendar = "us"
months = "FGHJKMNQUVXZ"
unit = "US$/gal"
expiry = { rule = "business_days_before_month_end", n = 0, month_offset = -1 }

[spreads.crush]
name = "My crush"

[spreads.xx_crack]
unit = "US$/bbl"
legs = [{ root = "CL", qty = -1, unit = "bbl" }, { root = "XX", qty = 42, unit = "gal" }]
""",
        encoding="utf-8",
    )
    settings = load_settings(cfg)
    assert settings.spread("CRUSH").title == "My crush"
    assert settings.spread("crush").coefficients == pytest.approx((-0.01, 0.022, 0.11))
    xx = settings.spread("xx_crack")
    assert xx.package("CLG27") == ("CLG27", "XXG27")
    assert xx.coefficients == pytest.approx((-1.0, 42.0))
    assert settings.spread_path("XX_Crack", 2) == settings.data_dir / "spreads" / "xx_crack_c2.parquet"


def test_get_spread_unknown() -> None:
    with pytest.raises(ConfigError, match="unknown spread"):
        get_spread(SPREADS, "nope")


def _legs(*legs: dict) -> list[dict]:
    return list(legs)


ZS1 = {"root": "ZS", "qty": -1, "unit": "bu"}


@pytest.mark.parametrize(
    ("table", "match"),
    [
        ({"unit": "US$/bu", "legs": _legs(ZS1, {"root": "QQ", "qty": 1, "unit": "lb"})}, "unknown root"),
        ({"unit": "US$/bu", "legs": _legs(ZS1)}, "at least two legs"),
        ({"unit": "US$/bu", "legs": _legs(ZS1, {"root": "ZM", "qty": 0, "unit": "lb"})}, "qty"),
        ({"unit": "US$/bu", "legs": _legs(ZS1, {"root": "BR", "qty": 1, "unit": "bag"})}, "currencies"),
        ({"unit": "US$/bu", "legs": _legs(ZS1, {"root": "ZM", "qty": 44, "unit": "bu"})}, "convert"),
        ({"unit": "US$/bu", "legs": _legs(ZS1, {"root": "ZM", "qty": 44, "unit": "lb", "months": "G"})}, "months"),
        ({"unit": "US$/bu", "legs": _legs(ZS1, {"root": "ZM", "qty": 44, "unit": "lb", "offset": 1})}, "offset"),
        ({"unit": "US$/bu", "legs": _legs(ZS1, {"root": "ZS", "qty": 1, "unit": "bu", "offset": -1})}, "offset"),
        (
            {
                "unit": "US$/bbl",
                "legs": _legs({"root": "CL", "qty": -1, "unit": "bbl"}, {"root": "XX", "qty": 42, "unit": "gal"}),
            },
            "rolls before",
        ),
        (
            {"unit": "US$/bu", "legs": _legs(ZS1, {"root": "ZM", "qty": 44, "unit": "lb", "colour": "red"})},
            "unknown key",
        ),
        ({"unit": "US$/bu", "legs": "ZS"}, "legs"),
        ({"legs": _legs(ZS1, ZS1)}, "unit"),
        ({"unit": "US$/bu", "legs": _legs(ZS1, ZS1), "roll_months": "G"}, "roll_months"),
    ],
)
def test_invalid_spread_tables(table, match) -> None:
    instruments = load_instruments({"XX": XX, "BR": BRL})
    with pytest.raises(ConfigError, match=match) as info:
        load_spreads({"bad": table}, instruments)
    assert "bad" in str(info.value)


def test_override_must_be_a_table() -> None:
    with pytest.raises(ConfigError, match="table"):
        load_spreads(cast("Any", {"bad": "crush"}))


def test_crack321() -> None:
    crack = SPREADS["crack321"]
    assert crack.unit == "US$/bbl"
    assert crack.coefficients == pytest.approx((-1.0, 28.0, 14.0))  # per barrel of crude: 2/3 bbl RB, 1/3 bbl HO
    assert crack.package("CLG27") == ("CLG27", "RBG27", "HOG27")

"""Price units and quantity conversion."""

from __future__ import annotations

import pytest

from commodities_quant import ConfigError
from commodities_quant.instruments import load_instruments
from commodities_quant.units import PriceUnit, UnitError, parse_price_unit, price_factor, quantity_factor


def test_every_builtin_unit_parses() -> None:
    for spec in load_instruments().values():
        unit = parse_price_unit(spec.unit)
        assert unit.currency == spec.currency


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("USc/bu", PriceUnit("USD", 0.01, "bu")),
        ("US$/st", PriceUnit("USD", 1.0, "st")),
        ("US$/bag", PriceUnit("USD", 1.0, "bag")),
        ("R$/sc", PriceUnit("BRL", 1.0, "bag")),
        (" US$ / MMBtu ", PriceUnit("USD", 1.0, "MMBtu")),
        ("US$/gal", PriceUnit("USD", 1.0, "gal")),
    ],
)
def test_parse(text, expected) -> None:
    assert parse_price_unit(text) == expected


def test_quantity_factor() -> None:
    assert 44 * quantity_factor("lb", "st") == pytest.approx(0.022)
    assert quantity_factor("bbl", "gal") == 42
    assert quantity_factor("bag", "kg") == 60
    assert quantity_factor("t", "lb") == pytest.approx(2204.62262, rel=1e-9)
    assert quantity_factor("ozt", "lb") == pytest.approx(0.0685714286, rel=1e-6)
    assert quantity_factor("bu", "bu") == 1
    assert quantity_factor("cwt", "lb") == pytest.approx(100)


def test_price_factor() -> None:
    out = parse_price_unit("US$/bu")
    assert price_factor(parse_price_unit("USc/lb"), "lb", out) == pytest.approx(0.01)  # ZL: 11 lb x c/lb -> $
    assert price_factor(parse_price_unit("US$/st"), "lb", out) == pytest.approx(0.0005)  # ZM: per lb of meal
    assert price_factor(parse_price_unit("USc/bu"), "bu", out) == pytest.approx(0.01)
    assert price_factor(parse_price_unit("US$/gal"), "bbl", parse_price_unit("US$/bbl")) == pytest.approx(42)


@pytest.mark.parametrize(
    "call",
    [
        lambda: parse_price_unit("US$/xyz"),
        lambda: parse_price_unit("EUR/bu"),
        lambda: parse_price_unit("bushel"),
        lambda: quantity_factor("bu", "lb"),
        lambda: quantity_factor("gal", "kg"),
        lambda: price_factor(parse_price_unit("R$/sc"), "bag", parse_price_unit("US$/bag")),
    ],
)
def test_unit_errors(call) -> None:
    with pytest.raises(UnitError) as info:
        call()
    assert isinstance(info.value, ConfigError)

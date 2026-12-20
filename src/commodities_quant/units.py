"""Price units (``"USc/bu"``, ``"US$/st"``, ...) and quantity conversion within a dimension.

A price unit is ``<currency>/<quantity>``: currencies ``US$`` (USD), ``USc`` (US cents) and ``R$`` (BRL); quantities of
mass (``lb kg t st cwt ozt bag``, ``sc`` = ``bag`` = 60 kg), volume (``gal bbl``), energy (``MMBtu``) and ``bu`` on its
own (a bushel's weight depends on the commodity, so it never converts). Spreads use these to turn leg prices into one
output unit; anything that cannot be converted is a :class:`UnitError`, never a silent factor.
"""

from __future__ import annotations

from dataclasses import dataclass

from commodities_quant.errors import UnitError

#: Currency prefix -> (ISO currency, scale to one unit of that currency).
CURRENCIES = {"US$": ("USD", 1.0), "USc": ("USD", 0.01), "R$": ("BRL", 1.0)}
#: Quantity -> (dimension, size in the dimension's base unit: kg, gal, MMBtu, bu).
QUANTITIES: dict[str, tuple[str, float]] = {
    "lb": ("mass", 0.45359237),
    "kg": ("mass", 1.0),
    "t": ("mass", 1000.0),
    "st": ("mass", 907.18474),
    "cwt": ("mass", 45.359237),
    "ozt": ("mass", 0.0311034768),
    "bag": ("mass", 60.0),
    "gal": ("volume", 1.0),
    "bbl": ("volume", 42.0),
    "MMBtu": ("energy", 1.0),
    "bu": ("bushel", 1.0),
}
_ALIASES = {"sc": "bag"}


@dataclass(frozen=True)
class PriceUnit:
    """A parsed price unit.

    Attributes:
        currency: ISO currency (``USD``, ``BRL``).
        scale: Value of one price point in that currency (0.01 for cents).
        quantity: Canonical quantity name (a key of :data:`QUANTITIES`).
    """

    currency: str
    scale: float
    quantity: str


def _quantity(name: str) -> str:
    key = _ALIASES.get(name.strip(), name.strip())
    if key not in QUANTITIES:
        raise UnitError(f"unknown quantity unit {name!r} (known: {sorted(QUANTITIES)} and {sorted(_ALIASES)})")
    return key


def parse_price_unit(text: str) -> PriceUnit:
    """Parse ``"<currency>/<quantity>"``.

    Args:
        text: For example ``"USc/bu"``; spaces are ignored.

    Returns:
        The parsed unit.

    Raises:
        UnitError: If the text is not ``currency/quantity`` or either part is unknown.
    """
    parts = [p.strip() for p in str(text).split("/")]
    if len(parts) != 2:
        raise UnitError(f"price unit {text!r} is not '<currency>/<quantity>'")
    if parts[0] not in CURRENCIES:
        raise UnitError(f"unknown currency in price unit {text!r} (known: {sorted(CURRENCIES)})")
    currency, scale = CURRENCIES[parts[0]]
    return PriceUnit(currency, scale, _quantity(parts[1]))


def quantity_factor(from_q: str, to_q: str) -> float:
    """How many ``to_q`` there are in one ``from_q``.

    Args:
        from_q: Source quantity unit.
        to_q: Target quantity unit (same dimension).

    Returns:
        The conversion factor.

    Raises:
        UnitError: If a unit is unknown or the dimensions differ.
    """
    (dim_a, size_a), (dim_b, size_b) = QUANTITIES[_quantity(from_q)], QUANTITIES[_quantity(to_q)]
    if dim_a != dim_b:
        raise UnitError(f"cannot convert {from_q!r} ({dim_a}) to {to_q!r} ({dim_b})")
    return size_a / size_b


def price_factor(leg: PriceUnit, qty_unit: str, out: PriceUnit) -> float:
    """Multiplier turning ``price (leg unit) x quantity (qty_unit)`` into price points of ``out``.

    Args:
        leg: The leg's price unit.
        qty_unit: Unit in which the leg quantity is written.
        out: The output price unit.

    Returns:
        ``quantity_factor(qty_unit, leg.quantity) * leg.scale / out.scale``.

    Raises:
        UnitError: If the currencies differ (no FX) or the quantity cannot be converted.
    """
    if leg.currency != out.currency:
        raise UnitError(f"currencies differ ({leg.currency} vs {out.currency}): no FX conversion")
    return quantity_factor(qty_unit, leg.quantity) * leg.scale / out.scale

"""Spreads as metadata: legs, units and the package of contracts a spread position holds.

A spread is a table (built-in ``spreads.toml``, or ``[spreads.<name>]`` in ``config.toml``): signed leg quantities per
one output quantity, an output price unit, and optional roll settings. The first leg **drives**: its roll cycle and
roll dates decide when the whole package rolls; every other leg takes the first eligible delivery month of its root
on or after the driver contract's delivery month (a leg on the driver's root may instead sit ``offset`` cycle steps
later, for calendar spreads and butterflies). Units are converted with :mod:`commodities_quant.units`; a spread that
mixes currencies or unconvertible quantities is rejected at load, never computed with an assumed factor.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import logging
import math
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib.resources import files
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.continuous import actual_prices
from commodities_quant.contracts import ROLL_CHECK_YEARS, ContractSpec, parse_code, parse_months
from commodities_quant.errors import ConfigError, ContractError
from commodities_quant.instruments import load_instruments
from commodities_quant.rolls import held_contract, held_contracts
from commodities_quant.units import parse_price_unit, price_factor

logger = logging.getLogger(__name__)

_KEYS = frozenset({"name", "unit", "legs", "roll_months"})
_LEG_KEYS = frozenset({"root", "qty", "unit", "months", "offset"})


@dataclass(frozen=True)
class SpreadLeg:
    """One leg of a spread.

    Attributes:
        root: Instrument root.
        qty: Signed quantity of the leg per one output quantity, written in ``unit``.
        unit: Quantity unit of ``qty``.
        months: Eligible delivery months (empty = the root's listing).
        offset: Roll-cycle steps after the driver contract (legs on the driver's root only).
    """

    root: str
    qty: float
    unit: str
    months: tuple[int, ...] = ()
    offset: int = 0


@dataclass(frozen=True)
class SpreadSpec:
    """A validated spread: legs, output unit, driver and coefficients.

    Attributes:
        name: Table name (lower case).
        title: Human-readable name.
        unit: Output price unit.
        legs: Legs; the first drives.
        roll_months: Driver cycle override (empty = the driver instrument's roll cycle).
        specs: Root -> instrument spec of every leg.
        driver: Driver instrument spec with ``roll_months`` applied.
        coefficients: Per leg, the multiplier turning its price into output price points.
    """

    name: str
    title: str
    unit: str
    legs: tuple[SpreadLeg, ...]
    roll_months: tuple[int, ...]
    specs: Mapping[str, ContractSpec] = field(repr=False, compare=False)
    driver: ContractSpec = field(repr=False, compare=False)
    coefficients: tuple[float, ...] = ()

    def package(self, driver_code: str) -> tuple[str, ...]:
        """Contracts of every leg when the driver holds ``driver_code``.

        Args:
            driver_code: A driver contract in the driver's roll cycle.

        Returns:
            One code per leg, the driver's first.

        Raises:
            ConfigError: If ``driver_code`` is not a contract of the driver's roll cycle.
        """
        try:
            cid = parse_code(driver_code)
        except ContractError as exc:
            raise ConfigError(f"spread {self.name}: {exc}") from None
        cycle = self.driver.roll_cycle
        if cid.root != self.driver.root or cid.month not in cycle:
            raise ConfigError(f"spread {self.name}: {driver_code} is not in the driver's roll cycle")
        codes = []
        for leg in self.legs:
            spec = self.specs[leg.root]
            if leg.root == self.driver.root:
                step = cycle.index(cid.month) + leg.offset
                codes.append(spec.code(cid.year + step // len(cycle), cycle[step % len(cycle)]))
                continue
            eligible = leg.months or spec.months
            later = [m for m in eligible if m >= cid.month]
            year, month = (cid.year, later[0]) if later else (cid.year + 1, eligible[0])
            codes.append(spec.code(year, month))
        return tuple(codes)


def _coefficient(i: int, leg: SpreadLeg, spec: ContractSpec, driver: ContractSpec, out: str) -> float:
    if leg.qty == 0 or not math.isfinite(leg.qty):
        raise ConfigError(f"leg {i} ({leg.root}): qty must be a non-zero number")
    if leg.months and leg.root == driver.root:
        raise ConfigError(
            f"leg {i} ({leg.root}): months is not used on the driver root; restrict the driver with roll_months "
            "and pair same-root legs with offset"
        )
    if leg.months and not set(leg.months) <= set(spec.months):
        raise ConfigError(f"leg {i} ({leg.root}): months must be listed months of {leg.root}")
    if leg.offset < 0 or (leg.offset and leg.root != driver.root):
        raise ConfigError(f"leg {i} ({leg.root}): offset must be >= 0 and only on the driver root")
    try:
        return leg.qty * price_factor(parse_price_unit(spec.unit), leg.unit, parse_price_unit(out))
    except ConfigError as exc:
        raise ConfigError(f"leg {i} ({leg.root}): {exc}") from None


def _check_rolls(spread: SpreadSpec) -> None:
    driver = spread.driver
    for year in ROLL_CHECK_YEARS:
        for month in driver.roll_cycle:
            code = driver.code(year, month)
            roll = driver.roll_date(code)
            package = spread.package(code)
            if len(set(package)) < len(package):
                raise ConfigError(f"two legs resolve to the same contract in {package}; use offset or months")
            for leg, paired in zip(spread.legs[1:], package[1:], strict=True):
                if spread.specs[leg.root].roll_date(paired) < roll:
                    raise ConfigError(
                        f"leg {leg.root}: {paired} rolls before the driver's {code} ({roll}); the package rolls on "
                        "the driver's date, so every leg must still be held then"
                    )


def build_spread(
    name: str,
    title: str,
    unit: str,
    legs: tuple[SpreadLeg, ...],
    roll_months: tuple[int, ...],
    instruments: Mapping[str, ContractSpec],
) -> SpreadSpec:
    """Validate a spread and compute its driver and coefficients.

    Args:
        name: Spread name.
        title: Human-readable name.
        unit: Output price unit.
        legs: Legs, the first drives.
        roll_months: Driver cycle override (empty = the driver's own roll cycle).
        instruments: Instrument specs.

    Returns:
        The spread.

    Raises:
        ConfigError: Prefixed ``spread <name>:`` on an unknown root, bad leg, unit, currency or roll alignment.
    """
    try:
        return _build(name, title, unit, legs, roll_months, instruments)
    except ConfigError as exc:
        message = str(exc)
        prefix = f"spread {name}:"
        raise ConfigError(message if message.startswith(prefix) else f"{prefix} {message}") from None


def _build(
    name: str,
    title: str,
    unit: str,
    legs: tuple[SpreadLeg, ...],
    roll_months: tuple[int, ...],
    instruments: Mapping[str, ContractSpec],
) -> SpreadSpec:
    if len(legs) < 2:
        raise ConfigError("needs at least two legs")
    missing = [leg.root for leg in legs if leg.root not in instruments]
    if missing:
        raise ConfigError(f"unknown root(s) {missing}")
    specs = MappingProxyType({leg.root: instruments[leg.root] for leg in legs})
    base = specs[legs[0].root]
    if roll_months and not set(roll_months) <= set(base.months):
        raise ConfigError(f"roll_months must be listed months of {base.root}")
    driver = dataclasses.replace(base, roll_months=roll_months) if roll_months else base
    coefficients = tuple(_coefficient(i + 1, leg, specs[leg.root], driver, unit) for i, leg in enumerate(legs))
    spread = SpreadSpec(name, title, unit, legs, roll_months, specs, driver, coefficients)
    _check_rolls(spread)
    return spread


def _builtin_tables() -> dict[str, Any]:
    return tomllib.loads(files("commodities_quant").joinpath("spreads.toml").read_text(encoding="utf-8"))


def _number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{what} must be a number, got {value!r}")
    return float(value)


def _leg(i: int, value: object) -> SpreadLeg:
    if not isinstance(value, Mapping):
        raise ConfigError(f"leg {i} must be a table {{ root, qty, unit, months?, offset? }}, got {value!r}")
    unknown = set(value) - _LEG_KEYS
    if unknown:
        raise ConfigError(f"leg {i}: unknown key(s) {sorted(unknown)}")
    if not {"root", "qty", "unit"} <= set(value):
        raise ConfigError(f"leg {i}: root, qty and unit are required")
    root, unit, offset = value["root"], value["unit"], value.get("offset", 0)
    if not isinstance(root, str) or not root.strip() or not isinstance(unit, str) or not unit.strip():
        raise ConfigError(f"leg {i}: root and unit must be non-empty strings")
    if isinstance(offset, bool) or not isinstance(offset, int):
        raise ConfigError(f"leg {i}: offset must be an integer, got {offset!r}")
    months = parse_months(value["months"]) if "months" in value else ()
    return SpreadLeg(root.strip().upper(), _number(value["qty"], f"leg {i}: qty"), unit.strip(), months, offset)


def _parse(name: str, table: Mapping[str, Any]) -> tuple[str, str, tuple[SpreadLeg, ...], tuple[int, ...]]:
    unknown = set(table) - _KEYS
    if unknown:
        raise ConfigError(f"spread {name}: unknown key(s) {sorted(unknown)}")
    unit, legs, title = table.get("unit"), table.get("legs"), table.get("name", name)
    if not isinstance(unit, str):
        raise ConfigError(f"spread {name}: unit (output price unit, e.g. 'US$/bu') is required")
    if not isinstance(legs, list):
        raise ConfigError(f"spread {name}: legs must be a list of {{ root, qty, unit }} tables")
    if not isinstance(title, str) or not title:
        raise ConfigError(f"spread {name}: name must be a non-empty string, got {title!r}")
    parsed = tuple(_leg(i + 1, leg) for i, leg in enumerate(legs))
    roll_months = parse_months(table["roll_months"]) if "roll_months" in table else ()
    return title, unit, parsed, roll_months


def _spread(name: str, table: Mapping[str, Any], instruments: Mapping[str, ContractSpec]) -> SpreadSpec:
    try:
        title, unit, legs, roll_months = _parse(name, table)
    except ConfigError as exc:
        message = str(exc)
        raise ConfigError(message if message.startswith(f"spread {name}:") else f"spread {name}: {message}") from None
    return build_spread(name, title, unit, legs, roll_months, instruments)


def load_spreads(
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
    instruments: Mapping[str, ContractSpec] | None = None,
) -> Mapping[str, SpreadSpec]:
    """Build every spread: the built-in ``spreads.toml`` merged key by key with ``overrides``.

    Args:
        overrides: ``[spreads]`` tables from ``config.toml``: name -> keys.
        instruments: Instrument specs (default: :func:`load_instruments` built-ins).

    Returns:
        Read-only mapping name (lower case) -> :class:`SpreadSpec`.

    Raises:
        ConfigError: On an invalid ``overrides`` table (unknown key or root, bad unit, legs or roll alignment). A
            built-in spread that the overridden instruments make invalid is logged and dropped instead.
    """
    specs = instruments if instruments is not None else load_instruments()
    tables: dict[str, dict[str, Any]] = {name.lower(): dict(t) for name, t in _builtin_tables().items()}
    touched: set[str] = set()
    for name, table in (overrides or {}).items():
        if not isinstance(table, Mapping):
            raise ConfigError(f"spreads.{name} must be a table, got {table!r}")
        key = name.strip().lower()
        tables[key] = {**tables.get(key, {}), **table}
        touched.add(key)
    out: dict[str, SpreadSpec] = {}
    for name, table in tables.items():
        try:
            out[name] = _spread(name, table, specs)
        except ConfigError as exc:
            if name in touched:
                raise
            # A built-in the user never asked for must not stop every command (e.g. after an instrument override).
            logger.warning("built-in %s; dropped (override it in config.toml [spreads.%s] to use it)", exc, name)
    return MappingProxyType(out)


def get_spread(spreads: Mapping[str, SpreadSpec], name: str) -> SpreadSpec:
    """Look a spread up (case-insensitive).

    Args:
        spreads: Mapping from :func:`load_spreads`.
        name: Spread name.

    Returns:
        The spread.

    Raises:
        ConfigError: If the name is unknown.
    """
    try:
        return spreads[name.strip().lower()]
    except KeyError:
        raise ConfigError(f"unknown spread {name!r} (known: {', '.join(sorted(spreads))})") from None


# --- series -------------------------------------------------------------------------------------------------------

#: Leading columns of :func:`spread_series`; ``contract_i`` / ``price_i`` pairs follow, one per leg.
SPREAD_BASE_COLUMNS = ("base_date", "value", "pnl", "rolled", "difference_adjusted")


def _columns(n: int) -> list[str]:
    return [*SPREAD_BASE_COLUMNS, *(c for i in range(1, n + 1) for c in (f"contract_{i}", f"price_{i}"))]


def _empty(n: int) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in _columns(n)})


def spread_contracts(spread: SpreadSpec, day: dt.date, depth: int = 1) -> tuple[str, ...]:
    """Package of contracts the spread holds after the close of ``day``.

    Args:
        spread: The spread.
        day: Calendar date.
        depth: Driver roll-cycle depth (1 = front; ``ContractError`` if < 1).

    Returns:
        One contract per leg.
    """
    return spread.package(held_contract(spread.driver, day, depth))


def _fixed(spread: SpreadSpec, contracts: Sequence[str]) -> tuple[str, ...]:
    codes = tuple(str(c).strip().upper() for c in contracts)
    if len(codes) != len(spread.legs):
        raise ContractError(f"spread {spread.name}: {len(spread.legs)} contracts needed, got {len(codes)}")
    for code, leg in zip(codes, spread.legs, strict=True):
        if parse_code(code).root != leg.root:
            raise ContractError(f"spread {spread.name}: {code} is not a {leg.root} contract")
    return codes


def spread_series(
    histories: Mapping[str, pd.DataFrame | None],
    spread: SpreadSpec,
    depth: int = 1,
    contracts: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Spread series of the package held at ``depth``, or of a fixed package.

    Row ``t`` books ``package(t_prev)`` (``t_prev`` = previous row): ``value = sum(c_i * P_i,t)`` and the tradable
    ``pnl = sum(c_i * (P_i,t - P_i,t_prev))`` refer to the same contracts; ``rolled[t]`` marks the package switching
    at ``t``'s close (the driver's roll date). Rows are the dates common to every leg's input (pnl spans a date on
    which only one exchange traded). A missing booked price gives NaN value and pnl (logged), never a fill.
    ``difference_adjusted`` is a chart-only level anchored at the last value; a NaN pnl breaks it (earlier rows NaN).

    Args:
        histories: Root -> history of that root (``HISTORY_COLUMNS`` or a backfill result; backfilled rows ignored).
        spread: The spread.
        depth: Driver roll-cycle depth (1 = front; ``ContractError`` if < 1).
        contracts: A fixed package (one code per leg, in leg order) booked on every row instead of rolling
            (``ContractError`` for a wrong length or a code of the wrong root).

    Returns:
        Frame ``SPREAD_BASE_COLUMNS`` + ``contract_i, price_i`` per leg; empty (with the columns) when a leg has no
        data or no common date exists.
    """
    n = len(spread.legs)
    fixed = _fixed(spread, contracts) if contracts is not None else None
    held_contracts(spread.driver, [], depth)  # validates depth
    panels: dict[str, pd.DataFrame] = {}
    for root in dict.fromkeys(leg.root for leg in spread.legs):
        prices = actual_prices(histories.get(root), spread.specs[root])
        if prices.empty:
            logger.warning("spread %s: no usable %s prices; nothing to compute", spread.name, root)
            return _empty(n)
        panels[root] = prices.pivot(index="base_date", columns="contract", values="price").sort_index()
    dates = panels[spread.legs[0].root].index
    for panel in panels.values():
        dates = dates.intersection(panel.index)
    dates = dates.sort_values()
    if dates.empty:
        logger.warning("spread %s: the legs share no date", spread.name)
        return _empty(n)
    if fixed is not None:
        held = [fixed] * len(dates)
    else:
        codes = held_contracts(spread.driver, [ts.date() for ts in dates], depth)
        cache = {c: spread.package(c) for c in dict.fromkeys(codes)}
        held = [cache[c] for c in codes]
    booked = [held[0], *held[:-1]]
    value = np.zeros(len(dates))
    pnl = np.zeros(len(dates))
    legs_out: dict[str, object] = {}
    rows = np.arange(len(dates))
    for i, (leg, coef) in enumerate(zip(spread.legs, spread.coefficients, strict=True)):
        panel = panels[leg.root].reindex(dates)
        col = {c: k for k, c in enumerate(panel.columns)}
        values = panel.to_numpy(dtype=float)
        idx = np.array([col.get(pkg[i], -1) for pkg in booked])
        price = np.where(idx >= 0, values[rows, np.maximum(idx, 0)], np.nan)
        prev = np.full(len(dates), np.nan)
        ok = (idx >= 0) & (rows > 0)
        prev[ok] = values[rows[ok] - 1, idx[ok]]
        value += coef * price
        pnl += coef * (price - prev)
        legs_out[f"contract_{i + 1}"] = [pkg[i] for pkg in booked]
        legs_out[f"price_{i + 1}"] = price
    out = pd.DataFrame(
        {
            "base_date": dates,
            "value": value,
            "pnl": pnl,
            "rolled": [h != b for h, b in zip(held, booked, strict=True)],
            **legs_out,
        }
    )
    first = np.flatnonzero(np.isfinite(value))
    if first.size == 0:
        logger.warning("spread %s: no date with every booked leg priced", spread.name)
        return _empty(n)
    out = out.iloc[int(first[0]) :].reset_index(drop=True)
    out.loc[0, "pnl"] = np.nan
    gaps = int(out["pnl"].iloc[1:].isna().sum())
    if gaps:
        logger.warning("spread %s: %d NaN pnl row(s) (missing prices of booked legs)", spread.name, gaps)
    steps = out["pnl"].to_numpy(dtype=float)
    after = np.append(np.cumsum(steps[::-1])[::-1][1:], 0.0)  # pnl strictly after each row; NaN propagates back
    out["difference_adjusted"] = float(out["value"].iloc[-1]) - after
    return out[_columns(n)]


def calendar_spread(history: pd.DataFrame | None, spec: ContractSpec, near: int = 1, far: int = 2) -> pd.DataFrame:
    """Calendar spread ``near`` minus ``far`` of one root, in the root's own price unit.

    Args:
        history: History of ``spec``'s root.
        spec: The product.
        near: Roll-cycle depth of the long leg (>= 1).
        far: Roll-cycle depth of the short leg (> ``near``).

    Returns:
        :func:`spread_series` of a two-leg spread built on the fly (quantity 1 each).

    Raises:
        ContractError: Unless ``1 <= near < far``.
    """
    if near < 1 or far <= near:
        raise ContractError(f"need 1 <= near < far, got near={near}, far={far}")
    qty = parse_price_unit(spec.unit).quantity
    legs = (SpreadLeg(spec.root, 1.0, qty), SpreadLeg(spec.root, -1.0, qty, offset=far - near))
    spread = build_spread(
        f"{spec.root.lower()}_{near}_{far}", f"{spec.root} {near}-{far}", spec.unit, legs, (), {spec.root: spec}
    )
    return spread_series({spec.root: history}, spread, depth=near)

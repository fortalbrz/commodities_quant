"""Instrument metadata: build :class:`ContractSpec` objects from ``instruments.toml`` and ``config.toml`` tables.

Products are data. The package ships ``instruments.toml`` (read with :mod:`importlib.resources`, so it works from an
installed wheel); ``config.toml`` adds roots or overrides keys of built-in ones through :func:`load_instruments`.
There is no module-level registry: callers hold the mapping this module returns (``Settings.instruments``) and pass
:class:`ContractSpec` objects onwards.
"""

from __future__ import annotations

import dataclasses
import math
import re
import tomllib
from collections.abc import Mapping
from importlib.resources import files
from types import MappingProxyType
from typing import Any

from commodities_quant.contracts import DEFAULT_ROLL, ContractSpec, ExpiryRule, Mirror, RollRule, parse_months
from commodities_quant.errors import ConfigError, ContractError
from commodities_quant.public_data import EIA_SERIES

_REQUIRED = ("exchange", "calendar", "months", "expiry", "unit")
_OPTIONAL = (
    "name", "currency", "symbols", "providers", "backfill", "position_prefix", "mirror", "roll", "roll_months", "cftc",
    "inventory", "contract_size",
)  # fmt: skip
_RULE_KEYS = frozenset({"rule", "day", "n", "month_offset", "n_if_holiday"})
_MIRROR_KEYS = frozenset({"root", "factor", "tick"})


def _builtin_tables() -> dict[str, Any]:
    text = files("commodities_quant").joinpath("instruments.toml").read_text(encoding="utf-8")
    return tomllib.loads(text)


def _str(root: str, key: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{root}: {key} must be a non-empty string, got {value!r}")
    return value


def _int(root: str, key: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{root}: expiry {key} must be an integer, got {value!r}")
    return value


def _number(root: str, key: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ConfigError(f"{root}: mirror {key} must be a positive number, got {value!r}")
    return float(value)


def _expiry(root: str, value: object) -> ExpiryRule:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{root}: expiry must be a table such as {{ rule = ..., day = ..., n = ... }}")
    unknown = set(value) - _RULE_KEYS
    if unknown or "rule" not in value:
        raise ConfigError(f"{root}: expiry needs 'rule' and only {sorted(_RULE_KEYS)}; got {sorted(value)}")
    params = {k: _int(root, k, v) for k, v in value.items() if k != "rule"}
    try:
        return ExpiryRule(_str(root, "expiry rule", value["rule"]), **params)  # type: ignore[arg-type]
    except ConfigError as exc:
        raise ConfigError(f"{root}: {exc}") from None


def _roll(root: str, value: object) -> RollRule:
    if value is None:
        return DEFAULT_ROLL
    if not isinstance(value, Mapping) or not value:
        raise ConfigError(
            f"{root}: roll must be a table, {{ before_expiry = n }} or an expiry-rule table; got {value!r}"
        )
    if "before_expiry" in value:
        if set(value) != {"before_expiry"}:
            raise ConfigError(f"{root}: roll takes before_expiry alone, got {sorted(value)}")
        return RollRule(before_expiry=_int(root, "roll before_expiry", value["before_expiry"]))
    try:
        return RollRule(rule=_expiry(root, value))
    except ConfigError as exc:
        raise ConfigError(f"{root}: roll: {exc}") from None


def _cftc(root: str, value: object) -> str:
    if not isinstance(value, str) or (value and not re.fullmatch(r"[0-9A-Z+]{6}", value)):
        raise ConfigError(f"{root}: cftc must be a contract market code of six characters, got {value!r}")
    return value


def _inventory(root: str, value: object) -> str:
    if value not in {"", *EIA_SERIES}:
        raise ConfigError(f"{root}: inventory must be one of {', '.join(EIA_SERIES)}, got {value!r}")
    return str(value)


def _size(root: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ConfigError(f"{root}: contract_size must be a positive number, got {value!r}")
    return float(value)


def _roll_months(root: str, value: object) -> tuple[int, ...]:
    if value is None:
        return ()
    try:
        return parse_months(value)
    except ConfigError as exc:
        raise ConfigError(f"{root}: roll_months: {exc}") from None


def _symbols(root: str, value: object) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{root}: symbols must be a table of provider = template")
    return dict(value)


def _providers(root: str, value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ConfigError(f"{root}: providers must be a list of provider names, got {value!r}")
    return tuple(value)


def _spec(root: str, table: Mapping[str, Any]) -> ContractSpec:
    unknown = set(table) - set(_REQUIRED) - set(_OPTIONAL)
    if unknown:
        raise ConfigError(f"{root}: unknown key(s) {sorted(unknown)}")
    missing = [k for k in _REQUIRED if k not in table]
    if missing:
        raise ConfigError(f"{root}: missing required key(s) {missing}")
    backfill = table.get("backfill", True)
    if not isinstance(backfill, bool):
        raise ConfigError(f"{root}: backfill must be true or false, got {backfill!r}")
    try:
        return ContractSpec(
            root=root,
            name=_str(root, "name", table.get("name", root)),
            exchange=_str(root, "exchange", table["exchange"]),
            calendar=_str(root, "calendar", table["calendar"]),
            months=parse_months(table["months"]),
            expiry_rule=_expiry(root, table["expiry"]),
            unit=_str(root, "unit", table["unit"]),
            currency=_str(root, "currency", table.get("currency", "USD")),
            symbols=_symbols(root, table.get("symbols", {})),
            providers=_providers(root, table.get("providers", [])),
            backfill=backfill,
            position_prefix=_str(root, "position_prefix", table.get("position_prefix", root)),
            roll=_roll(root, table.get("roll")),
            roll_months=_roll_months(root, table.get("roll_months")),
            cftc=_cftc(root, table.get("cftc", "")),
            inventory=_inventory(root, table.get("inventory", "")),
            contract_size=_size(root, table.get("contract_size", 0)),
        )
    except ConfigError as exc:
        message = str(exc)
        raise ConfigError(message if message.startswith(f"{root}:") else f"{root}: {message}") from None


def _mirror(root: str, value: object, specs: Mapping[str, ContractSpec]) -> Mirror:
    if not isinstance(value, Mapping) or set(value) - _MIRROR_KEYS or "root" not in value or "factor" not in value:
        raise ConfigError(f"{root}: mirror must be {{ root, factor, tick? }}, got {value!r}")
    target = specs.get(_str(root, "mirror root", value["root"]).upper())
    if target is None:
        raise ConfigError(f"{root}: mirror root {value['root']!r} is not a known instrument")
    if target.months != specs[root].months:
        raise ConfigError(f"{root}: mirror {target.root} lists different months")
    tick = value.get("tick")
    return Mirror(
        spec=target,
        factor=_number(root, "factor", value["factor"]),
        tick=None if tick is None else _number(root, "tick", tick),
    )


def load_instruments(overrides: Mapping[str, Mapping[str, Any]] | None = None) -> Mapping[str, ContractSpec]:
    """Build every instrument spec: the built-in ``instruments.toml`` merged with ``overrides``.

    Args:
        overrides: ``[instruments]`` tables from ``config.toml``: root -> keys. A known root has its keys replaced
            one by one; a new root must carry every required key.

    Returns:
        Read-only mapping root (upper case) -> :class:`ContractSpec`, mirrors resolved after merging.

    Raises:
        ConfigError: On invalid metadata (unknown key, calendar or rule; bad months, template or mirror).
    """
    tables: dict[str, dict[str, Any]] = {root.upper(): dict(t) for root, t in _builtin_tables().items()}
    for root, table in (overrides or {}).items():
        if not isinstance(table, Mapping):
            raise ConfigError(f"instruments.{root} must be a table, got {table!r}")
        key = root.strip().upper()
        tables[key] = {**tables.get(key, {}), **table}
    specs = {root: _spec(root, table) for root, table in tables.items()}
    plain = dict(specs)
    for root, table in tables.items():
        if "mirror" in table:
            specs[root] = dataclasses.replace(specs[root], mirror=_mirror(root, table["mirror"], plain))
    return MappingProxyType(specs)


def get_spec(instruments: Mapping[str, ContractSpec], root: str) -> ContractSpec:
    """Look a root up (case-insensitive) in a mapping from :func:`load_instruments`.

    Args:
        instruments: The instrument mapping.
        root: Product root, e.g. ``"zs"``.

    Returns:
        The spec.

    Raises:
        ContractError: If the root is unknown.
    """
    try:
        return instruments[root.strip().upper()]
    except KeyError:
        raise ContractError(f"unknown root {root!r} (known: {', '.join(sorted(instruments))})") from None

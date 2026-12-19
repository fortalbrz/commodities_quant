"""Shared test helpers: build ContractSpec objects without instruments.toml."""

from __future__ import annotations

from typing import Any

from commodities_quant.contracts import ContractSpec, ExpiryRule, parse_months

ZS_RULE = ExpiryRule("business_days_before", day=15, n=1)


def make_spec(**kw: Any) -> ContractSpec:
    """A ZS-like spec; keyword arguments override fields (``months`` may be a month-code string).

    Returns:
        The spec.
    """
    base: dict[str, Any] = {
        "root": "ZS",
        "name": "Soybeans",
        "exchange": "CBOT",
        "calendar": "us",
        "months": "FHKNQUX",
        "expiry_rule": ZS_RULE,
        "unit": "USc/bu",
        "symbols": {"yahoo": "{root}{month}{yy}.CBT"},
        "providers": ("yahoo",),
        "position_prefix": "SB",
    }
    base.update(kw)
    if isinstance(base["months"], str):
        base["months"] = parse_months(base["months"])
    return ContractSpec(**base)

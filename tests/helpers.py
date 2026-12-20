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


def synthetic_frames(n_assets: int, n_days: int, seed: int, drift: float = 0.0) -> dict[str, Any]:
    """Continuous-style frames (``base_date, contract, price, ret, rolled``) for assets ``A00, A01, ...``.

    Weekdays from 2005-01-03; each asset rolls every 63rd row; asset ``A00`` skips every 17th weekday (a second
    calendar). Returns follow a seeded random walk with daily volatility 1 % plus ``drift``.

    Returns:
        Asset name -> frame.
    """
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2005-01-03", periods=n_days)
    out: dict[str, Any] = {}
    for i in range(n_assets):
        keep = np.ones(n_days, dtype=bool)
        if i == 0:
            keep[::17] = False
        d = days[keep]
        ret = rng.normal(drift, 0.01, len(d))
        ret[0] = np.nan
        out[f"A{i:02d}"] = pd.DataFrame(
            {
                "base_date": d,
                "contract": "X",
                "price": 100 * np.cumprod(1 + np.nan_to_num(ret)),
                "ret": ret,
                "rolled": np.arange(len(d)) % 63 == 62,
            }
        )
    return out

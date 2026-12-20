"""Annualised roll yield between two contracts of the roll cycle, from prices of one date only.

``roll_yield = ln(F_near / F_far) * 365.25 / (T_far - T_near).days`` — positive in backwardation (the curve pays to
roll forward), negative in contango. ``near`` and ``far`` follow the held cycle: ``near = held_contract(spec, t,
near)``, so a contract that has passed its roll date (in its delivery period) is never "near". A missing price gives a
NaN row (kept and counted), never a silent switch to another contract.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from commodities_quant.continuous import actual_prices
from commodities_quant.contracts import ContractSpec
from commodities_quant.errors import ContractError
from commodities_quant.rolls import held_contracts

logger = logging.getLogger(__name__)

CARRY_COLUMNS = ("base_date", "near", "far", "near_price", "far_price", "days", "roll_yield")
#: Days per year used to annualise.
DAYS_PER_YEAR = 365.25


def roll_yield(history: pd.DataFrame | None, spec: ContractSpec, near: int = 1, far: int = 2) -> pd.DataFrame:
    """Annualised roll yield per date (see the module docstring).

    Args:
        history: Actual prices (``HISTORY_COLUMNS``, or a backfill result whose backfilled rows are ignored).
        spec: The product (roll rule, cycle, maturities).
        near: Cycle depth of the near contract (>= 1; ``ContractError`` otherwise).
        far: Cycle depth of the far contract (> ``near``; ``ContractError`` otherwise).

    Returns:
        Frame with :data:`CARRY_COLUMNS`, one row per input date; empty (with the columns) when nothing is usable.
    """
    if near < 1 or far <= near:
        raise ContractError(f"need 1 <= near < far, got near={near}, far={far}")
    prices = actual_prices(history, spec)
    if prices.empty:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in CARRY_COLUMNS})
    panel = prices.pivot(index="base_date", columns="contract", values="price").sort_index()
    days = [ts.date() for ts in panel.index]
    near_codes = held_contracts(spec, days, near)
    far_codes = held_contracts(spec, days, far)

    def lookup(codes: list[str]) -> np.ndarray:
        return np.array(
            [panel.at[ts, c] if c in panel.columns else np.nan for ts, c in zip(panel.index, codes, strict=True)],
            dtype=float,
        )

    near_px, far_px = lookup(near_codes), lookup(far_codes)
    span = np.array([(spec.maturity(f) - spec.maturity(n)).days for n, f in zip(near_codes, far_codes, strict=True)])
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.log(near_px / far_px) * DAYS_PER_YEAR / span
    out = pd.DataFrame(
        {
            "base_date": panel.index,
            "near": near_codes,
            "far": far_codes,
            "near_price": near_px,
            "far_price": far_px,
            "days": span,
            "roll_yield": value,
        }
    )
    missing = int(out["roll_yield"].isna().sum())
    if missing:
        logger.warning("carry %s: %d NaN roll yield(s) (missing near or far price)", spec.root, missing)
    return out.reset_index(drop=True)

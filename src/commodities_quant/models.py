"""Plain result types shared by services (sentinel results, never raised for recoverable errors)."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd

#: Columns of a single-date curve.
CURVE_COLUMNS = ("contract", "maturity", "last_price")
#: Columns of the long (stacked) history: one row per (base_date, contract).
HISTORY_COLUMNS = ("base_date", "contract", "maturity", "last_price")


@dataclass(frozen=True)
class ContractQuote:
    """One futures contract on a base date."""

    contract: str
    maturity: dt.date
    last_price: float


@dataclass(frozen=True)
class CurveResult:
    """Outcome of a curve request: ``ok=False`` carries ``error`` and an empty frame."""

    ok: bool
    curve: pd.DataFrame
    error: str = ""


def empty_history() -> pd.DataFrame:
    """Zero-row history frame with the canonical dtypes.

    Returns:
        Empty frame with :data:`HISTORY_COLUMNS` (``base_date``/``maturity`` datetime64[ns], ``contract`` str,
        ``last_price`` float64).
    """
    return pd.DataFrame(
        {
            "base_date": pd.Series([], dtype="datetime64[ns]"),
            "contract": pd.Series([], dtype="object").astype(str),
            "maturity": pd.Series([], dtype="datetime64[ns]"),
            "last_price": pd.Series([], dtype="float64"),
        },
    )

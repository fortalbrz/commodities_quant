"""Guaranteed fallback provider: a user-supplied CSV of daily curve rows, for any product.

Required columns: ``base_date,contract,maturity,last_price`` (ISO dates, ``.`` decimal, contract codes
``<ROOT><MONTH><YY>``). One file may hold several products; each call returns the rows of the requested root only,
with maturities recomputed from the instrument's expiry rule (the file's column is not trusted).
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import pandas as pd

from commodities_quant.contracts import ContractSpec, parse_code
from commodities_quant.errors import ContractError
from commodities_quant.models import HISTORY_COLUMNS, empty_history

logger = logging.getLogger(__name__)


def _root(code: object) -> str | None:
    if not isinstance(code, str):
        return None
    try:
        return parse_code(code).root
    except ContractError:
        return None


class CsvProvider:
    """Reads a CSV dropped by the user into the long history frame (never raises on bad input)."""

    name = "csv"

    def __init__(self, path: Path | str) -> None:
        """Create the provider.

        Args:
            path: CSV file with columns ``base_date,contract,maturity,last_price``.
        """
        self.path = Path(path)

    def load(self) -> pd.DataFrame:
        """Read and normalize the whole file.

        Returns:
            Frame with ``HISTORY_COLUMNS`` sorted by (base_date, maturity), contracts upper-cased, malformed rows
            dropped (counted in the log) and duplicate (base_date, contract) keys resolved keeping the last row.
            EMPTY (logged) if the file is missing or lacks a required column.
        """
        try:
            raw = pd.read_csv(self.path, dtype=str)
        except Exception as exc:
            logger.warning("csv: cannot read %s: %s", self.path, exc)
            return empty_history()
        missing = [c for c in HISTORY_COLUMNS if c not in raw.columns]
        if missing:
            logger.warning("csv: %s lacks columns %s", self.path, missing)
            return empty_history()
        df = pd.DataFrame(
            {
                "base_date": pd.to_datetime(raw["base_date"], errors="coerce"),
                "contract": raw["contract"].str.strip().str.upper(),
                "maturity": pd.to_datetime(raw["maturity"], errors="coerce"),
                "last_price": pd.to_numeric(raw["last_price"], errors="coerce"),
            },
        )
        good = df["base_date"].notna() & df["maturity"].notna() & df["last_price"].notna()
        good &= df["contract"].map(_root).notna()
        if not good.all():
            logger.warning("csv: dropped %d malformed row(s) of %s", int((~good).sum()), self.path)
        df = df.loc[good].drop_duplicates(["base_date", "contract"], keep="last")
        df = df.astype({"base_date": "datetime64[ns]", "maturity": "datetime64[ns]", "last_price": "float64"})
        df["contract"] = df["contract"].astype(str)
        return df.sort_values(["base_date", "maturity"], kind="stable").reset_index(drop=True)

    def curve_history(self, spec: ContractSpec, start: dt.date, end: dt.date) -> pd.DataFrame:
        """Rows of ``spec`` within ``[start, end]`` (inclusive).

        Args:
            spec: The product; only contracts whose root is exactly ``spec.root`` are returned.
            start: First base date.
            end: Last base date.

        Returns:
            Long frame with ``HISTORY_COLUMNS``, maturities from ``spec``.
        """
        df = self.load()
        keep = (df["contract"].map(_root) == spec.root) & df["base_date"].between(
            pd.Timestamp(start), pd.Timestamp(end)
        )
        df = df.loc[keep].copy()
        df["maturity"] = pd.to_datetime([pd.Timestamp(spec.maturity(c)) for c in df["contract"]]).astype(
            "datetime64[ns]",
        )
        return df.sort_values(["base_date", "maturity"], kind="stable").reset_index(drop=True)

    def history(self, code: str, spec: ContractSpec) -> pd.Series:
        """Daily prices of one contract.

        Args:
            code: Contract code of ``spec``, e.g. ``"SJCH27"`` (case-insensitive).
            spec: The product.

        Returns:
            Float series indexed by base date; empty if the code is invalid, the contract absent or the file unusable.
        """
        try:
            wanted = spec.contract(code).code
        except ContractError as exc:
            logger.warning("csv: %s", exc)
            return pd.Series(dtype="float64", index=pd.DatetimeIndex([]))
        df = self.load()
        sub = df.loc[df["contract"] == wanted]
        return pd.Series(sub["last_price"].to_numpy(), index=pd.DatetimeIndex(sub["base_date"]), dtype="float64")

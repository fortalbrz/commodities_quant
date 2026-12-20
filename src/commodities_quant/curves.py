"""Curve service: builds single-date curves and stacked history of one product from a per-contract provider.

Design decisions:

* A contract appears on a base date only if the source has a close on EXACTLY that date (no
  carry-forward of older prices, which would fabricate quotes). Contracts without one are skipped.
* ``n`` bounds the number of LISTED contracts considered (:func:`listed_contracts` of the spec), so a skipped
  contract leaves a gap instead of pulling in a farther contract.
* Each contract's history is fetched at most once per service instance (empty results are cached too).
"""

from __future__ import annotations

import datetime as dt
import logging
from typing import TYPE_CHECKING

import pandas as pd

from commodities_quant.contracts import ContractSpec, listed_contracts
from commodities_quant.models import CURVE_COLUMNS, HISTORY_COLUMNS, CurveResult

if TYPE_CHECKING:  # providers.yahoo imports this module: a runtime import here is circular
    from commodities_quant.providers.base import HistorySource

logger = logging.getLogger(__name__)

DEFAULT_N = 12
DEFAULT_LOOKBACK_DAYS = 7


class CurveService:
    """Builds curves (nearest contract first) for one product from a per-contract provider."""

    def __init__(self, source: HistorySource, spec: ContractSpec) -> None:
        """Create the service.

        Args:
            source: Provider of per-contract daily history.
            spec: The product: its listing and expiry rule pick the contracts.
        """
        self._source = source
        self._spec = spec
        self._root = spec.root
        self._cache: dict[str, pd.Series] = {}

    def _series(self, code: str) -> pd.Series:
        if code not in self._cache:
            self._cache[code] = _normalize(self._source.history(code, self._spec), code)
        return self._cache[code]

    def _rows(self, base_date: dt.date, n: int) -> list[tuple[str, pd.Timestamp, float]]:
        stamp = pd.Timestamp(base_date)
        rows: list[tuple[str, pd.Timestamp, float]] = []
        for code in listed_contracts(base_date, n, self._spec):
            series = self._series(code)
            if stamp in series.index:
                rows.append((code, pd.Timestamp(self._spec.maturity(code)), float(series.loc[stamp])))
        return rows

    def get_curve(self, base_date: dt.date, n: int = DEFAULT_N) -> CurveResult:
        """Curve on ``base_date`` for the first ``n`` listed contracts priced on exactly that date.

        Args:
            base_date: Curve date.
            n: Number of listed contracts to consider (nearest first).

        Returns:
            ``CurveResult`` with ``CURVE_COLUMNS``; ``ok=False`` and an empty frame if nothing is priced.
        """
        if n <= 0:
            return CurveResult(ok=False, curve=_empty_curve(), error=f"n must be positive, got {n}")
        rows = self._rows(base_date, n)
        if not rows:
            msg = f"no {self._root} prices on {base_date.isoformat()}"
            logger.warning("curves: %s", msg)
            return CurveResult(ok=False, curve=_empty_curve(), error=msg)
        return CurveResult(ok=True, curve=_to_frame(rows, CURVE_COLUMNS))

    def latest_curve(
        self,
        today: dt.date,
        n: int = DEFAULT_N,
        max_lookback: int = DEFAULT_LOOKBACK_DAYS,
    ) -> CurveResult:
        """Most recent available curve, walking back from ``today``.

        Args:
            today: Reference date (passed in; no hidden clock).
            n: Number of listed contracts to consider.
            max_lookback: Calendar days to walk back from ``today``.

        Returns:
            First successful ``CurveResult``, or an ``ok=False`` sentinel if none is found.
        """
        for back in range(max_lookback + 1):
            day = today - dt.timedelta(days=back)
            if day.weekday() >= 5:
                continue
            res = self.get_curve(day, n)
            if res.ok:
                return res
        msg = f"no {self._root} curve within {max_lookback} days of {today.isoformat()}"
        logger.warning("curves: %s", msg)
        return CurveResult(ok=False, curve=_empty_curve(), error=msg)

    def build_history(self, start: dt.date, end: dt.date, n: int = DEFAULT_N) -> pd.DataFrame:
        """Stacked curves for every business day in ``[start, end]``.

        Args:
            start: First base date.
            end: Last base date.
            n: Number of listed contracts to consider per date.

        Returns:
            Frame with ``HISTORY_COLUMNS`` sorted by (base_date, maturity); empty (and logged) if
            nothing is available.
        """
        rows: list[tuple[pd.Timestamp, str, pd.Timestamp, float]] = []
        for day in pd.bdate_range(start, end):
            rows.extend((day, code, mat, price) for code, mat, price in self._rows(day.date(), n))
        if not rows:
            logger.warning("curves: no %s history between %s and %s", self._root, start, end)
            return _empty_history()
        return _to_frame(rows, HISTORY_COLUMNS).sort_values(["base_date", "maturity"]).reset_index(drop=True)


def _normalize(series: pd.Series, code: str) -> pd.Series:
    """Unique, sorted, date-normalized float series (a duplicated date would make ``.loc`` return a Series).

    Args:
        series: What the source returned.
        code: Contract code, for the log.

    Returns:
        Series with a tz-naive midnight ``DatetimeIndex`` and one value per date (the last one); empty when the
        source returned something unusable (logged).
    """
    try:
        idx = pd.DatetimeIndex(series.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        out = pd.Series(pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64"), index=idx.normalize())
    except Exception as exc:
        logger.warning("curves: unusable history for %s: %s", code, exc)
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([]))
    dup = out.index.duplicated(keep="last")
    if dup.any():
        logger.info("curves: %s had %d duplicated date(s); kept the last value", code, int(dup.sum()))
    return out[~dup].dropna().sort_index()


def _to_frame(rows: list, columns: tuple[str, ...]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(columns))
    for col in ("base_date", "maturity"):
        if col in df:
            df[col] = df[col].astype("datetime64[ns]")
    df["last_price"] = df["last_price"].astype("float64")
    return df


def _empty_curve() -> pd.DataFrame:
    return _to_frame([], CURVE_COLUMNS)


def _empty_history() -> pd.DataFrame:
    return _to_frame([], HISTORY_COLUMNS)

"""Provider protocols.

Every provider serves a whole product for a date range (:meth:`Provider.curve_history`), the shape bulk vendors also
have. Per-contract providers additionally serve one contract (:meth:`ContractProvider.history`), which
:class:`commodities_quant.curves.CurveService` stacks into curves. Providers take options at construction and the
:class:`ContractSpec` and dates per call; recoverable failures return empty results, never raise. A provider may
expose ``failed_dates: list[datetime.date]`` (downloads that failed during its last call).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import datetime as dt

    import pandas as pd

    from commodities_quant.contracts import ContractSpec


class Provider(Protocol):
    """Source of curve histories for any product it has symbols for."""

    name: str

    def curve_history(self, spec: ContractSpec, start: dt.date, end: dt.date) -> pd.DataFrame:
        """Stacked curves of ``spec`` between ``start`` and ``end``.

        Args:
            spec: The product.
            start: First base date.
            end: Last base date.

        Returns:
            Frame with ``HISTORY_COLUMNS``; EMPTY (logged, never an exception) when nothing is available or the
            provider has no symbol for ``spec``.
        """
        ...


class HistorySource(Protocol):
    """Anything that serves the daily history of a single contract (all :class:`CurveService` needs)."""

    def history(self, code: str, spec: ContractSpec) -> pd.Series:
        """Daily last/settle prices of one contract.

        Args:
            code: Contract code of ``spec``, e.g. ``"ZSN29"``.
            spec: The product.

        Returns:
            Float series indexed by a normalized tz-naive ``DatetimeIndex``; EMPTY (logged) on failure.
        """
        ...


class ContractProvider(Provider, HistorySource, Protocol):
    """Provider that can also serve the daily history of a single contract."""

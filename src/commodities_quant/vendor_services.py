"""Paid downloads: ask the price, compare it with a limit, and only then buy and save in the separate paid store."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from commodities_quant.errors import ConfigError
from commodities_quant.parameters import configured
from commodities_quant.providers.databento import DatabentoProvider
from commodities_quant.storage import load_history, merge_history, save_history

if TYPE_CHECKING:
    from commodities_quant.config import Settings

#: The paid store.
PAID_SOURCE = "databento"


@dataclass(frozen=True)
class PaidFetch:
    """Outcome of :func:`fetch_paid`.

    Attributes:
        root: Product.
        first: First day asked for.
        last: Last day asked for.
        usd: Price of the pieces that were not on disk.
        limit: The largest price accepted.
        status: ``quoted`` (dry run), ``refused`` (above the limit), ``empty`` (no settlement came back), ``failed``
            (the file could not be written) or ``saved``.
        rows: Rows of the stored history after a save.
        path: The history file, in the paid store.
        versus_free: Median ratio of the new prices to the free ones on common dates and contracts (None without any).
        unit_doubt: That ratio is farther from one than ``unit_tolerance``: the units probably differ.
    """

    root: str
    first: dt.date
    last: dt.date
    usd: float
    limit: float
    status: str
    path: Path
    rows: int = 0
    versus_free: float | None = None
    unit_doubt: bool = False


def _defaults(settings: Settings) -> Mapping[str, Any]:
    return settings.parameters[PAID_SOURCE]


def paid_provider(settings: Settings) -> DatabentoProvider:
    """The paid provider, with its pieces kept in the paid store.

    Args:
        settings: Configuration.

    Returns:
        The provider; no key is needed until it is used.
    """
    return DatabentoProvider(
        settings.with_source("databento").data_dir / "raw", settle_days=_defaults(settings)["settle_days"]
    )


@configured(PAID_SOURCE)
def fetch_paid(
    settings: Settings,
    root: str,
    start: dt.date | None = None,
    end: dt.date | None = None,
    max_usd: float = 5.0,
    days: int = 400,
    dry_run: bool = False,
    provider: DatabentoProvider | None = None,
    today: dt.date | None = None,
) -> PaidFetch:
    """Price a Databento download and, within the limit, buy it and merge it into the paid store.

    Args:
        settings: Configuration, with either source.
        root: A CBOT, CME, NYMEX or COMEX root.
        start: First day (default: ``settle_days`` before the last stored day, for late final prices, else ``days``
            back).
        end: Last day (default: ``today``).
        max_usd: Buy nothing above this price. Like ``days``, ``settle_days`` and ``unit_tolerance``, its default comes
            from ``[parameters.databento]`` of the configuration.
        days: Days fetched when nothing is stored and no start is given.
        dry_run: Only ask the price.
        provider: The provider (default: :func:`paid_provider`).
        today: Current date (default: the system's).

    Returns:
        The outcome. Errors of the vendor's client pass through.

    Raises:
        ConfigError: On a negative limit, a start after the end, a missing key or a product of another exchange.
    """
    if not (np.isfinite(max_usd) and max_usd >= 0):
        raise ConfigError(f"max_usd must be a number >= 0, got {max_usd}")
    paid = settings.with_source("databento")
    spec = paid.spec(root)
    path = paid.history_path(spec.root)
    stored = load_history(path)
    last = end or today or dt.date.today()
    if start is None:
        back = (
            stored["base_date"].max().date() - dt.timedelta(days=_defaults(settings)["settle_days"])
            if not stored.empty
            else None
        )
        start = back or last - dt.timedelta(days=days)
    if start > last:
        raise ConfigError(f"start {start} is after end {last}")
    source = provider if provider is not None else paid_provider(settings)
    quote = source.quote(spec, start, last)
    run = PaidFetch(spec.root, start, last, quote.usd, max_usd, "quoted", path)
    if dry_run:
        return run
    if not 0 <= quote.usd <= max_usd:  # also refuses a price that is not a number
        return replace(run, status="refused")
    new = source.download(spec, quote.pieces, start, last)
    if new.empty:
        return replace(run, status="empty")
    merged = merge_history(stored, new)
    status = "saved" if save_history(merged, path) else "failed"
    both = new.merge(load_history(settings.with_source("free").history_path(spec.root)), on=["base_date", "contract"])
    ratio = float(np.median(both["last_price_x"] / both["last_price_y"])) if len(both) else None
    doubt = ratio is not None and abs(ratio - 1) > _defaults(settings)["unit_tolerance"]
    return replace(run, status=status, rows=len(merged), versus_free=ratio, unit_doubt=doubt)

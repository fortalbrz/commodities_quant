"""Services over the public data store: download a source into ``<data_dir>/exogenous`` and read it back.

Re-exported by :mod:`commodities_quant.services`. Only :func:`fetch_public` touches the network.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError, DataNotFoundError
from commodities_quant.exogenous import cot_signal
from commodities_quant.public_data import COT_FIRST, STORE_COLUMNS, HttpClient, cot_table, fetch_cot, merge_vintages
from commodities_quant.storage import load_frame, save_frame

if TYPE_CHECKING:
    from commodities_quant.config import Settings
    from commodities_quant.panel import AssetPanel

#: Sources of :func:`fetch_public`.
PUBLIC_SOURCES = ("cot",)
#: Days re-read before the last stored observation, so late revisions are seen.
REFRESH_DAYS = 60
#: Backtest signals read from the stored COT -> its pressure column.
COT_SIGNALS = {"hedging": "hedging", "speculative": "speculative"}


@dataclass(frozen=True)
class PublicRun:
    """Outcome of :func:`fetch_public`.

    Attributes:
        source: The source.
        path: The store.
        start: First observation date asked for.
        end: Last observation date asked for.
        added: New observations.
        revised: Observations whose value changed since the last download.
        last: Latest stored observation (None when the store is empty).
        errors: One line per failure; when there is one, the store was not changed.
    """

    source: str
    path: Path
    start: dt.date
    end: dt.date
    added: int
    revised: int
    last: pd.Timestamp | None
    errors: tuple[str, ...]


def _source(source: str) -> str:
    name = source.strip().lower()
    if name not in PUBLIC_SOURCES:
        raise ConfigError(f"unknown source {source!r}; expected one of {', '.join(PUBLIC_SOURCES)}")
    return name


def _load_store(path: Path) -> pd.DataFrame:
    store = load_frame(path, STORE_COLUMNS)
    if store.empty and path.exists():
        raise ConfigError(f"{path} is not a readable vintage store; move it away to start again")
    return store


def fetch_public(
    settings: Settings,
    source: str,
    start: dt.date | None = None,
    end: dt.date | None = None,
    client: HttpClient | None = None,
    today: dt.date | None = None,
) -> PublicRun:
    """Download a public source and merge it into its store.

    Args:
        settings: Configuration; ``cot`` covers every instrument with a ``cftc`` code.
        source: One of :data:`PUBLIC_SOURCES`.
        start: First observation date (default: 60 days before the last stored one, or the whole history).
        end: Last observation date (default: today).
        client: HTTP client (default: a new one).
        today: Day of the download (default: the local date).

    Returns:
        The outcome. A failed download leaves the store as it was.

    Raises:
        ConfigError: Unknown source, ``start`` after ``end``, no instrument to cover, or an unreadable store.
    """
    name = _source(source)
    day = today if today is not None else dt.date.today()
    path = settings.public_path(name)
    store = _load_store(path)
    last = end if end is not None else day
    first = start
    if first is None:
        first = COT_FIRST if store.empty else store["observed"].max().date() - dt.timedelta(days=REFRESH_DAYS)
    codes = sorted({spec.cftc for spec in settings.instruments.values() if spec.cftc})
    if not codes:
        raise ConfigError("no instrument has a cftc code")
    stored_codes = set(store["series"].str.split(":").str[0])
    if start is None and not set(codes) <= stored_codes:
        first = COT_FIRST  # a product added later needs its whole history
    got = fetch_cot(codes, first, last, client if client is not None else HttpClient())
    errors = got.errors
    added = revised = 0
    if not errors:
        merged, added, revised = merge_vintages(store, got.frame, day)
        if added or revised:
            if save_frame(merged, path):
                store = merged
            else:
                errors, added, revised = (f"could not save {path}",), 0, 0
    seen = None if store.empty else pd.Timestamp(store["observed"].max())
    return PublicRun(name, path, first, last, added, revised, seen, errors)


def public_store(settings: Settings, source: str) -> pd.DataFrame:
    """The stored vintages of a source.

    Args:
        settings: Configuration.
        source: One of :data:`PUBLIC_SOURCES`.

    Returns:
        Frame ``series, observed, vintage, value, reconstructed``. ``DataNotFoundError`` when nothing is stored.
    """
    name = _source(source)
    store = _load_store(settings.public_path(name))
    if store.empty:
        raise DataNotFoundError(f"no stored {name} data; run `commodities-quant fetch-data {name}`")
    return store


def cot_frame(settings: Settings) -> pd.DataFrame:
    """The stored COT, one row per market and report, first published values (see ``public_data.cot_table``).

    Args:
        settings: Configuration.

    Returns:
        The frame. ``DataNotFoundError`` when nothing is stored.
    """
    return cot_table(public_store(settings, "cot"))


def cot_score(settings: Settings, panel: AssetPanel, name: str, window: int) -> pd.DataFrame:
    """Score of the ``hedging`` or ``speculative`` backtest signal on a panel, from the stored COT.

    Args:
        settings: Configuration.
        panel: The assets.
        name: Key of :data:`COT_SIGNALS`.
        window: Weeks ranked.

    Returns:
        Score frame in [-1, 1]; NaN for spreads and for roots without a ``cftc`` code.

    Raises:
        ConfigError: When no asset of the panel has a ``cftc`` code.
    """
    markets = {
        str(a): settings.instruments[a].cftc
        for a in panel.pnl.columns
        if a in settings.instruments and settings.instruments[a].cftc
    }
    if not markets:
        raise ConfigError(f"signal {name!r} needs roots covered by the CFTC report (a cftc code in `instruments`)")
    return cot_signal(cot_frame(settings), panel, markets, column=COT_SIGNALS[name], window=window).astype(np.float64)

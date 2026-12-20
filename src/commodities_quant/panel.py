"""Asset panel: the one input shape of signals and backtests (date x asset unit pnl, rolled and traded masks).

An asset is a root (a :func:`commodities_quant.continuous.continuous_series` frame, unit pnl = ``ret`` per unit of
notional, kind ``"return"``) or a spread (a :func:`commodities_quant.spreads.spread_series` frame, unit pnl = ``pnl``
per package in the spread's unit, kind ``"price"``). The index is the sorted union of the assets' dates. ``traded``
tells a market holiday (False: no row) from a data gap (True with a NaN pnl).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AssetPanel:
    """Unit pnl, rolled and traded masks of several assets on one date index.

    Attributes:
        pnl: Date x asset unit pnl (NaN where the asset has no row or a data gap).
        rolled: Date x asset, True where the asset's held contract/package switches at that close.
        traded: Date x asset, True where the asset has a row (its market was open).
        kinds: Asset -> ``"return"`` (roots) or ``"price"`` (spreads).
    """

    pnl: pd.DataFrame
    rolled: pd.DataFrame
    traded: pd.DataFrame
    kinds: Mapping[str, str]


def _column(name: str, frame: pd.DataFrame | None) -> tuple[pd.DataFrame, str] | None:
    if frame is None or frame.empty:
        logger.warning("asset %s: no data; skipped", name)
        return None
    found = [(c, k) for c, k in (("ret", "return"), ("pnl", "price")) if c in frame.columns]
    if not found or "base_date" not in frame.columns:
        logger.warning("asset %s: frame has neither base_date+ret nor base_date+pnl columns; skipped", name)
        return None
    col, kind = found[0]
    rows = pd.DataFrame(
        {
            "base_date": pd.to_datetime(frame["base_date"]).to_numpy(),
            "pnl": pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float),
            "rolled": frame["rolled"].fillna(False).astype(bool).to_numpy()
            if "rolled" in frame.columns
            else np.zeros(len(frame), dtype=bool),
        }
    )
    dups = int(rows["base_date"].duplicated(keep="last").sum())
    if dups:
        logger.warning("asset %s: %d duplicate date(s); kept the last row of each", name, dups)
        rows = rows.drop_duplicates("base_date", keep="last")
    return rows.set_index("base_date").sort_index(), kind


def asset_panel(frames: Mapping[str, pd.DataFrame | None]) -> AssetPanel:
    """Build the panel from continuous or spread frames.

    Args:
        frames: Asset name -> continuous frame (``ret``) or spread frame (``pnl``); bad or empty frames are logged and
            skipped.

    Returns:
        The panel (no columns when every frame was skipped).
    """
    parts: dict[str, pd.DataFrame] = {}
    kinds: dict[str, str] = {}
    for name, frame in frames.items():
        got = _column(name, frame)
        if got is not None:
            parts[name], kinds[name] = got
    index = pd.DatetimeIndex(sorted(set().union(*(p.index for p in parts.values()))), name="base_date")
    pnl = pd.DataFrame({n: p["pnl"].reindex(index) for n, p in parts.items()}, index=index)
    rolled = pd.DataFrame({n: p["rolled"].reindex(index, fill_value=False) for n, p in parts.items()}, index=index)
    traded = pd.DataFrame({n: index.isin(p.index) for n, p in parts.items()}, index=index)
    return AssetPanel(pnl, rolled.astype(bool), traded.astype(bool), MappingProxyType(kinds))


def own_index(traded: pd.DataFrame) -> dict[str, np.ndarray]:
    """Row positions where each asset traded.

    Args:
        traded: Date x asset mask.

    Returns:
        Asset -> sorted row positions.
    """
    return {str(c): np.flatnonzero(traded[c].to_numpy(dtype=bool)) for c in traded.columns}


def carry_index(traded: np.ndarray) -> np.ndarray:
    """For each ``(t, i)``, the row of asset ``i``'s last traded row at or before ``t`` (-1 before the first).

    Args:
        traded: Boolean array ``(T, N)``.

    Returns:
        Integer array ``(T, N)``.
    """
    rows = np.where(traded, np.arange(traded.shape[0])[:, None], -1)
    return np.maximum.accumulate(rows, axis=0)


def carry_untraded(frame: pd.DataFrame, traded: pd.DataFrame) -> pd.DataFrame:
    """Replace each value on a non-traded row by the value of the asset's last traded row.

    Values on traded rows (NaN included) are unchanged; rows before an asset's first traded row are NaN.

    Args:
        frame: Date x asset values, aligned with ``traded``.
        traded: Date x asset mask.

    Returns:
        A new frame.
    """
    idx = carry_index(traded.reindex_like(frame).fillna(False).to_numpy(dtype=bool))
    values = frame.to_numpy(dtype=float)
    out = np.take_along_axis(values, np.maximum(idx, 0), axis=0)
    out[idx < 0] = np.nan
    return pd.DataFrame(out, index=frame.index, columns=frame.columns)

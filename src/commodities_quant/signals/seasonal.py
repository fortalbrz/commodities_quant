"""Seasonal signal: the mean per-year unit pnl of the next session's bucket, over strictly earlier years."""

from __future__ import annotations

import numpy as np
import pandas as pd

from commodities_quant.panel import AssetPanel
from commodities_quant.seasonality import _expanding_table, _keys, lookup_expanding


def seasonal_signal(panel: AssetPanel, by: str = "month", min_years: int = 3) -> pd.DataFrame:
    """For each ``t``, the expanding seasonal mean of the bucket of ``t + 1`` weekday (pandas ``BDay``).

    The bucket's mean uses only years strictly before the next session's year, all complete by ``t``. Exchange
    holidays are ignored for "next session", which only matters at a bucket edge.

    Args:
        panel: The assets.
        by: ``"month"``, ``"week"`` (ISO) or ``"dayofyear"``.
        min_years: Earlier years required (NaN before).

    Returns:
        Score frame on the panel (NaN on non-traded rows).
    """
    out = pd.DataFrame(np.nan, index=panel.pnl.index, columns=panel.pnl.columns)
    for asset in panel.pnl.columns:
        own = panel.pnl[asset][panel.traded[asset]]
        known = _expanding_table(own, by, min_years)
        nxt = pd.DatetimeIndex(own.index) + pd.offsets.BDay(1)
        years, buckets = _keys(nxt, by)
        out.loc[own.index, asset] = lookup_expanding(known, buckets, years)
    return out

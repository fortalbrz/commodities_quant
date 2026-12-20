"""Carry signal: each root's annualised roll yield, optionally averaged over trailing own trading rows."""

from __future__ import annotations

import logging
from collections.abc import Mapping

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.panel import AssetPanel
from commodities_quant.signals._windows import per_asset, rolling_mean

logger = logging.getLogger(__name__)


def carry_signal(roll_yields: Mapping[str, pd.DataFrame], panel: AssetPanel, window: int = 1) -> pd.DataFrame:
    """Roll yield per asset on the panel's traded rows (no fill), trailing mean over ``window`` own rows.

    Args:
        roll_yields: Asset -> :func:`commodities_quant.carry.roll_yield` frame (``base_date``, ``roll_yield``).
        panel: The assets.
        window: Trailing rows averaged (>= 1).

    Returns:
        Score frame on the panel; NaN for assets without a frame (spreads, typically; logged).

    Raises:
        ConfigError: If ``window < 1``.
    """
    if window < 1:
        raise ConfigError(f"window must be >= 1, got {window}")
    raw = pd.DataFrame(np.nan, index=panel.pnl.index, columns=panel.pnl.columns)
    missing = []
    for asset in panel.pnl.columns:
        frame = roll_yields.get(asset)
        if frame is None or frame.empty:
            missing.append(asset)
            continue
        unique = frame.drop_duplicates("base_date", keep="last")
        series = unique.set_index(pd.to_datetime(unique["base_date"]))
        raw[asset] = pd.to_numeric(series["roll_yield"], errors="coerce").reindex(raw.index)
    if missing:
        logger.warning("carry: no roll yield for %s; NaN scores", ", ".join(map(str, missing)))
    return per_asset(raw, panel.traded, lambda x: rolling_mean(x, window, np))

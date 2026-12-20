"""Time-series momentum: the sum of unit pnl over a trailing window that skips the most recent rows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.panel import AssetPanel
from commodities_quant.signals._windows import per_asset, rolling_sum, shift


def check_momentum(lookback: int, skip: int) -> None:
    """Validate momentum parameters.

    Args:
        lookback: Rows of the window, counted back from ``t`` (>= 1).
        skip: Most recent rows left out (``0 <= skip < lookback``).

    Raises:
        ConfigError: On an invalid combination.
    """
    if lookback < 1:
        raise ConfigError(f"lookback must be >= 1, got {lookback}")
    if not 0 <= skip < lookback:
        raise ConfigError(f"skip must satisfy 0 <= skip < lookback, got skip={skip}, lookback={lookback}")


def momentum(panel: AssetPanel, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """Sum of unit pnl over the ``lookback - skip`` own trading rows ending ``skip`` rows before ``t``.

    Args:
        panel: The assets.
        lookback: Window length back from ``t`` (rows of each asset's own calendar).
        skip: Most recent rows left out (short-term reversal).

    Returns:
        Score frame on the panel (NaN on non-traded rows and with < 80 % finite values in the window).
    """
    check_momentum(lookback, skip)

    def fn(u: np.ndarray) -> np.ndarray:
        return shift(rolling_sum(u, lookback - skip, np), skip, np)

    return per_asset(panel.pnl, panel.traded, fn)

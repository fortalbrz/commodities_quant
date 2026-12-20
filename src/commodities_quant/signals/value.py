"""Value: the point-in-time cumulative unit pnl against its average about ``lookback`` rows earlier."""

from __future__ import annotations

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.panel import AssetPanel
from commodities_quant.signals._windows import per_asset, rolling_mean, rolling_sum, shift


def value(panel: AssetPanel, lookback: int = 1260, half_window: int = 63) -> pd.DataFrame:
    """``mean(cum[t-lookback-h .. t-lookback+h]) - cum[t]``, ``cum`` = cumulative sum of the finite unit pnl.

    Positive means the asset is cheap against where it was about ``lookback`` rows ago. ``cum`` only uses data up
    to each row (adjusted price levels would not: they change when later data arrives). A missing return adds
    nothing to ``cum``, so an isolated gap does not flatten the score; NaN when fewer than 80 % of the last
    ``lookback`` returns are finite.

    Args:
        panel: The assets.
        lookback: Rows back to the reference window's centre (own calendar).
        half_window: Half-width ``h`` of the reference window (``0 <= h < lookback``).

    Returns:
        Score frame on the panel.

    Raises:
        ConfigError: On invalid parameters.
    """
    if not 0 <= half_window < lookback:
        raise ConfigError(f"half_window must satisfy 0 <= half_window < lookback, got {half_window}, {lookback}")

    def fn(u: np.ndarray) -> np.ndarray:
        finite = np.isfinite(u)
        cum = np.cumsum(np.where(finite, u, 0.0))  # defined on gap rows too: a gap adds nothing
        enough = np.isfinite(rolling_sum(np.where(finite, 1.0, np.nan), lookback, np))  # 80 % finite over lookback
        out = shift(rolling_mean(cum, 2 * half_window + 1, np), lookback - half_window, np) - cum
        return np.where(enough, out, np.nan)

    return per_asset(panel.pnl, panel.traded, fn)

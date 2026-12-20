"""Statistical commodity factors: skewness and idiosyncratic volatility (both: lower is better, so the score is negated).

Skewness: assets with negative return skewness earn a premium for bearing crash risk. Idiosyncratic volatility: assets
whose volatility is not explained by the commodity market earn less. Both use trailing windows of the unit pnl.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.panel import AssetPanel
from commodities_quant.signals._windows import min_count, per_asset

logger = logging.getLogger(__name__)


def _check(window: int) -> None:
    if window < 3:
        raise ConfigError(f"window must be >= 3, got {window}")


def skewness(panel: AssetPanel, window: int = 252) -> pd.DataFrame:
    """Minus the trailing sample skewness of each asset's unit pnl over its last ``window`` own trading rows.

    Args:
        panel: The assets.
        window: Rows (>= 3); a window needs 80 % finite values.

    Returns:
        Score frame on the panel (high = more negative skew = more crash risk to be paid for).
    """
    _check(window)

    def fn(u: np.ndarray) -> np.ndarray:
        return -pd.Series(u).rolling(window, min_periods=min_count(window)).skew().to_numpy()

    return per_asset(panel.pnl, panel.traded, fn)


def idio_vol(panel: AssetPanel, window: int = 252) -> pd.DataFrame:
    """Minus the volatility of each root's residual against the equal-weighted market of the other roots.

    Over the trailing ``window`` panel rows, ``beta = cov(r, m) / var(m)`` with ``m`` the row mean of the other roots'
    returns, and the residual variance is ``var(r) - beta cov(r, m)``. Spreads (price-unit pnl) are left out: their
    units are not returns.

    Args:
        panel: The assets.
        window: Rows (>= 3); a window needs 80 % finite values.

    Returns:
        Score frame on the panel (NaN for spreads, for a panel with fewer than two roots, and on non-traded rows).
    """
    _check(window)
    out = pd.DataFrame(np.nan, index=panel.pnl.index, columns=panel.pnl.columns)
    roots = [c for c in panel.pnl.columns if panel.kinds.get(c) == "return"]
    if len(roots) < len(panel.pnl.columns):
        logger.info("idio_vol: spreads (price-unit pnl) left out")
    if len(roots) < 2:
        logger.warning("idio_vol: needs at least two roots, got %d; NaN scores", len(roots))
        return out
    r = panel.pnl[roots]
    mc = min_count(window)
    for asset in roots:
        market = r.drop(columns=asset).mean(axis=1)
        x = r[asset]
        roll = x.rolling(window, min_periods=mc)
        cov = roll.cov(market)
        var_m = market.rolling(window, min_periods=mc).var()
        resid = (roll.var() - cov**2 / var_m).clip(lower=0.0)
        out[asset] = (-(resid**0.5)).where(panel.traded[asset])
    return out

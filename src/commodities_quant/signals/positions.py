"""Position rules: scores to positions (sign, cross-sectional rank, risk adjustment, volatility targeting)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.panel import AssetPanel, carry_untraded
from commodities_quant.performance import PERIODS_PER_YEAR
from commodities_quant.signals._windows import per_asset, rolling_std


def ts_sign(score: pd.DataFrame) -> pd.DataFrame:
    """Sign of each score (+1, -1, 0); NaN stays NaN.

    Args:
        score: Score frame.

    Returns:
        A new frame.
    """
    return pd.DataFrame(np.sign(score.to_numpy(dtype=float)), index=score.index, columns=score.columns)


def cs_rank(score: pd.DataFrame, panel: AssetPanel) -> pd.DataFrame:
    """Per date, ranks of the finite scores mapped linearly to [-1, 1] and demeaned; < 2 scores -> all NaN.

    An asset whose market is closed that day keeps its last score in the ranking (so another market's holiday does
    not move the open assets' ranks) and gets NaN itself (its position is carried). Scores of different units
    (roots vs spreads) should go through :func:`risk_adjust` first.

    Args:
        score: Score frame on the panel.
        panel: The assets (its ``traded`` mask).

    Returns:
        A new frame.
    """
    traded = panel.traded.reindex(index=score.index, columns=score.columns).fillna(True).astype(bool)
    carried = carry_untraded(score, traded)
    ranks = carried.rank(axis=1, method="average")
    n = carried.notna().sum(axis=1)
    ok = n >= 2
    scaled = (ranks.sub(1.0)).mul(2.0).div((n - 1).where(ok), axis=0).sub(1.0)
    out = scaled.sub(scaled.mean(axis=1), axis=0)
    return out.where(ok, axis=0).where(traded)


def rolling_sigma(panel: AssetPanel, window: int = 60) -> pd.DataFrame:
    """Daily standard deviation of unit pnl over the last ``window`` own trading rows (80 % finite).

    Args:
        panel: The assets.
        window: Rows (>= 2).

    Returns:
        Frame on the panel.

    Raises:
        ConfigError: If ``window < 2``.
    """
    if window < 2:
        raise ConfigError(f"window must be >= 2, got {window}")
    return per_asset(panel.pnl, panel.traded, lambda u: rolling_std(u, window, np))


def _positive(sigma: pd.DataFrame) -> pd.DataFrame:
    return sigma.where(sigma > 0)


def risk_adjust(score: pd.DataFrame, panel: AssetPanel, window: int = 60) -> pd.DataFrame:
    """``score / sigma``: makes scores of assets in different units comparable before :func:`cs_rank`.

    Args:
        score: Score frame on the panel.
        panel: The assets.
        window: Volatility window (rows).

    Returns:
        A new frame (NaN where sigma is NaN or zero).
    """
    return score.reindex_like(panel.pnl) / _positive(rolling_sigma(panel, window))


def vol_target(raw: pd.DataFrame, panel: AssetPanel, target: float = 0.10, window: int = 60) -> pd.DataFrame:
    """``raw / (sigma * sqrt(252)) * target / n_active``: equal risk per active asset.

    ``target`` is each asset's annual volatility before the equal split, so the book's volatility is at most
    ``target`` (equal only when the assets are perfectly correlated). ``n_active`` counts, per row, the assets
    whose position (carried over their market's holidays) is finite, so another market's holiday does not resize a
    position.

    Args:
        raw: Raw positions (e.g. :func:`ts_sign` of a score) on the panel.
        panel: The assets.
        target: Annual volatility per asset (> 0).
        window: Volatility window (rows).

    Returns:
        Position frame (NaN on non-traded rows and where sigma is undefined: flat).

    Raises:
        ConfigError: If ``target <= 0``.
    """
    if not target > 0:
        raise ConfigError(f"target must be > 0, got {target}")
    sigma = _positive(rolling_sigma(panel, window))
    scaled = raw.reindex_like(panel.pnl) / (sigma * math.sqrt(PERIODS_PER_YEAR)) * target
    n_active = carry_untraded(scaled, panel.traded).notna().sum(axis=1)
    return scaled.div(n_active.where(n_active > 0), axis=0)

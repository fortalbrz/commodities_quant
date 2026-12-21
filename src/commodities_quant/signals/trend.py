"""Trend ensemble in the style of Carver's *Systematic Trading*: EWMAC rules, scaled and combined.

Each rule is ``(EWMA_fast - EWMA_slow) / sigma`` of the cumulative unit pnl (the price proxy of the panel). Rules are
rescaled so their mean absolute value is 10 (the scale is the expanding pooled mean of ``|rule|`` up to ``t``: no
fixed table, no look-ahead), capped at +-``cap`` and averaged. The average of imperfectly correlated forecasts has a
smaller scale than its parts, which the forecast-diversification multiplier (FDM, ``1 / sqrt(w' H w)`` for the
expanding pooled correlation ``H`` of the rule forecasts, capped at 2.5) restores. Positions: ``vol_target(forecast /
10, panel)``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.panel import AssetPanel
from commodities_quant.signals.positions import rolling_sigma

logger = logging.getLogger(__name__)

DEFAULT_SPEEDS = ((8, 32), (16, 64), (32, 128), (64, 256))
#: Target mean absolute forecast, the cap of the FDM and the rows an expanding estimate needs.
TARGET_ABS = 10.0
FDM_CAP = 2.5
MIN_ROWS = 252


@dataclass(frozen=True)
class TrendForecast:
    """The ensemble.

    Attributes:
        forecast: Combined, FDM-scaled forecast on the panel, capped at +-``cap``.
        fdm: The multiplier per row (NaN until the expanding estimate exists).
        rules: Rule name (``ewmac_fast_slow``) -> scaled and capped forecast of that rule.
    """

    forecast: pd.DataFrame
    fdm: pd.Series
    rules: dict[str, pd.DataFrame]


def _check(speeds: tuple[tuple[int, int], ...], cap: float) -> None:
    if not speeds or len(set(speeds)) < len(speeds) or any(not 1 <= f < s for f, s in speeds):
        raise ConfigError(f"speeds must be distinct (fast, slow) pairs with 1 <= fast < slow, got {speeds}")
    if not cap > 0:
        raise ConfigError(f"cap must be > 0, got {cap}")


def _rule(panel: AssetPanel, price: pd.DataFrame, sigma: pd.DataFrame, fast: int, slow: int) -> pd.DataFrame:
    gap = price.ewm(span=fast, adjust=False).mean() - price.ewm(span=slow, adjust=False).mean()
    raw = gap / sigma.where(sigma > 0)
    raw = raw.where(panel.traded)
    raw.iloc[: slow - 1] = np.nan  # the slow average is not formed yet
    return raw


def trend_ensemble(
    panel: AssetPanel,
    speeds: tuple[tuple[int, int], ...] = DEFAULT_SPEEDS,
    vol_window: int = 60,
    cap: float = 20.0,
) -> TrendForecast:
    """EWMAC rules at several speeds, scaled to a mean absolute forecast of 10, capped and combined with the FDM.

    Args:
        panel: The assets.
        speeds: ``(fast, slow)`` spans in rows, ``1 <= fast < slow``.
        vol_window: Rows of the volatility that normalises the rules.
        cap: Largest absolute forecast.

    Returns:
        The ensemble (all NaN while fewer than ``MIN_ROWS`` rows exist). Invalid ``speeds`` (not distinct pairs with
        ``1 <= fast < slow``) or ``cap <= 0`` raise ``ConfigError``.
    """
    _check(speeds, cap)
    price = panel.pnl.fillna(0.0).cumsum()
    sigma = rolling_sigma(panel, vol_window)
    raws = {f"ewmac_{f}_{s}": _rule(panel, price, sigma, f, s) for f, s in speeds}
    rules: dict[str, pd.DataFrame] = {}
    for name, raw in raws.items():
        cells = raw.abs().notna().sum(axis=1).cumsum()
        rows = raw.abs().notna().any(axis=1).astype(int).cumsum()
        total = raw.abs().sum(axis=1).cumsum()
        scale = TARGET_ABS * cells / total.where(total > 0)  # 10 / expanding pooled mean |rule|
        rules[name] = (raw.mul(scale.where(rows >= MIN_ROWS), axis=0)).clip(-cap, cap)
    stack = np.stack([r.to_numpy(dtype=float) for r in rules.values()], axis=-1)  # (T, N, R)
    k = stack.shape[-1]
    # Only the cells where every rule exists: the slow rules start months later, and a correlation built from each
    # rule's own longer history would be biased towards zero (an inflated multiplier).
    common = np.isfinite(stack).all(axis=-1)[:, :, None, None]
    prod = np.where(common, stack[:, :, :, None] * stack[:, :, None, :], 0.0).sum(axis=1)  # (T, R, R)
    cum = np.cumsum(prod, axis=0)
    diag = np.sqrt(np.einsum("tii->ti", cum))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cum / (diag[:, :, None] * diag[:, None, :])
        fdm = 1.0 / np.sqrt(corr.sum(axis=(1, 2)) / k**2)
    fdm = np.minimum(fdm, FDM_CAP)
    fdm_series = pd.Series(fdm, index=panel.pnl.index, name="fdm")
    fdm_series = fdm_series.where(np.isfinite(fdm_series))
    mean_rule = np.mean(stack, axis=-1)  # NaN unless every rule is formed
    combined = pd.DataFrame(mean_rule, index=panel.pnl.index, columns=panel.pnl.columns)
    forecast = combined.mul(fdm_series, axis=0).clip(-cap, cap)
    if forecast.isna().all().all():
        logger.warning("trend_ensemble: fewer than %d usable rows; the forecast is NaN", MIN_ROWS)
    return TrendForecast(forecast, fdm_series, rules)

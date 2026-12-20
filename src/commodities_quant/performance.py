"""Performance statistics of a backtest, annualised over :data:`PERIODS_PER_YEAR` sessions.

Statistics start at each run's first row with a non-zero held position (warm-up excluded). Returns are additive
(a fully collateralised, daily-rebalanced book), so the drawdown is measured on the cumulative sum of net returns.
:func:`_stats` computes everything on ``xp`` arrays ``(P, T)``, for one run or a parameter sweep.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.backend import to_numpy
from commodities_quant.backtest import BacktestResult

logger = logging.getLogger(__name__)

#: Sessions per year used to annualise.
PERIODS_PER_YEAR = 252

STAT_FIELDS = (
    "n_days",
    "ann_return",
    "ann_vol",
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
    "hit_rate",
    "skew",
    "turnover",
    "cost_drag",
)


@dataclass(frozen=True)
class PerformanceStats:
    """Annualised statistics of one backtest (NaN where undefined).

    Attributes:
        n_days: Rows from the first held position on.
        ann_return: Mean daily net x 252.
        ann_vol: Daily standard deviation (ddof 1) x sqrt(252).
        sharpe: ``ann_return / ann_vol``.
        sortino: ``ann_return`` over the annualised downside deviation (root mean square of negative days).
        max_drawdown: Largest fall of the cumulative net from its running peak (peak floored at 0), positive.
        calmar: ``ann_return / max_drawdown``.
        hit_rate: Share of days with a positive net.
        skew: Adjusted Fisher-Pearson skewness (pandas ``Series.skew``).
        turnover: Mean daily units traded x 252 (roll trades included); NaN for a bare net Series.
        cost_drag: Mean daily cost x 252 (gross minus net annual return); NaN for a bare net Series.
    """

    n_days: int
    ann_return: float
    ann_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    hit_rate: float
    skew: float
    turnover: float
    cost_drag: float


def cummax(x: Any, xp: ModuleType) -> Any:
    """Running maximum along the last axis (log-step scan; CuPy lacks ``maximum.accumulate``).

    Args:
        x: Array ``(..., T)``.
        xp: Array module.

    Returns:
        Array like ``x``.
    """
    out = xp.array(x, dtype=xp.float64, copy=True)
    k = 1
    while k < out.shape[-1]:
        shifted = xp.concatenate([xp.full((*out.shape[:-1], k), -xp.inf), out[..., :-k]], axis=-1)
        out = xp.maximum(out, shifted)
        k *= 2
    return out


def _safe_div(a: Any, b: Any, xp: ModuleType) -> Any:
    ok = xp.isfinite(b) & (b > 0)
    return xp.where(ok, a / xp.where(ok, b, 1.0), xp.nan)


def _stats(net: Any, turnover: Any, cost: Any, start: Any, xp: ModuleType) -> dict[str, Any]:
    """Statistics of ``P`` runs at once.

    Args:
        net: Daily net ``(P, T)``.
        turnover: Daily units traded ``(P, T)`` (NaN rows give a NaN statistic).
        cost: Daily cost ``(P, T)``.
        start: First row of each run ``(P,)`` (``T`` or more = no held row).
        xp: Array module.

    Returns:
        Field -> array ``(P,)`` for every name in :data:`STAT_FIELDS`.
    """
    t = xp.arange(net.shape[-1])
    mask = (t[None, :] >= start[:, None]) & xp.isfinite(net)
    r = xp.where(mask, net, 0.0)
    n = mask.sum(axis=-1).astype(xp.float64)
    enough = n >= 2
    nn = xp.where(enough, n, 2.0)
    mean = r.sum(axis=-1) / nn
    dev = xp.where(mask, net - mean[:, None], 0.0)
    m2 = (dev**2).sum(axis=-1) / nn
    std = xp.sqrt((dev**2).sum(axis=-1) / (nn - 1.0))
    m3 = (dev**3).sum(axis=-1) / nn
    downside = xp.sqrt((xp.minimum(r, 0.0) ** 2).sum(axis=-1) / nn)
    cum = xp.cumsum(r, axis=-1)
    peak = xp.maximum(cummax(cum, xp), 0.0)
    max_dd = (peak - cum).max(axis=-1)
    ann_return = PERIODS_PER_YEAR * mean
    ann_vol = std * math.sqrt(PERIODS_PER_YEAR)
    g1 = _safe_div(m3, m2**1.5, xp)
    skew = xp.where(n >= 3, g1 * xp.sqrt(nn * (nn - 1.0)) / xp.where(n >= 3, nn - 2.0, 1.0), xp.nan)
    out = {
        "n_days": n,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": _safe_div(ann_return, ann_vol, xp),
        "sortino": _safe_div(ann_return, downside * math.sqrt(PERIODS_PER_YEAR), xp),
        "max_drawdown": max_dd,
        "calmar": _safe_div(ann_return, max_dd, xp),
        "hit_rate": ((net > 0) & mask).sum(axis=-1) / nn,
        "skew": skew,
        "turnover": PERIODS_PER_YEAR * xp.where(mask, turnover, 0.0).sum(axis=-1) / nn,
        "cost_drag": PERIODS_PER_YEAR * xp.where(mask, cost, 0.0).sum(axis=-1) / nn,
    }
    for key in STAT_FIELDS[1:]:
        out[key] = xp.where(enough, out[key], xp.nan)
    return out


def performance(result: BacktestResult | pd.Series) -> PerformanceStats:
    """Statistics of a backtest (from its first held row) or of a bare daily net Series (from its first value).

    Args:
        result: A :class:`BacktestResult`, or a Series of daily net returns.

    Returns:
        The statistics; NaN fields with fewer than 2 days (logged).
    """
    if isinstance(result, BacktestResult):
        frame = result.frame
        net = frame["net"].to_numpy(dtype=float)
        turnover = frame["turnover"].to_numpy(dtype=float)
        cost = frame["cost"].to_numpy(dtype=float)
        held = np.flatnonzero(frame["n_assets"].to_numpy() > 0)
        start = int(held[0]) if held.size else len(net)
    else:
        net = pd.Series(result).to_numpy(dtype=float)
        turnover = cost = np.full(len(net), np.nan)
        finite = np.flatnonzero(np.isfinite(net))
        start = int(finite[0]) if finite.size else len(net)
    got = _stats(net[None, :], turnover[None, :], cost[None, :], np.array([start]), np)
    values = {k: float(to_numpy(v)[0]) for k, v in got.items()}
    if values["n_days"] < 2:
        logger.warning("performance: %d day(s) with a held position; statistics are NaN", int(values["n_days"]))
    return PerformanceStats(n_days=int(values.pop("n_days")), **values)

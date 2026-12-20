"""Vectorised backtest: positions decided at the close of ``t`` earn the unit pnl of ``t+1``; linear costs.

The kernel :func:`_run` works on ``xp`` arrays ``(..., T, N)``, so the single backtest (NumPy) and the batched
parameter sweep (CuPy when it pays) share one code path.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.panel import AssetPanel, carry_untraded

logger = logging.getLogger(__name__)

BACKTEST_COLUMNS = ("base_date", "gross", "cost", "net", "turnover", "n_assets", "n_missing")


@dataclass(frozen=True)
class BacktestResult:
    """A backtest.

    Attributes:
        frame: One row per panel date, :data:`BACKTEST_COLUMNS`.
        held: Date x asset positions held over ``(t_prev, t]`` (the previous close's positions, carried over each
            asset's holidays; 0 = flat).
    """

    frame: pd.DataFrame
    held: pd.DataFrame


def _run(pos: Any, u: Any, rolled: Any, traded: Any, cost: Any, xp: ModuleType) -> tuple[Any, ...]:
    """Daily gross, cost, turnover, held-asset and missing counts.

    Args:
        pos: Positions decided at each close, ``(..., T, N)``, carried over holidays, NaN replaced by 0.
        u: Unit pnl ``(T, N)`` (NaN allowed).
        rolled: Roll mask ``(T, N)``.
        traded: Traded mask ``(T, N)``.
        cost: Cost per unit traded ``(N,)``.
        xp: Array module.

    Returns:
        ``(gross, cost, turnover, n_assets, n_missing)``, each ``(..., T)``, and ``held`` ``(..., T, N)``.
    """
    zero = xp.zeros_like(pos[..., :1, :])
    held = xp.concatenate([zero, pos[..., :-1, :]], axis=-2)
    trade = xp.where(rolled, xp.abs(held) + xp.abs(pos), xp.abs(pos - held))
    finite = xp.isfinite(u)
    gross = xp.where(finite, held * xp.where(finite, u, 0.0), 0.0).sum(axis=-1)
    costs = (trade * cost).sum(axis=-1)
    turnover = trade.sum(axis=-1)
    on = held != 0
    n_assets = on.sum(axis=-1)
    n_missing = (on & ~finite & traded).sum(axis=-1)
    return gross, costs, turnover, n_assets, n_missing, held


def cost_vector(panel: AssetPanel, costs: Mapping[str, float] | None) -> np.ndarray:
    """Cost per unit traded, one per panel column (0 when absent).

    Args:
        panel: The assets.
        costs: Asset -> cost per unit of position traded, in the asset's unit-pnl units.

    Returns:
        Array ``(N,)``.

    Raises:
        ConfigError: On an unknown asset or a negative / non-finite cost.
    """
    costs = dict(costs or {})
    unknown = sorted(set(costs) - set(panel.pnl.columns))
    if unknown:
        raise ConfigError(f"costs for unknown asset(s) {unknown}")
    bad = {k: v for k, v in costs.items() if not (math.isfinite(v) and v >= 0)}
    if bad:
        raise ConfigError(f"cost must be a finite number >= 0, got {bad}")
    return np.array([float(costs.get(a, 0.0)) for a in panel.pnl.columns])


def backtest(positions: pd.DataFrame, panel: AssetPanel, costs: Mapping[str, float] | None = None) -> BacktestResult:
    """Run positions over the panel.

    ``held[t] = positions[t-1]``; a position changes only at a close where its market traded (carried otherwise);
    NaN = flat. Traded units at ``t``: ``|pos[t] - pos[t-1]|``, or ``|pos[t-1]| + |pos[t]|`` when the asset rolls at
    ``t``. A held, traded asset without unit pnl contributes 0 and is counted in ``n_missing`` (logged).

    Args:
        positions: Date x asset positions decided at each close (reindexed to the panel; missing = flat).
        panel: The assets.
        costs: Asset -> cost per unit traded, in the asset's unit-pnl units (e.g. ``2e-4`` = 2 bp of notional).

    Returns:
        The result.

    Raises:
        ConfigError: On a position or cost for an asset not in the panel, or a bad cost.
    """
    unknown = sorted(set(map(str, positions.columns)) - set(map(str, panel.pnl.columns)))
    if unknown:
        raise ConfigError(f"positions for unknown asset(s) {unknown}")
    cost = cost_vector(panel, costs)
    pos = positions.reindex(index=panel.pnl.index, columns=panel.pnl.columns).astype(float)
    pos = carry_untraded(pos, panel.traded).fillna(0.0)
    gross, cst, turnover, n_assets, n_missing, held = _run(
        pos.to_numpy(),
        panel.pnl.to_numpy(dtype=float),
        panel.rolled.to_numpy(dtype=bool),
        panel.traded.to_numpy(dtype=bool),
        cost,
        np,
    )
    missing = int(n_missing.sum())
    if missing:
        logger.warning("backtest: %d held asset-day(s) without unit pnl (data gaps); counted as 0", missing)
    frame = pd.DataFrame(
        {
            "base_date": panel.pnl.index,
            "gross": gross,
            "cost": cst,
            "net": gross - cst,
            "turnover": turnover,
            "n_assets": n_assets.astype(int),
            "n_missing": n_missing.astype(int),
        }
    )
    return BacktestResult(frame, pd.DataFrame(held, index=panel.pnl.index, columns=panel.pnl.columns))

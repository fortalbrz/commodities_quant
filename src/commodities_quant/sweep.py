"""Momentum parameter sweep, batched on ``xp``: every (lookback, skip, vol window) combination in one pass.

Each combination is ``vol_target(ts_sign(momentum(panel, lookback, skip)), panel, target, vol_window)`` run through
:func:`commodities_quant.backtest.backtest` and :func:`commodities_quant.performance.performance`, computed with the
same window arithmetic as the pandas path (cumulative sums of finite values), so a row equals the pandas result to
rounding. Combinations are processed in chunks whose arrays stay under ``max_bytes``.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Mapping, Sequence
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.backend import array_module, to_numpy
from commodities_quant.backtest import _run, cost_vector
from commodities_quant.errors import ConfigError
from commodities_quant.panel import AssetPanel, carry_index, own_index
from commodities_quant.performance import PERIODS_PER_YEAR, STAT_FIELDS, _stats
from commodities_quant.signals._windows import min_count, window_variance

logger = logging.getLogger(__name__)

SWEEP_COLUMNS = ("lookback", "skip", "vol_window", *STAT_FIELDS)

#: Whether the GPU beat the CPU end to end in the recorded benchmark (``scripts/bench_sweep.py``; N=20 assets,
#: T=5000 rows, P=256 combinations; 2026-12-19, RTX 5060 Ti: CPU 1.41 s, GPU 0.12 s, results equal within 1e-9).
#: ``device=None`` runs on ``"auto"`` when True, on ``"cpu"`` otherwise.
SWEEP_GPU_PAYS = True

#: Bytes per (combination, row, asset) cell held at once (positions, carried positions, trades, held, temporaries).
_BYTES_PER_CELL = 8 * 10


def _windows(u: Any, windows: Any, xp: ModuleType) -> tuple[Any, Any, Any]:
    """Trailing sums, sums of squares and finite counts for several window lengths: arrays ``(K, T)``."""
    finite = xp.isfinite(u)
    v = xp.where(finite, u, 0.0)
    zero = xp.zeros(1)
    c1 = xp.concatenate([zero, xp.cumsum(v)])
    c2 = xp.concatenate([zero, xp.cumsum(v * v)])
    cn = xp.concatenate([zero, xp.cumsum(finite.astype(xp.float64))])
    t = xp.arange(u.shape[0])
    lo = xp.maximum(t[None, :] - windows[:, None] + 1, 0)
    hi = t + 1
    return c1[hi][None, :] - c1[lo], c2[hi][None, :] - c2[lo], cn[hi][None, :] - cn[lo]


def _shift_rows(x: Any, shifts: Any, xp: ModuleType) -> Any:
    """Row ``k`` of ``x`` shifted ``shifts[k]`` positions later, NaN-filled."""
    t = xp.arange(x.shape[1])
    src = t[None, :] - shifts[:, None]
    return xp.where(src >= 0, xp.take_along_axis(x, xp.maximum(src, 0), axis=1), xp.nan)


def _scaled(u: Any, combos: list[tuple[int, int, int]], target: float, xp: ModuleType) -> Any:
    """Vol-targeted sign of momentum (before the 1/n_active split) of one asset's own rows: ``(P, T_i)``."""
    pairs = sorted({(lb, sk) for lb, sk, _ in combos})
    wins = sorted({vw for _, _, vw in combos})
    lengths = xp.asarray([lb - sk for lb, sk in pairs])
    s1, _, n = _windows(u, lengths, xp)
    need = xp.asarray([min_count(lb - sk) for lb, sk in pairs], dtype=xp.float64)
    mom = _shift_rows(xp.where(n >= need[:, None], s1, xp.nan), xp.asarray([sk for _, sk in pairs]), xp)
    q1, q2, qn = _windows(u, xp.asarray(wins), xp)
    needw = xp.asarray([max(min_count(w), 2) for w in wins], dtype=xp.float64)
    ok = qn >= needw[:, None]
    nn = xp.where(ok, qn, 2.0)
    sigma = xp.where(ok, xp.sqrt(window_variance(q1, q2, nn, xp)), xp.nan)
    sigma = xp.where(sigma > 0, sigma, xp.nan)
    pi = xp.asarray([pairs.index((lb, sk)) for lb, sk, _ in combos])
    wi = xp.asarray([wins.index(vw) for _, _, vw in combos])
    return xp.sign(mom[pi]) / (sigma[wi] * math.sqrt(PERIODS_PER_YEAR)) * target


def _chunk(
    panel: AssetPanel, combos: list[tuple[int, int, int]], target: float, cost: np.ndarray, xp: ModuleType
) -> tuple[dict[str, Any], Any, Any]:
    """Statistics, daily net returns ``(P, T)`` and first held row ``(P,)`` of a chunk of combinations."""
    t_len, n_assets = panel.pnl.shape
    u_host = panel.pnl.to_numpy(dtype=float)
    u = xp.asarray(u_host)
    rolled = xp.asarray(panel.rolled.to_numpy(dtype=bool))
    traded_host = panel.traded.to_numpy(dtype=bool)
    traded = xp.asarray(traded_host)
    scaled = xp.full((len(combos), t_len, n_assets), xp.nan)
    for j, rows in enumerate(own_index(panel.traded).values()):
        if rows.size:
            r = xp.asarray(rows)
            scaled[:, r, j] = _scaled(xp.asarray(u_host[rows, j]), combos, target, xp)
    idx_host = carry_index(traded_host)
    idx = xp.asarray(np.maximum(idx_host, 0))
    cols = xp.asarray(np.broadcast_to(np.arange(n_assets), idx_host.shape))
    before = xp.asarray(idx_host < 0)
    active = xp.where(before[None], False, xp.isfinite(scaled[:, idx, cols])).sum(axis=-1)
    pos = scaled / xp.where(active > 0, active, xp.nan)[..., None]
    carried = xp.where(before[None], xp.nan, pos[:, idx, cols])
    carried = xp.where(xp.isfinite(carried), carried, 0.0)
    gross, cst, turnover, n_held, _, _ = _run(carried, u, rolled, traded, xp.asarray(cost), xp)
    has = n_held > 0
    start = xp.where(has.any(axis=-1), xp.argmax(has, axis=-1), t_len)
    net = gross - cst
    return _stats(net, turnover, cst, start, xp), net, start


def _resolve(device: str | None) -> ModuleType:
    if device is None:
        return array_module("auto" if SWEEP_GPU_PAYS else "cpu")
    return array_module(device)


def momentum_sweep(
    panel: AssetPanel,
    lookbacks: Sequence[int],
    skips: Sequence[int] = (21,),
    vol_windows: Sequence[int] = (60,),
    target: float = 0.10,
    costs: Mapping[str, float] | None = None,
    device: str | None = None,
    max_bytes: int = 2**30,
) -> pd.DataFrame:
    """Performance of every (lookback, skip, vol window) combination of vol-targeted sign momentum.

    Args:
        panel: The assets.
        lookbacks: Momentum lookbacks (rows).
        skips: Skips (rows); combinations with ``skip >= lookback`` are skipped (logged).
        vol_windows: Volatility windows (rows, >= 2).
        target: Annual volatility per asset (> 0).
        costs: Asset -> cost per unit traded (as in :func:`commodities_quant.backtest.backtest`).
        device: ``"cpu"``, ``"gpu"``, ``"auto"``; None = ``"auto"`` if :data:`SWEEP_GPU_PAYS` else ``"cpu"``.
        max_bytes: Memory budget of one chunk of combinations.

    Returns:
        One row per valid combination in grid order, :data:`SWEEP_COLUMNS`.

    A vol window < 2, a lookback < 1 or a target <= 0 raises :class:`~commodities_quant.errors.ConfigError`.
    """
    out, _ = _sweep(panel, lookbacks, skips, vol_windows, target, costs, device, max_bytes, keep_net=False)
    return out


def sweep_returns(
    panel: AssetPanel,
    lookbacks: Sequence[int],
    skips: Sequence[int] = (21,),
    vol_windows: Sequence[int] = (60,),
    target: float = 0.10,
    costs: Mapping[str, float] | None = None,
    device: str | None = None,
    max_bytes: int = 2**30,
) -> pd.DataFrame:
    """Daily net returns of every (lookback, skip, vol window) combination: the series behind :func:`momentum_sweep`.

    The same kernel as :func:`momentum_sweep`, so ``performance(column)`` equals the sweep row to rounding. It is the
    input of :func:`commodities_quant.validation.validate_trials`.

    Args:
        panel: The assets.
        lookbacks: Momentum lookbacks (rows).
        skips: Skips (rows); combinations with ``skip >= lookback`` are skipped (logged).
        vol_windows: Volatility windows (rows, >= 2).
        target: Annual volatility per asset (> 0).
        costs: Asset -> cost per unit traded (as in :func:`commodities_quant.backtest.backtest`).
        device: ``"cpu"``, ``"gpu"``, ``"auto"``; None = ``"auto"`` if :data:`SWEEP_GPU_PAYS` else ``"cpu"``.
        max_bytes: Memory budget of one chunk of combinations.

    Returns:
        One row per panel row and one column per valid combination, in grid order, with a ``MultiIndex`` named
        ``(lookback, skip, vol_window)``; NaN before the combination's first held row.

    A vol window < 2, a lookback < 1 or a target <= 0 raises :class:`~commodities_quant.errors.ConfigError`.
    """
    return _sweep(panel, lookbacks, skips, vol_windows, target, costs, device, max_bytes, keep_net=True)[1]


def _sweep(
    panel: AssetPanel,
    lookbacks: Sequence[int],
    skips: Sequence[int],
    vol_windows: Sequence[int],
    target: float,
    costs: Mapping[str, float] | None,
    device: str | None,
    max_bytes: int,
    keep_net: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The statistics table and (when ``keep_net``) the returns frame of every valid combination."""
    if any(w < 2 for w in vol_windows):
        raise ConfigError(f"every vol_window must be >= 2, got {list(vol_windows)}")
    if any(lb < 1 for lb in lookbacks):
        raise ConfigError(f"every lookback must be >= 1, got {list(lookbacks)}")
    if not target > 0:
        raise ConfigError(f"target must be > 0, got {target}")
    cost = cost_vector(panel, costs)
    grid = list(itertools.product(lookbacks, skips, vol_windows))
    combos = [(lb, sk, vw) for lb, sk, vw in grid if 0 <= sk < lb]
    if len(combos) < len(grid):
        logger.warning("sweep: %d combination(s) with skip >= lookback (or < 0) skipped", len(grid) - len(combos))
    index = pd.MultiIndex.from_tuples(combos, names=["lookback", "skip", "vol_window"])
    if not combos or panel.pnl.empty:
        empty = pd.DataFrame({c: pd.Series(dtype=float) for c in SWEEP_COLUMNS})
        return empty, pd.DataFrame(index=panel.pnl.index, columns=index, dtype=float)
    xp = _resolve(device)
    t_len, n_assets = panel.pnl.shape
    size = max(1, max_bytes // (_BYTES_PER_CELL * t_len * n_assets))
    parts: dict[str, list[np.ndarray]] = {k: [] for k in STAT_FIELDS}
    nets: list[np.ndarray] = []
    for i in range(0, len(combos), size):
        got, net, start = _chunk(panel, combos[i : i + size], target, cost, xp)
        for k in STAT_FIELDS:
            parts[k].append(to_numpy(got[k]))
        if keep_net:
            net_host, start_host = to_numpy(net), to_numpy(start)
            net_host = np.where(np.arange(t_len)[None, :] >= start_host[:, None], net_host, np.nan)
            nets.append(net_host.T)
    out = pd.DataFrame(combos, columns=["lookback", "skip", "vol_window"])
    for k in STAT_FIELDS:
        out[k] = np.concatenate(parts[k])
    out["n_days"] = out["n_days"].astype(int)
    frame = (
        pd.DataFrame(np.concatenate(nets, axis=1), index=panel.pnl.index, columns=index) if keep_net else pd.DataFrame()
    )
    return out, frame

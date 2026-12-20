"""NaN-aware trailing-window kernels on ``xp`` (NumPy or CuPy), along the last axis.

Each window uses cumulative sums of the finite values and of the finite counts, so one call handles a batch
``(..., T)`` of series. A window needs ``ceil(MIN_FRACTION * window)`` finite values, else NaN (pandas
``rolling(window, min_periods=...)`` semantics, partial windows at the start included).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

#: Share of finite values a window needs.
MIN_FRACTION = 0.8


def min_count(window: int) -> int:
    """Finite values a window of ``window`` rows needs.

    Args:
        window: Rows in the window.

    Returns:
        ``ceil(MIN_FRACTION * window)``, at least 1.
    """
    return max(1, math.ceil(MIN_FRACTION * window))


def _window_sums(x: Any, window: int, xp: ModuleType) -> tuple[Any, Any, Any]:
    finite = xp.isfinite(x)
    v = xp.where(finite, x, 0.0)
    pad = xp.zeros((*x.shape[:-1], 1), dtype=xp.float64)
    c1 = xp.concatenate([pad, xp.cumsum(v, axis=-1)], axis=-1)
    c2 = xp.concatenate([pad, xp.cumsum(v * v, axis=-1)], axis=-1)
    cn = xp.concatenate([pad, xp.cumsum(finite.astype(xp.float64), axis=-1)], axis=-1)
    t = xp.arange(x.shape[-1])
    lo = xp.maximum(t - window + 1, 0)
    hi = t + 1
    return c1[..., hi] - c1[..., lo], c2[..., hi] - c2[..., lo], cn[..., hi] - cn[..., lo]


def rolling_sum(x: Any, window: int, xp: ModuleType) -> Any:
    """Trailing sum of the finite values over ``window`` rows.

    Args:
        x: Array ``(..., T)``.
        window: Rows (>= 1).
        xp: Array module.

    Returns:
        Array like ``x``.
    """
    s1, _, n = _window_sums(xp.asarray(x, dtype=xp.float64), window, xp)
    return xp.where(n >= min_count(window), s1, xp.nan)


def rolling_mean(x: Any, window: int, xp: ModuleType) -> Any:
    """Trailing mean of the finite values over ``window`` rows.

    Args:
        x: Array ``(..., T)``.
        window: Rows (>= 1).
        xp: Array module.

    Returns:
        Array like ``x``.
    """
    s1, _, n = _window_sums(xp.asarray(x, dtype=xp.float64), window, xp)
    ok = n >= min_count(window)
    return xp.where(ok, s1 / xp.where(ok, n, 1.0), xp.nan)


def rolling_std(x: Any, window: int, xp: ModuleType) -> Any:
    """Trailing sample standard deviation (ddof 1) of the finite values over ``window`` rows.

    Args:
        x: Array ``(..., T)``.
        window: Rows (>= 2).
        xp: Array module.

    Returns:
        Array like ``x``; NaN with fewer than 2 (or the window's minimum) finite values.
    """
    s1, s2, n = _window_sums(xp.asarray(x, dtype=xp.float64), window, xp)
    ok = (n >= min_count(window)) & (n >= 2)
    nn = xp.where(ok, n, 2.0)
    return xp.where(ok, xp.sqrt(window_variance(s1, s2, nn, xp)), xp.nan)


#: A window variance below this fraction of the window's mean square is rounding noise of the cumulative sums: 0.
VAR_FLOOR = 1e-10


def window_variance(s1: Any, s2: Any, n: Any, xp: ModuleType) -> Any:
    """Sample variance (ddof 1) from window sums, with cancellation noise set to exactly 0.

    Args:
        s1: Sums of the values.
        s2: Sums of the squares.
        n: Counts (>= 2 where the result is used).
        xp: Array module.

    Returns:
        Variance, >= 0; 0 when below :data:`VAR_FLOOR` times the mean square (a constant series).
    """
    var = xp.maximum((s2 - s1 * s1 / n) / (n - 1.0), 0.0)
    return xp.where(var > VAR_FLOOR * s2 / n, var, 0.0)


def shift(x: Any, k: int, xp: ModuleType) -> Any:
    """Shift ``k >= 0`` rows later along the last axis, NaN-filled.

    Args:
        x: Array ``(..., T)``.
        k: Rows.
        xp: Array module.

    Returns:
        Array like ``x``.
    """
    x = xp.asarray(x, dtype=xp.float64)
    if k == 0:
        return x
    out = xp.full(x.shape, xp.nan)
    if k < x.shape[-1]:
        out[..., k:] = x[..., :-k]
    return out


def per_asset(values: pd.DataFrame, traded: pd.DataFrame, fn: Callable[[np.ndarray], np.ndarray]) -> pd.DataFrame:
    """Apply ``fn`` to each asset's own traded rows and write the result back (NaN on non-traded rows).

    Args:
        values: Date x asset values.
        traded: Date x asset mask aligned with ``values``.
        fn: Array -> array of the same length.

    Returns:
        A new frame like ``values``.
    """
    out = np.full(values.shape, np.nan)
    mask = traded.reindex_like(values).fillna(False).to_numpy(dtype=bool)
    data = values.to_numpy(dtype=float)
    for j in range(values.shape[1]):
        rows = np.flatnonzero(mask[:, j])
        if rows.size:
            out[rows, j] = fn(data[rows, j])
    return pd.DataFrame(out, index=values.index, columns=values.columns)

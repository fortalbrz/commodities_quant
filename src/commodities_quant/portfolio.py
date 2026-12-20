"""Portfolio construction: shrunk covariance, risk weights, correlation-aware sizing, buffers, limits and capacity.

Everything is pure and point in time: the covariance used at row ``t`` is estimated from the trailing window up to
``t`` only (``backtest`` applies the position from ``t + 1``). Covariances are of each asset's *unit pnl*, so a panel
that mixes roots (returns) and spreads (price units) gets each in its own units.
"""

from __future__ import annotations

import logging
from typing import overload

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.panel import AssetPanel, carry_untraded

logger = logging.getLogger(__name__)

MIN_COV_ROWS = 3
#: Share of the window an asset needs finite to enter a covariance.
MIN_COV_FRACTION = 0.8
_ERC_TOL = 1e-12
_ERC_ITER = 1000


def ledoit_wolf(x: np.ndarray | pd.DataFrame) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) covariance shrunk towards a scaled identity.

    Rows with a NaN are dropped (listwise).

    Args:
        x: Observations ``(T, p)``.

    Returns:
        ``(covariance (p, p), shrinkage in [0, 1])``; all-NaN (and a warning) with fewer than 3 complete rows; the
        sample covariance and 0 when it is already scaled identity (including a single asset or constant columns).
    """
    arr = np.asarray(x, dtype=float)
    p = arr.shape[1]
    arr = arr[np.isfinite(arr).all(axis=1)]
    t = len(arr)
    if t < MIN_COV_ROWS:
        logger.warning("ledoit_wolf: %d complete row(s), need %d; NaN covariance", t, MIN_COV_ROWS)
        return np.full((p, p), np.nan), float("nan")
    arr -= arr.mean(axis=0)  # arr is a copy (the complete-row selection above)
    s = arr.T @ arr / t
    mu = float(np.trace(s)) / p
    d2 = float(np.sum((s - mu * np.eye(p)) ** 2)) / p
    if d2 <= 0.0:
        return s, 0.0
    b2 = float(np.sum((arr[:, :, None] * arr[:, None, :] - s) ** 2)) / (t * t * p)
    b2 = min(b2, d2)
    shrink = b2 / d2
    return shrink * mu * np.eye(p) + (1.0 - shrink) * s, shrink


def covariance_at(
    panel: AssetPanel, row: int, window: int = 252, shrink: bool = True, min_rows: int | None = None
) -> pd.DataFrame:
    """Covariance of the assets' unit pnl over the ``window`` rows ending at ``row`` (inclusive).

    Args:
        panel: The assets.
        row: Position of the last row used (rows after it are never read).
        window: Rows (>= 2).
        shrink: Ledoit-Wolf shrinkage (else the sample covariance).
        min_rows: Rows the window must hold (default: half of ``window``, at least 3).

    Returns:
        Asset x asset frame; an asset with fewer than 80 % finite rows in the window, and a window shorter than
        ``MIN_COV_ROWS`` rows, give NaN rows and columns.

    Raises:
        ConfigError: If ``window < 2``.
    """
    if window < 2:
        raise ConfigError(f"window must be >= 2, got {window}")
    cols = panel.pnl.columns
    out = pd.DataFrame(np.nan, index=cols, columns=cols)
    block = panel.pnl.iloc[max(0, row + 1 - window) : row + 1]
    if len(block) < (max(MIN_COV_ROWS, window // 2) if min_rows is None else min_rows):
        return out
    keep = [c for c in cols if block[c].notna().mean() >= MIN_COV_FRACTION]
    if not keep:
        return out
    x = block[keep].to_numpy(dtype=float)
    if shrink:
        cov, _ = ledoit_wolf(x)
    else:
        ok = np.isfinite(x).all(axis=1)
        cov = (
            np.cov(x[ok].T, ddof=0).reshape(len(keep), len(keep))
            if ok.sum() >= MIN_COV_ROWS
            else np.full((len(keep),) * 2, np.nan)
        )
    out.loc[keep, keep] = cov
    return out


def _as_array(cov: np.ndarray | pd.DataFrame) -> np.ndarray:
    return np.asarray(cov, dtype=float)


def _wrap(w: np.ndarray, cov: np.ndarray | pd.DataFrame) -> np.ndarray | pd.Series:
    return pd.Series(w, index=cov.index) if isinstance(cov, pd.DataFrame) else w


def _active(c: np.ndarray) -> np.ndarray:
    """Assets with a finite positive variance; none at all when the covariance among them has a NaN."""
    d = np.diag(c)
    mask = np.isfinite(d) & (d > 0)
    if not np.isfinite(c[np.ix_(mask, mask)]).all():
        return np.zeros(len(d), dtype=bool)
    return mask


def _expand(w_active: np.ndarray, mask: np.ndarray) -> np.ndarray:
    w = np.zeros(len(mask))
    w[mask] = w_active
    return w


@overload
def inverse_vol(cov: np.ndarray) -> np.ndarray: ...
@overload
def inverse_vol(cov: pd.DataFrame) -> pd.Series: ...
def inverse_vol(cov: np.ndarray | pd.DataFrame) -> np.ndarray | pd.Series:
    """Weights proportional to ``1 / volatility``, summing to 1; assets without a positive variance get 0.

    Args:
        cov: Covariance matrix (NaN everywhere -> NaN weights).

    Returns:
        Weights (a Series when ``cov`` is a frame).
    """
    c = _as_array(cov)
    mask = _active(c)
    if not mask.any():
        return _wrap(np.full(len(c), np.nan), cov)
    inv = 1.0 / np.sqrt(np.diag(c)[mask])
    return _wrap(_expand(inv / inv.sum(), mask), cov)


@overload
def risk_parity(cov: np.ndarray) -> np.ndarray: ...
@overload
def risk_parity(cov: pd.DataFrame) -> pd.Series: ...
def risk_parity(cov: np.ndarray | pd.DataFrame) -> np.ndarray | pd.Series:
    """Equal-risk-contribution weights (Maillard, Roncalli and Teiletche), long-only, summing to 1.

    Cyclical coordinate descent on ``0.5 w' S w - (1/n) sum log w_i``. Assets without a positive variance get 0.

    Args:
        cov: Covariance matrix.

    Returns:
        Weights (a Series when ``cov`` is a frame); NaN when no asset has a variance.
    """
    c = _as_array(cov)
    mask = _active(c)
    if not mask.any():
        return _wrap(np.full(len(c), np.nan), cov)
    s = c[np.ix_(mask, mask)]
    n = len(s)
    w = 1.0 / np.sqrt(np.diag(s))
    w /= w.sum()
    for _ in range(_ERC_ITER):
        prev = w.copy()
        for i in range(n):
            off = float(s[i] @ w - s[i, i] * w[i])
            w[i] = (-off + np.sqrt(off * off + 4.0 * s[i, i] / n)) / (2.0 * s[i, i])
        if np.max(np.abs(w - prev)) < _ERC_TOL * max(1.0, np.max(w)):
            break
    return _wrap(_expand(w / w.sum(), mask), cov)


def _single_linkage_order(dist: np.ndarray) -> list[int]:
    """Leaf order of the single-linkage dendrogram (clusters merged by smallest pairwise distance)."""
    clusters: list[list[int]] = [[i] for i in range(len(dist))]
    while len(clusters) > 1:
        best, pair = np.inf, (0, 1)
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                d = float(dist[np.ix_(clusters[a], clusters[b])].min())
                if d < best:
                    best, pair = d, (a, b)
        a, b = pair
        merged = clusters[a] + clusters[b]
        clusters = [c for k, c in enumerate(clusters) if k not in {a, b}] + [merged]
    return clusters[0]


def _cluster_var(c: np.ndarray, idx: list[int]) -> float:
    sub = c[np.ix_(idx, idx)]
    ivp = 1.0 / np.diag(sub)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


@overload
def hrp(cov: np.ndarray) -> np.ndarray: ...
@overload
def hrp(cov: pd.DataFrame) -> pd.Series: ...
def hrp(cov: np.ndarray | pd.DataFrame) -> np.ndarray | pd.Series:
    """Hierarchical risk parity (Lopez de Prado 2016): clusters by correlation, bisects the risk down the tree.

    Distance ``sqrt((1 - rho) / 2)``, single linkage, quasi-diagonal order, recursive bisection with the
    inverse-variance variance of each half. Assets without a positive variance get 0.

    Args:
        cov: Covariance matrix.

    Returns:
        Long-only weights summing to 1 (a Series when ``cov`` is a frame); NaN when no asset has a variance.
    """
    c = _as_array(cov)
    mask = _active(c)
    if not mask.any():
        return _wrap(np.full(len(c), np.nan), cov)
    s = c[np.ix_(mask, mask)]
    n = len(s)
    sd = np.sqrt(np.diag(s))
    corr = np.clip(s / np.outer(sd, sd), -1.0, 1.0)
    order = _single_linkage_order(np.sqrt((1.0 - corr) / 2.0)) if n > 1 else [0]
    w = np.ones(n)
    groups = [order]
    while groups:
        grp = groups.pop()
        if len(grp) < 2:
            continue
        half = len(grp) // 2
        left, right = grp[:half], grp[half:]
        v_l, v_r = _cluster_var(s, left), _cluster_var(s, right)
        alpha = 1.0 - v_l / (v_l + v_r)
        w[left] *= alpha
        w[right] *= 1.0 - alpha
        groups += [left, right]
    return _wrap(_expand(w / w.sum(), mask), cov)


WEIGHTS = {"equal": None, "inverse_vol": inverse_vol, "risk_parity": risk_parity, "hrp": hrp}
TRADING_DAYS = 252


def portfolio_positions(
    signal: pd.DataFrame,
    panel: AssetPanel,
    method: str = "risk_parity",
    target: float = 0.10,
    window: int = 252,
    step: int = 21,
    shrink: bool = True,
) -> pd.DataFrame:
    """Positions with the book's annual volatility at ``target``, weighted by a risk method.

    Every ``step`` rows the covariance of the unit pnl is re-estimated from the trailing ``window`` (Ledoit-Wolf when
    ``shrink``) and the long-only weights ``w`` of ``method`` are computed from it. At each row the position is
    ``signal * w`` (over the assets with a finite signal, ``w`` renormalised), then scaled by one factor ``k`` so that
    ``sqrt(252 * p' S p) = target``: opposite signs on correlated assets hedge each other, and the book hits its target
    instead of staying under it. ``signal`` is a sign or a forecast (e.g. ``forecast / 10``).

    Args:
        signal: Score frame on the panel (NaN = no view, flat).
        panel: The assets.
        method: ``equal``, ``inverse_vol``, ``risk_parity`` or ``hrp``.
        target: Annual book volatility (> 0).
        window: Covariance window in rows (>= 2); estimation waits for half of it.
        step: Rows between re-estimations (>= 1).
        shrink: Ledoit-Wolf shrinkage of the covariance.

    Returns:
        Position frame on the panel (NaN on non-traded rows and while the covariance is not available); equals vol
        targeting of a single asset when there is only one.

    Raises:
        ConfigError: On an unknown ``method``, ``target <= 0``, ``step < 1`` or ``window < 2``.
    """
    if method not in WEIGHTS:
        raise ConfigError(f"method must be one of {', '.join(WEIGHTS)}, got {method!r}")
    if not target > 0 or step < 1 or window < 2:
        raise ConfigError(f"need target > 0, step >= 1, window >= 2; got {target}, {step}, {window}")
    sig = carry_untraded(signal.reindex_like(panel.pnl), panel.traded).to_numpy(dtype=float)
    n_rows, n_assets = sig.shape
    out = np.full((n_rows, n_assets), np.nan)
    weight_fn = WEIGHTS[method]
    daily = target / np.sqrt(TRADING_DAYS)
    for start in range(0, n_rows, step):
        cov = covariance_at(panel, start, window, shrink).to_numpy()
        base = np.ones(n_assets) / n_assets if weight_fn is None else np.asarray(weight_fn(cov))
        if weight_fn is None:
            base = np.where(np.isfinite(np.diag(cov)) & (np.diag(cov) > 0), base, 0.0)
        for t in range(start, min(start + step, n_rows)):
            live = np.isfinite(sig[t]) & np.isfinite(base) & (base > 0)
            if not live.any():
                continue
            w = np.where(live, base, 0.0)
            p = np.where(live, sig[t], 0.0) * w / w.sum()
            var = float(p @ np.nan_to_num(cov) @ p)
            if var > 0:
                out[t] = np.where(live, p * daily / np.sqrt(var), np.nan)
    return pd.DataFrame(out, index=panel.pnl.index, columns=panel.pnl.columns).where(panel.traded)

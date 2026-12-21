"""Portfolio construction: shrunk covariance, risk weights, correlation-aware sizing, buffers, limits and capacity.

Everything is pure and point in time: the covariance used at row ``t`` is estimated from the trailing window up to
``t`` only (``backtest`` applies the position from ``t + 1``). Covariances are of each asset's *unit pnl*, so a panel
that mixes roots (returns) and spreads (price units) gets each in its own units.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import overload

import numpy as np
import pandas as pd

from commodities_quant.backtest import BacktestResult
from commodities_quant.errors import ConfigError
from commodities_quant.panel import AssetPanel, carry_untraded
from commodities_quant.signals.positions import rolling_sigma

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
        shrink: Ledoit-Wolf shrinkage of the *correlation* (the columns are standardised first, so a price-unit
            spread and a return root do not pull each other's variance; else the sample covariance).
        min_rows: Rows the window must hold (default: half of ``window``, at least 3).

    Returns:
        Asset x asset frame; an asset with fewer than 80 % finite rows in the window, a constant (zero-variance)
        asset, and a window shorter than ``MIN_COV_ROWS`` rows, give NaN rows and columns.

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
        sd = np.nanstd(x, axis=0)
        flat = ~(np.isfinite(sd) & (sd > 0))
        keep = [c for c, f in zip(keep, flat, strict=True) if not f]
        if not keep:
            return out
        sd, x = sd[~flat], x[:, ~flat]
        z, _ = ledoit_wolf((x - np.nanmean(x, axis=0)) / sd)
        cov = z * np.outer(sd, sd)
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


def hrp_order(cov: np.ndarray | pd.DataFrame) -> list:
    """The quasi-diagonal order HRP uses: assets of a cluster side by side (single linkage, ``sqrt((1 - rho) / 2)``).

    Args:
        cov: Covariance matrix.

    Returns:
        Positions (or the frame's labels), only for the assets with a positive variance; empty when none has one.
    """
    c = _as_array(cov)
    mask = _active(c)
    if not mask.any():
        return []
    s = c[np.ix_(mask, mask)]
    sd = np.sqrt(np.diag(s))
    corr = np.clip(s / np.outer(sd, sd), -1.0, 1.0)
    local = _single_linkage_order(np.sqrt((1.0 - corr) / 2.0)) if len(s) > 1 else [0]
    keep = np.flatnonzero(mask)[local]
    return [cov.index[k] for k in keep] if isinstance(cov, pd.DataFrame) else [int(k) for k in keep]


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
    max_leverage: float = 10.0,
) -> pd.DataFrame:
    """Positions with the book's annual volatility at ``target``, weighted by a risk method.

    Every ``step`` rows the covariance of the unit pnl is re-estimated from the trailing ``window`` (Ledoit-Wolf when
    ``shrink``) and the long-only weights ``w`` of ``method`` are computed from it. At each row the position is
    ``k * signal * w`` (over the assets with a finite signal, ``w`` renormalised). The factor ``k`` makes the book
    ``sqrt(252 * p' S p)`` equal ``target`` when every ``|signal|`` is 1: opposite signs on correlated assets hedge each
    other, and the book hits its target instead of staying under it. The size of ``signal`` is kept (a forecast of 0.001
    is a tiny position, as in ``vol_target``); ``k`` comes from the signs alone. ``max_leverage`` caps ``sum |p|``: a
    hedge between nearly collinear assets would otherwise ask for unbounded leverage.

    Args:
        signal: Score frame on the panel (NaN = no view, flat).
        panel: The assets.
        method: ``equal``, ``inverse_vol``, ``risk_parity`` or ``hrp``.
        target: Annual book volatility (> 0).
        window: Covariance window in rows (>= 2); estimation waits for half of it.
        step: Rows between re-estimations (>= 1).
        shrink: Ledoit-Wolf shrinkage of the correlation (see :func:`covariance_at`).
        max_leverage: Largest ``sum |position|`` (> 0).

    Returns:
        Position frame on the panel (NaN on non-traded rows and while the covariance is not available); equals vol
        targeting of a single asset when there is only one and ``|signal| = 1``.

    Raises:
        ConfigError: On an unknown ``method``, ``target <= 0``, ``max_leverage <= 0``, ``step < 1`` or ``window < 2``.
    """
    if method not in WEIGHTS:
        raise ConfigError(f"method must be one of {', '.join(WEIGHTS)}, got {method!r}")
    if not target > 0 or step < 1 or window < 2 or not max_leverage > 0:
        raise ConfigError(
            f"need target > 0, step >= 1, window >= 2, max_leverage > 0; got {target}, {step}, {window}, {max_leverage}"
        )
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
            w = np.where(live, base, 0.0) / np.where(live, base, 0.0).sum()
            unit = np.where(live, np.sign(sig[t]), 0.0) * w  # the signs alone fix the book scale
            var = float(unit @ np.nan_to_num(cov) @ unit)
            if var > 0:
                p = np.where(live, sig[t], 0.0) * w * daily / np.sqrt(var)
                p *= min(1.0, max_leverage / max(float(np.abs(p).sum()), 1e-300))
                out[t] = np.where(live, p, np.nan)
    return pd.DataFrame(out, index=panel.pnl.index, columns=panel.pnl.columns).where(panel.traded)


def buffer(positions: pd.DataFrame, band: float = 0.10) -> pd.DataFrame:
    """No-trade band: hold the position until the target leaves ``+-band`` of itself, then trade to the nearest edge.

    For a target ``x`` the band is ``[x (1 - band), x (1 + band)]`` (ordered for negative ``x``); the held position is
    clipped into it, so a small move costs nothing and a large one is only followed to the edge. The first position is
    the target. NaN targets (no decision, e.g. a closed market) stay NaN and leave the held position as it was.

    Args:
        positions: Target positions (date x asset).
        band: Half-width relative to the target, in ``[0, 1)``.

    Returns:
        A new frame.

    Raises:
        ConfigError: If ``band`` is outside ``[0, 1)``.
    """
    if not 0.0 <= band < 1.0:
        raise ConfigError(f"band must be in [0, 1), got {band}")
    x = positions.to_numpy(dtype=float)
    out = np.full_like(x, np.nan)
    held = np.full(x.shape[1], np.nan)
    for t in range(len(x)):
        row = x[t]
        ok = np.isfinite(row)
        a, b = row * (1.0 - band), row * (1.0 + band)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        new = np.where(np.isfinite(held), np.clip(held, lo, hi), row)
        held = np.where(ok, new, held)
        out[t] = np.where(ok, new, np.nan)
    return pd.DataFrame(out, index=positions.index, columns=positions.columns)


def _per_asset(limit: float | Mapping[str, float], columns: pd.Index, strict: bool = False) -> np.ndarray:
    if isinstance(limit, Mapping):
        unknown = sorted(set(limit) - {str(c) for c in columns}) if strict else []
        if unknown:
            raise ConfigError(f"max_position names unknown asset(s): {', '.join(map(str, unknown))}")
        return np.array([float(limit.get(str(c), np.inf)) for c in columns])
    return np.full(len(columns), float(limit))


def _rates(rates: float | Mapping[str, float], columns: pd.Index) -> np.ndarray:
    if isinstance(rates, Mapping):
        missing = [str(c) for c in columns if str(c) not in rates]
        if missing:
            raise ConfigError(f"no margin rate for {', '.join(missing)}")
    return _per_asset(rates, columns)


def _alive(panel: AssetPanel) -> np.ndarray:
    """1 up to each asset's last traded row, 0 after it: a delisted asset's carried position is not exposure."""
    traded = panel.traded.to_numpy(dtype=bool)
    after_last = np.cumsum(traded[::-1], axis=0)[::-1] == 0
    return (~after_last).astype(float)


def margin_usage(positions: pd.DataFrame, panel: AssetPanel, rates: float | Mapping[str, float]) -> pd.Series:
    """Margin used per date: ``sum |position| * rate`` as a fraction of capital (positions carried over closed days).

    Args:
        positions: Date x asset positions (multiples of capital in notional).
        panel: The assets (its ``traded`` mask carries positions over holidays).
        rates: Initial margin as a fraction of notional: one number or asset -> rate (every asset needs one).

    Returns:
        Series on the panel index; a rate mapping that misses an asset of the positions raises ``ConfigError``.
    """
    pos = carry_untraded(positions.reindex(index=panel.pnl.index, columns=panel.pnl.columns), panel.traded)
    r = _rates(rates, pos.columns)
    return pd.Series((np.nan_to_num(pos.abs().to_numpy()) * _alive(panel)) @ r, index=pos.index, name="margin")


def apply_limits(
    positions: pd.DataFrame,
    panel: AssetPanel,
    max_position: float | Mapping[str, float] | None = None,
    max_gross: float | None = None,
    margin: float | Mapping[str, float] | None = None,
    max_margin: float | None = None,
) -> pd.DataFrame:
    """Cap positions: per asset first, then scale the whole row down so gross exposure and margin fit.

    Positions of closed markets count towards the book (they are carried) but are not rewritten, so a row scaled on a
    holiday leaves the closed asset's carried position at its old size.

    Args:
        positions: Target positions (multiples of capital in notional).
        panel: The assets.
        max_position: Largest ``|position|``: one number or asset -> cap (assets not listed are uncapped).
        max_gross: Largest ``sum |position|`` (> 0).
        margin: Initial margin rates (see :func:`margin_usage`); required with ``max_margin``.
        max_margin: Largest margin use as a fraction of capital (> 0).

    Returns:
        A new frame (NaN stays NaN).

    Raises:
        ConfigError: On a non-positive limit, or ``max_margin`` without ``margin``.
    """
    if max_position is not None and not np.all(_per_asset(max_position, positions.columns, strict=True) >= 0):
        raise ConfigError("max_position must be >= 0 and not NaN, with names of assets in the panel")
    if max_gross is not None and not max_gross > 0:
        raise ConfigError(f"max_gross must be > 0, got {max_gross}")
    if max_margin is not None and (margin is None or not max_margin > 0):
        raise ConfigError("max_margin needs margin rates and must be > 0")
    out = positions.reindex(index=panel.pnl.index, columns=panel.pnl.columns).astype(float)
    if max_position is not None:
        cap = _per_asset(max_position, out.columns)
        out = out.clip(lower=-cap, upper=cap, axis=1)
    carried = np.nan_to_num(carry_untraded(out, panel.traded).to_numpy()) * _alive(panel)
    scale = np.ones(len(out))
    if max_gross is not None:
        gross = np.abs(carried).sum(axis=1)
        scale = np.minimum(scale, np.where(gross > max_gross, max_gross / np.where(gross > 0, gross, 1.0), 1.0))
    if max_margin is not None and margin is not None:
        used = np.abs(carried) @ _rates(margin, out.columns)
        scale = np.minimum(scale, np.where(used > max_margin, max_margin / np.where(used > 0, used, 1.0), 1.0))
    return out.mul(scale, axis=0)


def impact_drag(
    held: pd.DataFrame,
    panel: AssetPanel,
    adv: Mapping[str, float],
    capital: float,
    y: float = 0.5,
    sigma_window: int = 60,
) -> pd.Series:
    """Daily cost of market impact, as a fraction of capital, under the square-root law.

    Trading ``q`` (a multiple of capital) in asset ``i`` costs ``y * sigma_i * sqrt(|q| * capital / ADV_i)`` per unit
    of notional traded, so the day's drag is ``sum_i |q_i| * y * sigma_i * sqrt(|q_i| * capital / ADV_i)``. ``sigma``
    is the trailing daily volatility of the unit pnl (point in time). Roll trades are not included.

    Args:
        held: Positions held per day (``BacktestResult.held``), multiples of capital in notional.
        panel: The assets.
        adv: Average daily traded notional per asset, in the capital's currency (every asset needs one, > 0).
        capital: Capital in the same currency (> 0).
        y: Impact coefficient (order one; 0.5 to 1 in the literature).
        sigma_window: Rows of the volatility estimate.

    Returns:
        Series on the panel index (NaN where the volatility is not yet defined and something traded).
    """
    if not capital > 0 or not y >= 0:
        raise ConfigError(f"need capital > 0 and y >= 0; got {capital}, {y}")
    cols = panel.pnl.columns
    volume = np.array([float(adv.get(str(c), np.nan)) for c in cols])
    if not (np.isfinite(volume) & (volume > 0)).all():
        bad = [str(c) for c, v in zip(cols, volume, strict=True) if not (np.isfinite(v) and v > 0)]
        raise ConfigError(f"missing or non-positive ADV for {', '.join(bad)}")
    h = held.reindex(index=panel.pnl.index, columns=cols).fillna(0.0).to_numpy(dtype=float)
    q = np.abs(np.diff(h, axis=0, prepend=0.0))  # the first row trades its whole position
    sigma = rolling_sigma(panel, sigma_window).ffill().to_numpy()  # a closed market keeps its last volatility
    cost = np.where(q > 0, q * y * sigma * np.sqrt(q * capital / volume), 0.0)
    return pd.Series(np.nansum(cost, axis=1), index=panel.pnl.index, name="impact")


def capacity_curve(
    result: BacktestResult,
    panel: AssetPanel,
    adv: Mapping[str, float],
    capitals: Sequence[float],
    y: float = 0.5,
    sigma_window: int = 60,
) -> pd.DataFrame:
    """Sharpe and return net of impact for a range of capital.

    Args:
        result: A backtest (its ``frame['net']`` and ``held``).
        panel: The assets.
        adv: Average daily traded notional per asset.
        capitals: Capital levels (> 0, non-empty), in the ADV's currency.
        y: Impact coefficient.
        sigma_window: Rows of the volatility estimate.

    Returns:
        Frame ``capital, sharpe, ann_return, impact_drag`` (the last: annual drag), sorted by capital.
    """
    caps = sorted(float(c) for c in capitals)
    if not caps or caps[0] <= 0:
        raise ConfigError("capitals must be a non-empty list of positive numbers")
    net = result.frame.set_index("base_date")["net"]
    rows = []
    for c in caps:
        drag = impact_drag(result.held, panel, adv, c, y, sigma_window).reindex(net.index).fillna(0.0)
        after = net - drag
        sd = float(after.std())
        rows.append(
            {
                "capital": c,
                "sharpe": float(after.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else float("nan"),
                "ann_return": float(after.mean() * TRADING_DAYS),
                "impact_drag": float(drag.mean() * TRADING_DAYS),
            }
        )
    return pd.DataFrame(rows)


def capacity(curve: pd.DataFrame, fraction: float = 0.5) -> float:
    """The capital at which the Sharpe ratio falls to ``fraction`` of its smallest-capital value (log interpolation).

    Args:
        curve: A :func:`capacity_curve` frame.
        fraction: Share of the first Sharpe ratio kept, in ``(0, 1)``.

    Returns:
        The capital, or NaN if the Sharpe never falls that far on the grid (or the first one is not positive).
    """
    if not 0.0 < fraction < 1.0:
        raise ConfigError(f"fraction must be in (0, 1), got {fraction}")
    cap, sharpe = curve["capital"].to_numpy(dtype=float), curve["sharpe"].to_numpy(dtype=float)
    if len(cap) < 2 or not sharpe[0] > 0:
        return float("nan")
    level = fraction * sharpe[0]
    below = np.flatnonzero(sharpe <= level)
    if len(below) == 0:
        return float("nan")
    k = int(below[0])
    if k == 0:
        return float(cap[0])
    w = (sharpe[k - 1] - level) / (sharpe[k - 1] - sharpe[k])
    return float(np.exp(np.log(cap[k - 1]) + w * (np.log(cap[k]) - np.log(cap[k - 1]))))

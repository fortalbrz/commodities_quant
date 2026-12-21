"""Execution realism: liquidity-aware costs, limit-move locks and currency conversion.

The shipped histories carry only ``last_price``; volume, quoted spreads, limits and FX are user-supplied frames or
numbers, and every function here defaults to "no effect". Costs at row ``t`` use data up to ``t`` only.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.panel import AssetPanel, carry_untraded
from commodities_quant.signals.positions import rolling_sigma

logger = logging.getLogger(__name__)

MIN_REF_ROWS = 20
LIMIT_TOL = 0.01


def _check_assets(names: set[str], panel: AssetPanel, what: str) -> None:
    unknown = sorted(names - set(map(str, panel.pnl.columns)))
    if unknown:
        raise ConfigError(f"{what}: unknown asset(s) {unknown}")


def _multiplier(
    panel: AssetPanel,
    volume: pd.DataFrame,
    ref_volume: Mapping[str, float] | None,
    alpha: float,
    clip: tuple[float, float],
) -> np.ndarray:
    _check_assets(set(map(str, volume.columns)), panel, "volume")
    vol = volume.reindex(index=panel.pnl.index, columns=panel.pnl.columns).astype(float)
    n_nan = int(vol[[c for c in vol.columns if str(c) in set(map(str, volume.columns))]].isna().sum().sum())
    if n_nan:
        logger.warning("execution_costs: %d missing volume value(s) are carried forward; none yet = neutral", n_nan)
    vol = vol.ffill()
    if ref_volume is None:
        ref = vol.expanding(min_periods=MIN_REF_ROWS).median()
    else:
        ref = pd.DataFrame(
            {c: float(ref_volume.get(str(c), np.nan)) for c in vol.columns}, index=vol.index, columns=vol.columns
        )
    v, r = vol.to_numpy(), ref.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        mult = np.clip((r / v) ** alpha, clip[0], clip[1])
    mult = np.where(v <= 0, clip[1], mult)  # no volume at all: the worst multiplier
    return np.where(np.isfinite(mult), mult, 1.0)  # no reference or no volume yet: neutral


def execution_costs(
    panel: AssetPanel,
    base: Mapping[str, float] | pd.DataFrame,
    volume: pd.DataFrame | None = None,
    ref_volume: Mapping[str, float] | None = None,
    alpha: float = 0.5,
    clip: tuple[float, float] = (0.25, 4.0),
    slip_sigma: float = 0.0,
    sigma_window: int = 60,
) -> pd.DataFrame:
    """Cost per unit traded for each date and asset: ``base * (ref / volume) ** alpha + slip_sigma * sigma``.

    Args:
        panel: The assets.
        base: Half-spread / commission per unit traded in the asset's unit-pnl units (``2e-4`` = 2 bp of notional): a
            number per asset (absent = 0) or a date x asset frame of quoted spreads.
        volume: Optional date x asset traded volume. Thin days cost more, deep days less; missing values are carried
            forward (none yet = neutral, one warning); zero volume gets the worst multiplier.
        ref_volume: Reference volume per asset (default: the expanding median of ``volume``, neutral until 20 rows).
        alpha: Exponent of the volume ratio (>= 0; 0.5 = square root).
        clip: ``(low, high)`` bounds of the multiplier, ``0 < low <= high``.
        slip_sigma: Shortfall of trading at the close instead of the settlement, as a share of the trailing daily
            volatility of the unit pnl (>= 0).
        sigma_window: Rows of the volatility estimate.

    Returns:
        Frame on the panel's index and columns (never NaN from the liquidity or slippage terms).

    Raises:
        ConfigError: On an unknown asset or a bad ``alpha``, ``clip`` or ``slip_sigma``.
    """
    if not (alpha >= 0 and slip_sigma >= 0 and 0 < clip[0] <= clip[1]):
        raise ConfigError(
            f"need alpha >= 0, slip_sigma >= 0 and 0 < clip[0] <= clip[1]; got {alpha}, {slip_sigma}, {clip}"
        )
    cols = panel.pnl.columns
    if isinstance(base, pd.DataFrame):
        _check_assets(set(map(str, base.columns)), panel, "base")
        cost = base.reindex(index=panel.pnl.index, columns=cols).to_numpy(dtype=float, copy=True)
    else:
        _check_assets(set(map(str, base)), panel, "base")
        cost = np.tile(np.array([float(base.get(str(c), 0.0)) for c in cols]), (len(panel.pnl), 1))
    if volume is not None:
        cost *= _multiplier(panel, volume, ref_volume, alpha, clip)
    if slip_sigma > 0:
        cost += slip_sigma * np.nan_to_num(rolling_sigma(panel, sigma_window).to_numpy(), nan=0.0)
    return pd.DataFrame(cost, index=panel.pnl.index, columns=cols)


def limit_locked(panel: AssetPanel, limit: float | Mapping[str, float], tol: float = LIMIT_TOL) -> pd.DataFrame:
    """Rows where the day's move reached the exchange limit, so the market was locked and no order could fill.

    Args:
        panel: The assets.
        limit: Daily limit in the asset's unit-pnl units (a return for roots, a price move for spreads): one number
            for every asset or asset -> limit (assets not listed are never locked).
        tol: A limit move settles a hair under the limit: ``|pnl| >= limit * (1 - tol)`` counts.

    Returns:
        Boolean frame on the panel (NaN pnl is never locked).

    Raises:
        ConfigError: On a limit <= 0 or an unknown asset.
    """
    cols = panel.pnl.columns
    if isinstance(limit, Mapping):
        _check_assets(set(map(str, limit)), panel, "limit")
        values = np.array([float(limit.get(str(c), np.inf)) for c in cols])
        given = [float(v) for v in limit.values()]
    else:
        values, given = np.full(len(cols), float(limit)), [float(limit)]
    if not all(g > 0 for g in given):
        raise ConfigError(f"limit must be > 0, got {limit}")
    hit = panel.pnl.abs().to_numpy() >= values * (1.0 - tol)
    return pd.DataFrame(hit, index=panel.pnl.index, columns=cols)


def lock_positions(positions: pd.DataFrame, locked: pd.DataFrame, traded: pd.DataFrame | None = None) -> pd.DataFrame:
    """Keep the last tradable position on locked rows (the order could not fill), as on a market holiday.

    Args:
        positions: Date x asset positions.
        locked: Boolean frame from :func:`limit_locked` (reindexed to ``positions``; missing = open).
        traded: The panel's ``traded`` mask. Pass it when positions are NaN on closed rows: a locked row then keeps
            the last position of a row the market was open and unlocked, never the NaN of a closed row (= flat).

    Returns:
        A new frame.
    """
    open_ = ~locked.reindex(index=positions.index, columns=positions.columns).fillna(False).astype(bool)
    if traded is not None:
        open_ &= traded.reindex(index=positions.index, columns=positions.columns).fillna(False).astype(bool)
    return carry_untraded(positions, open_)


def fx_adjust(
    panel: AssetPanel, fx: Mapping[str, pd.Series], currency: Mapping[str, str], base: str = "USD"
) -> AssetPanel:
    """Convert the unit pnl of assets quoted in another currency into ``base``.

    A return becomes ``(1 + r) * fx_t / fx_(t-1) - 1`` (the first row, with no earlier level, is NaN); a price-unit
    pnl becomes ``pnl * fx_t``. Assets not in ``currency`` or already in ``base`` are untouched.

    Args:
        panel: The assets.
        fx: Currency -> price level of one unit of it in ``base`` (> 0, e.g. USD per BRL), carried forward over gaps.
        currency: Asset -> currency it is quoted in.
        base: The reporting currency.

    Returns:
        A new panel (masks unchanged); rows without an FX level are NaN (one warning).

    Raises:
        ConfigError: On an unknown asset, a missing or non-positive FX level.
    """
    _check_assets(set(map(str, currency)), panel, "currency")
    pnl = panel.pnl.copy()
    missing = 0
    for asset, ccy in currency.items():
        if ccy == base:
            continue
        level = fx.get(ccy)
        if level is None:
            raise ConfigError(f"no fx level for currency {ccy!r} (asset {asset})")
        lv = level.reindex(panel.pnl.index.union(level.index)).sort_index().ffill().reindex(panel.pnl.index)
        if (lv.dropna() <= 0).any():
            raise ConfigError(f"fx level for {ccy!r} must be > 0")
        if (
            panel.kinds[asset] == "return"
        ):  # against the level at the asset's previous TRADED row: closed days keep their move
            prev = lv.where(panel.traded[asset]).ffill().shift(1)
            pnl[asset] = (1.0 + pnl[asset]) * lv / prev - 1.0
        else:
            pnl[asset] *= lv
        missing += int(lv.isna().sum())
    if missing:
        logger.warning("fx_adjust: %d row(s) without an fx level are NaN", missing)
    return dataclasses.replace(panel, pnl=pnl)

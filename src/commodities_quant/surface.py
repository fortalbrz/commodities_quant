"""Implied volatility surface of one underlying on one date: interpolation and arbitrage diagnostics.

Within an expiry the implied vol is linear in log-moneyness ``k = ln(K / F)``, flat beyond the quoted range. Across
expiries the total variance ``w = vol^2 t`` is linear in ``t`` at the same ``k``; before the first expiry and after the
last one the nearest expiry's vol is used. Arbitrage in the quotes is reported by :meth:`VolSurface.arbitrage`,
never repaired. Surfaces are small: everything here is host NumPy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.options import black76_price

logger = logging.getLogger(__name__)

ARBITRAGE_COLUMNS = ("kind", "expiry", "k", "amount")
_TOL = 1e-12


@dataclass(frozen=True)
class VolSurface:
    """Implied vols of one underlying on one date.

    Attributes:
        underlying: Root.
        base_date: Quote date.
        expiries: Expiry dates, ascending.
        t: Years to each expiry (ACT/365).
        forwards: Forward of each expiry.
        ks: Sorted log-moneyness points of each expiry.
        vols: Implied vols at those points.
    """

    underlying: str
    base_date: pd.Timestamp
    expiries: tuple[pd.Timestamp, ...]
    t: np.ndarray
    forwards: np.ndarray
    ks: tuple[np.ndarray, ...]
    vols: tuple[np.ndarray, ...]

    def _slices(self, k: np.ndarray) -> np.ndarray:
        """Vol of every expiry at ``k``: shape ``(E, *k.shape)``."""
        return np.stack([np.interp(k, ks, vs) for ks, vs in zip(self.ks, self.vols, strict=True)])

    def vol(self, k: Any, t: Any) -> Any:
        """Implied vol at log-moneyness ``k`` and time ``t`` (broadcast).

        Args:
            k: Log-moneyness ``ln(K / F)``.
            t: Years to expiry.

        Returns:
            Vols (float for scalar inputs).
        """
        k_arr, t_arr = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(t, dtype=float))
        by_slice = self._slices(k_arr)
        ts = self.t
        j = np.clip(np.searchsorted(ts, t_arr, side="right") - 1, 0, len(ts) - 1)
        nxt = np.minimum(j + 1, len(ts) - 1)
        v0 = np.take_along_axis(by_slice, j[None, ...], axis=0)[0]
        v1 = np.take_along_axis(by_slice, nxt[None, ...], axis=0)[0]
        t0, t1 = ts[j], ts[nxt]
        inside = (t_arr > t0) & (nxt > j)
        span = np.where(inside, t1 - t0, 1.0)
        w = v0**2 * t0 + np.where(inside, (t_arr - t0) / span, 0.0) * (v1**2 * t1 - v0**2 * t0)
        safe_t = np.where(inside, t_arr, 1.0)
        interp = np.sqrt(np.maximum(w, 0.0) / safe_t)
        out = np.where(inside, interp, v0)  # outside: j is the nearest expiry (clipped)
        return float(out) if out.ndim == 0 else out

    def vol_at_strike(self, strike: Any, t: Any, forward: Any) -> Any:
        """Implied vol at a strike, with ``k = ln(strike / forward)``.

        Args:
            strike: Strikes.
            t: Years to expiry.
            forward: Forwards.

        Returns:
            Vols.
        """
        return self.vol(np.log(np.asarray(strike, dtype=float) / np.asarray(forward, dtype=float)), t)

    def arbitrage(self) -> pd.DataFrame:
        """Calendar and butterfly violations of the quoted points (logged, never repaired).

        Calendar: total variance falling with time at a quoted ``k`` of two consecutive expiries. Butterfly:
        undiscounted call prices of an expiry increasing or not convex in the strike.

        Returns:
            Frame with :data:`ARBITRAGE_COLUMNS` (``amount``: the size of the violation), empty when clean.
        """
        rows: list[tuple[str, pd.Timestamp, float, float]] = []
        for j in range(len(self.t) - 1):
            ks = np.union1d(self.ks[j], self.ks[j + 1])
            w0 = np.interp(ks, self.ks[j], self.vols[j]) ** 2 * self.t[j]
            w1 = np.interp(ks, self.ks[j + 1], self.vols[j + 1]) ** 2 * self.t[j + 1]
            rows += [
                ("calendar", self.expiries[j + 1], float(k), float(a - b))
                for k, a, b in zip(ks, w0, w1, strict=True)
                if b < a - _TOL
            ]
        for j, (ks, vs) in enumerate(zip(self.ks, self.vols, strict=True)):
            f = float(self.forwards[j])
            strikes = f * np.exp(ks)
            calls = black76_price(f, strikes, self.t[j], vs, 0.0, is_call=True, device="cpu")
            tol = _TOL * f
            slopes = np.diff(calls) / np.diff(strikes)
            for i, s in enumerate(slopes):
                if s > tol:
                    rows.append(("butterfly", self.expiries[j], float(ks[i + 1]), float(s)))
            for i in range(len(slopes) - 1):
                if slopes[i + 1] < slopes[i] - tol:
                    rows.append(("butterfly", self.expiries[j], float(ks[i + 1]), float(slopes[i] - slopes[i + 1])))
        out = pd.DataFrame(rows, columns=list(ARBITRAGE_COLUMNS))
        if not out.empty:
            logger.warning("vol surface %s %s: %d arbitrage violation(s) in the quotes", self.underlying,
                           self.base_date.date(), len(out))  # fmt: skip
        return out


def vol_surface(ivs: pd.DataFrame, otm_only: bool = True) -> VolSurface:
    """Build the surface of one ``(base_date, underlying)`` from :func:`commodities_quant.options.implied_vols`.

    Args:
        ivs: Implied vols (``base_date, underlying, expiry, T, forward, k, iv, otm``).
        otm_only: Keep only out-of-the-money quotes (one side per strike).

    Returns:
        The surface; repeated strikes of an expiry are averaged; expiries without a finite vol are dropped (logged).

    Raises:
        ConfigError: If the frame holds several dates or underlyings, or no finite vol is left.
    """
    keys = ivs[["base_date", "underlying"]].drop_duplicates()
    if len(keys) != 1:
        raise ConfigError(f"a surface needs one (base_date, underlying); got {len(keys)}")
    use = ivs[np.isfinite(ivs["iv"].to_numpy(dtype=float))]
    if otm_only:
        use = use[use["otm"].astype(bool)]
    dropped = sorted(set(ivs["expiry"]) - set(use["expiry"]))
    if dropped:
        logger.warning("vol surface: dropped %d expiry(ies) without a finite vol", len(dropped))
    if use.empty:
        raise ConfigError("no usable implied vol for the surface")
    expiries, ts, forwards, ks, vols = [], [], [], [], []
    for _, group in use.groupby("expiry", sort=True):
        points = group.groupby("k")["iv"].mean().sort_index()
        expiries.append(pd.DatetimeIndex(group["expiry"])[0])
        ts.append(float(group["T"].iloc[0]))
        forwards.append(float(group["forward"].median()))
        ks.append(points.index.to_numpy(dtype=float))
        vols.append(points.to_numpy(dtype=float))
    base_date, underlying = keys.iloc[0]
    return VolSurface(
        str(underlying), pd.Timestamp(base_date), tuple(expiries), np.array(ts), np.array(forwards), tuple(ks),
        tuple(vols),
    )  # fmt: skip

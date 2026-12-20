"""Options on futures: Black-76 prices, Greeks and implied volatility on ``xp``.

European options on a futures price ``f``: strike ``k``, time to expiry ``t`` in years (ACT/365), volatility
``sigma``, continuously compounded rate ``r`` (default 0). Inputs broadcast. Invalid numbers (``f`` or ``k`` <= 0,
NaN) give NaN, never an exception; ``t <= 0`` gives the intrinsic value and ``sigma <= 0`` the discounted intrinsic
value. Host inputs return host (NumPy) arrays; CuPy inputs return CuPy arrays.
"""

from __future__ import annotations

import logging
from types import ModuleType
from typing import Any

import numpy as np

from commodities_quant.backend import array_module, is_device_array, to_numpy
from commodities_quant.special import norm_cdf, norm_pdf

logger = logging.getLogger(__name__)

#: Whether the recorded benchmark (``scripts/bench_options.py``) found the GPU faster end to end for host inputs.
OPTIONS_GPU_PAYS = False

#: Smallest broadcast size sent to the GPU when ``device=None`` and :data:`OPTIONS_GPU_PAYS`.
OPTIONS_GPU_MIN_SIZE = 65_536

GREEKS = ("delta", "gamma", "vega", "theta", "rho")


def _module(arrays: tuple[Any, ...], device: str | None) -> tuple[ModuleType, bool]:
    """Array module to compute with, and whether results go back to the host."""
    if any(is_device_array(a) for a in arrays):
        return array_module("gpu"), False
    if device is not None:
        return array_module(device), True
    if OPTIONS_GPU_PAYS:
        size = int(np.prod(np.broadcast_shapes(*(np.shape(a) for a in arrays))))
        if size >= OPTIONS_GPU_MIN_SIZE:
            return array_module("auto"), True
    return np, True


def _as(xp: ModuleType, value: Any, dtype: Any) -> Any:
    if is_device_array(value):
        return value.astype(dtype)
    return xp.asarray(np.asarray(value, dtype=dtype))


def _black76(f: Any, k: Any, t: Any, sigma: Any, r: Any, is_call: Any, xp: ModuleType, greeks: bool) -> dict[str, Any]:
    f, k, t, s, r = (_as(xp, v, np.float64) for v in (f, k, t, sigma, r))
    call = _as(xp, is_call, bool)
    f, k, t, s, r, call = xp.broadcast_arrays(f, k, t, s, r, call)
    finite = xp.isfinite(f) & xp.isfinite(k) & xp.isfinite(t) & xp.isfinite(s) & xp.isfinite(r)
    valid = finite & (f > 0) & (k > 0)
    alive = valid & (t > 0) & (s > 0)
    fs = xp.where(valid, f, 1.0)
    ks = xp.where(valid, k, 1.0)
    ts = xp.where(alive, t, 1.0)
    ss = xp.where(alive, s, 1.0)
    rs = xp.where(finite, r, 0.0)
    sq = xp.sqrt(ts)
    d1 = (xp.log(fs / ks) + 0.5 * ss * ss * ts) / (ss * sq)
    d2 = d1 - ss * sq
    df = xp.exp(-rs * xp.where(valid & (t > 0), t, 0.0))
    live = xp.where(
        call,
        df * (fs * norm_cdf(d1, xp) - ks * norm_cdf(d2, xp)),
        df * (ks * norm_cdf(-d2, xp) - fs * norm_cdf(-d1, xp)),
    )
    intrinsic = xp.where(call, xp.maximum(fs - ks, 0.0), xp.maximum(ks - fs, 0.0))
    expired = t <= 0
    dead = xp.where(expired, intrinsic, df * intrinsic)
    price = xp.where(alive, live, dead)
    out = {"price": xp.where(valid, price, xp.nan)}
    if not greeks:
        return out
    phi = norm_pdf(d1, xp)
    itm = xp.where(call, (fs > ks).astype(xp.float64), -(fs < ks).astype(xp.float64))
    values = {
        "delta": xp.where(alive, xp.where(call, df * norm_cdf(d1, xp), -df * norm_cdf(-d1, xp)), df * itm),
        "gamma": xp.where(alive, df * phi / (fs * ss * sq), 0.0),
        "vega": xp.where(alive, fs * df * phi * sq, 0.0),
        "theta": xp.where(alive, -fs * df * phi * ss / (2.0 * sq) + rs * price, xp.where(expired, 0.0, rs * price)),
        "rho": xp.where(expired, 0.0, -xp.where(valid, t, 0.0) * price),
    }
    for key in GREEKS:
        out[key] = xp.where(valid, values[key], xp.nan)
    return out


def black76_price(
    f: Any, k: Any, t: Any, sigma: Any, r: Any = 0.0, is_call: Any = True, device: str | None = None
) -> Any:
    """Black-76 price of European options on futures.

    Args:
        f: Futures prices.
        k: Strikes.
        t: Years to expiry.
        sigma: Volatilities.
        r: Continuously compounded rates.
        is_call: True for calls, False for puts (bool or boolean array).
        device: ``"cpu"``, ``"gpu"``, ``"auto"``; None = by input (see the module doc).

    Returns:
        Prices, broadcast; NumPy for host inputs, CuPy for device inputs.
    """
    xp, host = _module((f, k, t, sigma, r, is_call), device)
    price = _black76(f, k, t, sigma, r, is_call, xp, greeks=False)["price"]
    return to_numpy(price) if host else price


def black76_greeks(
    f: Any, k: Any, t: Any, sigma: Any, r: Any = 0.0, is_call: Any = True, device: str | None = None
) -> dict[str, Any]:
    """Black-76 Greeks: delta, gamma, vega (per 1.00 vol), theta (per year, ``-dV/dT``), rho.

    Args:
        f: Futures prices.
        k: Strikes.
        t: Years to expiry.
        sigma: Volatilities.
        r: Continuously compounded rates.
        is_call: True for calls, False for puts.
        device: As in :func:`black76_price`.

    Returns:
        Greek name -> array (broadcast); expired options: delta of the intrinsic value, the others 0.
    """
    xp, host = _module((f, k, t, sigma, r, is_call), device)
    out = _black76(f, k, t, sigma, r, is_call, xp, greeks=True)
    return {k: (to_numpy(out[k]) if host else out[k]) for k in GREEKS}

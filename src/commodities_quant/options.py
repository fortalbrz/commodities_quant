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


#: Volatility bracket of :func:`implied_vol`; a price outside the prices at these vols gives NaN.
IV_LOW = 1e-6
IV_HIGH = 10.0
#: Iteration cap of the bracketed Newton solver.
IV_ITERATIONS = 100
_IV_TOL = 1e-15
#: Largest volatility error the premium's rounding may cause; beyond it the premium does not determine sigma (NaN).
IV_RESOLUTION = 1e-6


def implied_vol(
    price: Any, f: Any, k: Any, t: Any, r: Any = 0.0, is_call: Any = True, device: str | None = None
) -> Any:
    """Black-76 implied volatility of option premiums (vectorised, batch-invariant).

    The premium is undiscounted by ``e^{rt}`` and moved to the out-of-the-money option by put-call parity
    (``c - p = f - k`` undiscounted), then solved by Newton's method inside a shrinking bracket
    ``[IV_LOW, IV_HIGH]`` (bisection whenever a Newton step leaves it). An element stops when its step is below
    ``1e-15 * sigma`` and is never updated again, so its result does not depend on the batch it runs in.

    Args:
        price: Market (discounted) premiums.
        f: Futures prices.
        k: Strikes.
        t: Years to expiry.
        r: Continuously compounded rates.
        is_call: True for calls, False for puts.
        device: As in :func:`black76_price`.

    Returns:
        Volatilities; NaN where the premium is not bracketed by the prices at ``IV_LOW`` and ``IV_HIGH`` (at or
        below intrinsic, at or above the upper bound), where the premium's rounding alone would move sigma by more
        than :data:`IV_RESOLUTION` (deep in the money, almost no time value: the price does not determine sigma),
        ``t <= 0`` or invalid inputs.
    """
    xp, host = _module((price, f, k, t, r, is_call), device)
    price, f, k, t, r = (_as(xp, v, np.float64) for v in (price, f, k, t, r))
    call = _as(xp, is_call, bool)
    price, f, k, t, r, call = xp.broadcast_arrays(price, f, k, t, r, call)
    valid = xp.isfinite(price) & xp.isfinite(f) & xp.isfinite(k) & xp.isfinite(t) & xp.isfinite(r)
    valid &= (f > 0) & (k > 0) & (t > 0)
    fs = xp.where(valid, f, 1.0)
    ks = xp.where(valid, k, 1.0)
    ts = xp.where(valid, t, 1.0)
    und = xp.where(valid, price, 0.0) * xp.exp(xp.where(valid, r, 0.0) * ts)
    otm_call = ks >= fs
    target = xp.where(call == otm_call, und, xp.where(call, und - (fs - ks), und - (ks - fs)))

    def otm_price(sig: Any) -> Any:
        return _black76(fs, ks, ts, sig, 0.0, otm_call, xp, greeks=False)["price"]

    ok = valid & (target > otm_price(xp.full_like(fs, IV_LOW))) & (target < otm_price(xp.full_like(fs, IV_HIGH)))
    lo = xp.full_like(fs, IV_LOW)
    hi = xp.full_like(fs, IV_HIGH)
    sig = xp.clip(xp.sqrt(2.0 * np.pi / ts) * target / fs, IV_LOW, IV_HIGH)
    log_target = xp.log(xp.where(ok, target, 1.0))
    frozen = ~ok
    for _ in range(IV_ITERATIONS):
        if bool(xp.all(frozen)):
            break
        g = _black76(fs, ks, ts, sig, 0.0, otm_call, xp, greeks=True)
        model = g["price"]
        positive = model > 0
        # Newton on ln(price): nearly linear in the far wings, where the price itself is ~exp(-c / sigma^2)
        diff = xp.where(positive, xp.log(xp.where(positive, model, 1.0)) - log_target, -xp.inf)
        hi = xp.where(~frozen & (diff > 0), sig, hi)
        lo = xp.where(~frozen & (diff < 0), sig, lo)
        slope = g["vega"] / xp.where(positive, model, 1.0)  # d ln(price) / d sigma
        steep = positive & (slope > 1e-3 * xp.abs(xp.where(positive, diff, 0.0)))  # step < 1000
        newton = sig - xp.where(steep, diff, 0.0) / xp.where(steep, slope, 1.0)
        nxt = xp.where(steep & (newton > lo) & (newton < hi), newton, 0.5 * (lo + hi))
        done = (xp.abs(nxt - sig) <= _IV_TOL * sig) | (diff == 0)
        sig = xp.where(frozen, sig, nxt)
        frozen |= done
    # the premium's own rounding (about 8 eps x premium, parity included) must not move sigma by more than 1e-6
    noise = 8.0 * np.finfo(np.float64).eps * und
    vega = _black76(fs, ks, ts, sig, 0.0, otm_call, xp, greeks=True)["vega"]
    resolved = noise <= IV_RESOLUTION * vega
    out = xp.where(ok & resolved, sig, xp.nan)
    return to_numpy(out) if host else out

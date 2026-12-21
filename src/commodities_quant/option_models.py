"""Option models beyond Black-76: Bachelier, American options on futures, SVI, hedged P&L and the variance premium.

Pure NumPy (the arrays are small, no GPU path pays). Prices are discounted by ``exp(-r t)``, as in
:func:`~commodities_quant.options.black76_price`; Bachelier vols are in price units per sqrt(year).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from commodities_quant.errors import ConfigError
from commodities_quant.special import norm_cdf, norm_pdf

logger = logging.getLogger(__name__)

_IV_ITER = 100


def _arrays(*values: Any) -> tuple[np.ndarray, ...]:
    return tuple(np.asarray(v, dtype=float) for v in values)


def _sign(is_call: Any) -> np.ndarray:
    return np.where(np.asarray(is_call, dtype=bool), 1.0, -1.0)


def bachelier_price(f: Any, k: Any, t: Any, sigma: Any, r: Any = 0.0, is_call: Any = True) -> Any:
    """Bachelier (normal-model) price of European options on futures; forwards and strikes may be negative.

    Args:
        f: Futures prices.
        k: Strikes.
        t: Years to expiry (>= 0).
        sigma: Normal volatilities, price units per sqrt(year) (>= 0).
        r: Continuously compounded rates.
        is_call: True for calls, False for puts.

    Returns:
        Discounted prices, broadcast (a float for all-scalar input). Expired or zero-vol options are worth their
        (discounted) intrinsic value of the forward.

    Raises:
        ConfigError: If ``t`` or ``sigma`` is negative.
    """
    fs, ks, ts, ss, rs = _arrays(f, k, t, sigma, r)
    if np.any(ts < 0) or np.any(ss < 0):
        raise ConfigError("need t >= 0 and sigma >= 0")
    s = _sign(is_call)
    df = np.exp(-rs * ts)
    sd = ss * np.sqrt(ts)
    intrinsic = np.maximum(s * (fs - ks), 0.0)
    safe = np.where(sd > 0, sd, 1.0)
    d = s * (fs - ks) / safe
    live = df * (s * (fs - ks) * norm_cdf(d, np) + sd * norm_pdf(d, np))
    out = np.where(sd > 0, live, np.where(ts > 0, df * intrinsic, intrinsic))
    return float(out) if out.ndim == 0 else out


def bachelier_greeks(f: Any, k: Any, t: Any, sigma: Any, r: Any = 0.0, is_call: Any = True) -> dict[str, Any]:
    """Bachelier Greeks: delta, gamma, vega (per 1.00 of normal vol), theta (per year, ``-dV/dT``).

    Args:
        f: Futures prices.
        k: Strikes.
        t: Years to expiry (>= 0).
        sigma: Normal volatilities (>= 0).
        r: Continuously compounded rates.
        is_call: True for calls, False for puts.

    Returns:
        Dict of arrays (floats for scalar input); an expired or zero-vol option has delta = discounted step
        function, gamma = vega = 0 and theta = ``r * price``.

    Raises:
        ConfigError: If ``t`` or ``sigma`` is negative.
    """
    fs, ks, ts, ss, rs = _arrays(f, k, t, sigma, r)
    if np.any(ts < 0) or np.any(ss < 0):
        raise ConfigError("need t >= 0 and sigma >= 0")
    s = _sign(is_call)
    df = np.exp(-rs * ts)
    sd = ss * np.sqrt(ts)
    live = sd > 0
    safe = np.where(live, sd, 1.0)
    d = s * (fs - ks) / safe
    phi = norm_pdf(d, np)
    price = np.asarray(bachelier_price(fs, ks, ts, ss, rs, is_call))
    step = np.where(s * (fs - ks) > 0, 1.0, 0.0)
    out = {
        "delta": np.where(live, s * df * norm_cdf(d, np), s * df * step),
        "gamma": np.where(live, df * phi / safe, 0.0),
        "vega": np.where(live, df * np.sqrt(ts) * phi, 0.0),
        "theta": np.where(live, -df * ss * phi / (2.0 * np.sqrt(np.where(ts > 0, ts, 1.0))) + rs * price, rs * price),
    }
    return {key: (float(v) if v.ndim == 0 else v) for key, v in out.items()}


def bachelier_implied_vol(price: Any, f: Any, k: Any, t: Any, r: Any = 0.0, is_call: Any = True) -> Any:
    """Normal implied volatility of option premiums (vectorised).

    The premium is undiscounted, moved to the out-of-the-money option by put-call parity and solved by Newton's
    method inside a shrinking bracket (bisection whenever a step leaves it).

    Args:
        price: Market (discounted) premiums.
        f: Futures prices.
        k: Strikes.
        t: Years to expiry.
        r: Continuously compounded rates.
        is_call: True for calls, False for puts.

    Returns:
        Normal vols, NaN where the premium does not exceed the intrinsic value (one warning) or ``t <= 0``.
    """
    p, fs, ks, ts, rs = _arrays(price, f, k, t, r)
    s = _sign(is_call)
    p, fs, ks, ts, rs, s = np.broadcast_arrays(p, fs, ks, ts, rs, s)
    u = p * np.exp(rs * ts)
    otm = np.where(s * (fs - ks) > 0, u - s * (fs - ks), u)  # parity: the premium of the out-of-the-money option
    side = np.where(s * (fs - ks) > 0, -s, s)  # +1: call, -1: put
    ok = (ts > 0) & (otm > 0) & np.isfinite(otm)
    bad = int(np.sum(~ok & (ts > 0) & np.isfinite(p)))
    if bad:
        logger.warning("bachelier_implied_vol: %d premium(s) at or below intrinsic value; NaN", bad)
    sq = np.sqrt(np.where(ts > 0, ts, 1.0))
    gap = np.abs(fs - ks)
    lo = np.zeros_like(p)
    hi = np.maximum(gap, 1e-12) / sq + otm * np.sqrt(2 * np.pi) / sq + 1.0
    sigma = np.where(ok, np.maximum(otm * np.sqrt(2 * np.pi) / sq, 1e-12), np.nan)
    done = ~ok
    for _ in range(_IV_ITER):
        x = np.where(done, 1.0, sigma)
        d = side * (fs - ks) / (x * sq)
        diff = side * (fs - ks) * norm_cdf(d, np) + x * sq * norm_pdf(d, np) - otm
        lo = np.where(~done & (diff < 0), sigma, lo)
        hi = np.where(~done & (diff >= 0), sigma, hi)
        vega = sq * norm_pdf(d, np)
        new = x - np.where(vega > 1e-300, diff / np.where(vega > 1e-300, vega, 1.0), np.inf)
        new = np.where((new > lo) & (new < hi) & np.isfinite(new), new, 0.5 * (lo + hi))
        converged = np.abs(new - x) <= 1e-15 * np.maximum(np.abs(x), 1.0)
        sigma = np.where(done, sigma, new)
        done |= converged
        if bool(np.all(done)):
            break
    out = np.where(ok, sigma, np.nan)
    return float(out) if out.ndim == 0 else out

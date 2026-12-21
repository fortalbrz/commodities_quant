"""Option models beyond Black-76: Bachelier, American options on futures, SVI, hedged P&L and the variance premium.

Pure NumPy (the arrays are small, no GPU path pays). Prices are discounted by ``exp(-r t)``, as in
:func:`~commodities_quant.options.black76_price`; Bachelier vols are in price units per sqrt(year).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from commodities_quant.errors import ConfigError
from commodities_quant.options import black76_price
from commodities_quant.special import norm_cdf, norm_pdf

logger = logging.getLogger(__name__)

_IV_ITER = 100
_BAW_ITER = 200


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


def _baw_scalar(f: float, k: float, t: float, sigma: float, r: float, call: bool) -> float:
    eu = float(black76_price(f, k, t, sigma, r, call))
    intrinsic = max(f - k, 0.0) if call else max(k - f, 0.0)
    if t <= 0 or sigma <= 0:
        return intrinsic
    if r <= 0:
        return eu  # without discounting an option on a future is never exercised early
    df = np.exp(-r * t)
    big_m, big_k = 2.0 * r / sigma**2, 1.0 - df
    root = np.sqrt(1.0 + 4.0 * big_m / big_k)
    sq = sigma * np.sqrt(t)

    def d1(s: float) -> float:
        return (np.log(s / k) + 0.5 * sigma**2 * t) / sq

    if call:
        q = 0.5 * (1.0 + root)

        def h(s: float) -> float:
            return s - k - float(black76_price(s, k, t, sigma, r, True)) - (1.0 - df * norm_cdf(d1(s), np)) * s / q

        lo, hi = k, k * 4.0
        while h(hi) < 0 and hi < 1e6 * k:
            hi *= 2.0
    else:
        q = 0.5 * (1.0 - root)

        def h(s: float) -> float:
            return k - s - float(black76_price(s, k, t, sigma, r, False)) + (1.0 - df * norm_cdf(-d1(s), np)) * s / q

        lo, hi = k * 1e-6, k
    h_lo_positive = h(lo) > 0
    for _ in range(_BAW_ITER):
        mid = 0.5 * (lo + hi)
        if (h(mid) > 0) == h_lo_positive:
            lo = mid
        else:
            hi = mid
    crit = 0.5 * (lo + hi)
    if call:
        if f >= crit:
            return f - k
        a2 = (crit / q) * (1.0 - df * norm_cdf(d1(crit), np))
        return eu + a2 * (f / crit) ** q
    if f <= crit:
        return k - f
    a1 = -(crit / q) * (1.0 - df * norm_cdf(-d1(crit), np))
    return eu + a1 * (f / crit) ** q


def baw_price(f: Any, k: Any, t: Any, sigma: Any, r: Any = 0.0, is_call: Any = True) -> Any:
    """Barone-Adesi-Whaley (1987) price of American options on futures (cost of carry 0).

    The critical price is found by bisection on the BAW condition; the early-exercise premium is added to the
    Black-76 value. With ``r <= 0`` there is no early-exercise premium and the Black-76 value is returned.

    Args:
        f: Futures prices (> 0: a negative forward needs :func:`bachelier_price`).
        k: Strikes (> 0).
        t: Years to expiry (>= 0).
        sigma: Lognormal volatilities (>= 0).
        r: Continuously compounded rates.
        is_call: True for calls, False for puts.

    Returns:
        Prices, broadcast (a float for all-scalar input); an expired or zero-vol option is worth its intrinsic value.

    Raises:
        ConfigError: If ``t`` or ``sigma`` is negative, or ``f`` or ``k`` is not positive.
    """
    fs, ks, ts, ss, rs = _arrays(f, k, t, sigma, r)
    if np.any(ts < 0) or np.any(ss < 0):
        raise ConfigError("need t >= 0 and sigma >= 0")
    if np.any(fs <= 0) or np.any(ks <= 0):
        raise ConfigError("forwards and strikes must be positive (use bachelier_price for negative prices)")
    cs = np.asarray(is_call, dtype=bool)
    fs, ks, ts, ss, rs, cs = np.broadcast_arrays(fs, ks, ts, ss, rs, cs)
    out = np.array(
        [
            _baw_scalar(*v)
            for v in zip(fs.ravel(), ks.ravel(), ts.ravel(), ss.ravel(), rs.ravel(), cs.ravel(), strict=True)
        ]
    )
    out = out.reshape(fs.shape)
    return float(out) if out.ndim == 0 else out


def american_tree(
    f: float, k: float, t: float, sigma: float, r: float = 0.0, is_call: bool = True, steps: int = 500
) -> float:
    """Cox-Ross-Rubinstein binomial price of an American option on a future (the check for :func:`baw_price`).

    Args:
        f: Futures price.
        k: Strike.
        t: Years to expiry.
        sigma: Lognormal volatility.
        r: Continuously compounded rate.
        is_call: True for a call.
        steps: Tree steps (>= 1).

    Returns:
        The price; intrinsic value when ``t <= 0`` or ``sigma <= 0``.

    Raises:
        ConfigError: If ``steps < 1``.
    """
    if steps < 1:
        raise ConfigError(f"steps must be >= 1, got {steps}")
    sgn = 1.0 if is_call else -1.0
    if t <= 0 or sigma <= 0:
        return max(sgn * (f - k), 0.0)
    dt = t / steps
    u = np.exp(sigma * np.sqrt(dt))
    p = (1.0 - 1.0 / u) / (u - 1.0 / u)
    disc = np.exp(-r * dt)
    prices = f * u ** np.arange(steps, -steps - 1, -2, dtype=float)
    value = np.maximum(sgn * (prices - k), 0.0)
    for i in range(steps - 1, -1, -1):
        prices = f * u ** np.arange(i, -i - 1, -2, dtype=float)
        value = np.maximum(disc * (p * value[:-1] + (1.0 - p) * value[1:]), np.maximum(sgn * (prices - k), 0.0))
    return float(value[0])

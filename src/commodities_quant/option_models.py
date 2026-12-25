"""Option models beyond Black-76: Bachelier, American options on futures, SVI, SABR, hedged P&L, the variance premium.

Pure NumPy (the arrays are small, no GPU path pays). Prices are discounted by ``exp(-r t)``, as in
:func:`~commodities_quant.options.black76_price`; Bachelier vols are in price units per sqrt(year).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.options import GREEKS, black76_greeks, black76_price, implied_vol
from commodities_quant.special import norm_cdf, norm_cdf2, norm_pdf

logger = logging.getLogger(__name__)

_IV_ITER = 100
_BAW_ITER = 60
#: Below this discount (``1 - exp(-r t)``) an American option on a future is priced as the European one.
_NO_DISCOUNT = 1e-12
#: Bjerksund-Stensland split of the life of the option (golden section), and elements priced at once (memory).
_BJS_SPLIT = 0.5 * (np.sqrt(5.0) - 1.0)
_BJS_CHUNK = 20_000
#: Exponents are cut here to stay finite; the terms cut multiply a probability that is zero in double precision.
_MAX_EXP = 700.0

EUROPEAN_MODELS = ("black76", "bachelier")
AMERICAN_MODELS = ("baw", "bjs", "tree")
#: Default model of each exercise style.
STYLES = {"european": "black76", "american": "baw"}
#: Tree steps when none are given.
TREE_STEPS = 500
#: Bumps of the central differences: future (in standard deviations of its log), time (relative), rate (absolute).
_BUMP_F, _BUMP_T, _BUMP_R = 0.01, 3e-4, 1e-5
#: Volatility bracket of :func:`american_implied_vol`, and the tolerance (relative in the vol) and cap of its search.
_AM_VOL_LOW, _AM_VOL_HIGH = 1e-4, 10.0
_ROOT_TOL, _ROOT_ITER = 1e-12, 100
_SABR_MIN_POINTS = 3
_SABR_MAX_RHO = 0.9999
#: SABR search: Levenberg-Marquardt starts taken from the grid, passes that match the level of each start, and step cap.
_SABR_STARTS, _SABR_LEVEL_ITER, _SABR_ITER = 5, 10, 300
#: A SABR density factor below this counts as arbitrage (its derivatives are numerical: rounding is about 1e-7).
_SABR_G_TOL = -1e-6


def _arrays(*values: Any) -> tuple[np.ndarray, ...]:
    return tuple(np.asarray(v, dtype=float) for v in values)


def _clean(fs: np.ndarray, ks: np.ndarray, ts: np.ndarray, ss: np.ndarray, rs: np.ndarray, *, positive: bool = False):
    """Broadcast the inputs and swap bad rows (NaN, ``t < 0``, ``sigma < 0``, optionally ``f, k <= 0``) for safe ones.

    Returns the cleaned arrays and the boolean mask of bad rows; callers set those results to NaN (one warning).
    """
    fs, ks, ts, ss, rs = np.broadcast_arrays(fs, ks, ts, ss, rs)
    bad = ~(np.isfinite(fs) & np.isfinite(ks) & np.isfinite(ts) & np.isfinite(ss) & np.isfinite(rs))
    bad = bad | ~(ts >= 0) | ~(ss >= 0)
    if positive:
        bad = bad | ~(fs > 0) | ~(ks > 0)
    if bad.any():
        logger.warning("%d invalid row(s) (NaN, t < 0, sigma < 0 or non-positive price); result NaN", int(bad.sum()))
    one = np.ones_like(fs)
    return (np.where(bad, one, fs), np.where(bad, one, ks), np.where(bad, one, ts), np.where(bad, one, ss),
            np.where(bad, 0.0, rs), bad)  # fmt: skip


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
        (discounted) intrinsic value of the forward; a row with NaN, ``t < 0`` or ``sigma < 0`` is NaN (one warning).
    """
    fs, ks, ts, ss, rs, bad = _clean(*_arrays(f, k, t, sigma, r))
    s = _sign(is_call)
    df = np.exp(-rs * ts)
    sd = ss * np.sqrt(ts)
    intrinsic = np.maximum(s * (fs - ks), 0.0)
    safe = np.where(sd > 0, sd, 1.0)
    d = s * (fs - ks) / safe
    live = df * (s * (fs - ks) * norm_cdf(d, np) + sd * norm_pdf(d, np))
    out = np.where(bad, np.nan, np.where(sd > 0, live, np.where(ts > 0, df * intrinsic, intrinsic)))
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
        function, gamma = vega = 0 and theta = ``r * price``. Bad rows (NaN, ``t < 0``, ``sigma < 0``) are NaN.
    """
    fs, ks, ts, ss, rs, bad = _clean(*_arrays(f, k, t, sigma, r))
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
        "rho": -ts * price,
    }
    out = {key: np.where(bad, np.nan, v) for key, v in out.items()}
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
    hi = np.where(ok, hi, 1.0)
    for _ in range(200):  # the upper bracket doubles until it prices at least the premium
        d_hi = side * (fs - ks) / (hi * sq)
        too_low = ok & (side * (fs - ks) * norm_cdf(d_hi, np) + hi * sq * norm_pdf(d_hi, np) < otm)
        if not too_low.any():
            break
        hi = np.where(too_low, hi * 2.0, hi)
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


def _baw_live(
    f: np.ndarray, k: np.ndarray, t: np.ndarray, sigma: np.ndarray, r: np.ndarray, phi: np.ndarray
) -> np.ndarray:
    """BAW prices of 1-D arrays with ``t, sigma, r > 0``: the critical price by vectorised bisection."""
    call = phi > 0
    eu = np.asarray(black76_price(f, k, t, sigma, r, call, device="cpu"))
    df = np.exp(-r * t)
    root = np.sqrt(1.0 + 4.0 * (2.0 * r / sigma**2) / (1.0 - df))
    q = 0.5 * (1.0 + phi * root)  # q2 for calls, q1 for puts
    sq = sigma * np.sqrt(t)

    def d1(s: np.ndarray) -> np.ndarray:
        return (np.log(s / k) + 0.5 * sigma**2 * t) / sq

    def h(s: np.ndarray) -> np.ndarray:
        eu_s = np.asarray(black76_price(s, k, t, sigma, r, call, device="cpu"))
        return phi * (s - k) - eu_s - phi * (1.0 - df * norm_cdf(phi * d1(s), np)) * s / q

    lo = np.where(call, k, k * 1e-6)
    hi = np.where(call, k * 4.0, k)
    for _ in range(20):  # a call's upper bracket doubles until h >= 0
        grow = call & (h(hi) < 0) & (hi < 1e6 * k)
        if not grow.any():
            break
        hi = np.where(grow, hi * 2.0, hi)
    lo_positive = h(lo) > 0
    for _ in range(_BAW_ITER):
        mid = 0.5 * (lo + hi)
        same = (h(mid) > 0) == lo_positive
        lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
    crit = 0.5 * (lo + hi)
    early = np.where(call, f >= crit, f <= crit)
    ratio = np.where(early, 1.0, f / crit)
    premium = phi * (crit / q) * (1.0 - df * norm_cdf(phi * d1(crit), np)) * ratio**q
    return np.where(early, phi * (f - k), eu + premium)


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
        A row with NaN, ``t < 0``, ``sigma < 0`` or ``f, k <= 0`` is NaN (one warning). BAW is an approximation: it can
        miss a fine binomial tree by several per cent for long tenors with high carry (t of several years, r above
        10 %); use :func:`american_tree` there.

    """
    cs = np.asarray(is_call, dtype=bool)
    shape = np.broadcast_shapes(*(np.shape(x) for x in (f, k, t, sigma, r)), cs.shape)
    fs, ks, ts, ss, rs, bad = _clean(*_arrays(f, k, t, sigma, r), positive=True)
    fs, ks, ts, ss, rs, bad, cs = (np.broadcast_to(x, shape).ravel() for x in (fs, ks, ts, ss, rs, bad, cs))
    phi = np.where(cs, 1.0, -1.0)
    out = np.maximum(phi * (fs - ks), 0.0)
    live = (ts > 0) & (ss > 0) & (-np.expm1(-rs * ts) > _NO_DISCOUNT) & ~bad
    european = (ts > 0) & (ss > 0) & ~live & ~bad  # no discounting: no early-exercise premium
    out[european] = np.asarray(black76_price(fs, ks, ts, ss, rs, cs, device="cpu"))[european]
    if live.any():
        out[live] = _baw_live(fs[live], ks[live], ts[live], ss[live], rs[live], phi[live])
    out[bad] = np.nan
    out = out.reshape(shape)
    return float(out) if out.ndim == 0 else out


def _bjs_rule(x: np.ndarray, t: np.ndarray, sigma: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Value of the two-step exercise rule of Bjerksund and Stensland (2002) for a call, strike 1, 1-D arrays.

    ``x = f / k`` with ``t, sigma, r > 0``. The rule exercises when the future first touches ``i2`` before ``t1`` or
    ``i1`` between ``t1`` and ``t``; the triggers are the authors' trigger function at the times ``t`` and ``t1``. Every
    exponent is taken together with its power of ``x`` so nothing overflows.
    """
    q = 2.0 * r / sigma**2
    slope = q / (np.sqrt(0.25 + q) + 0.5)  # beta - 1, without the cancellation at small rates
    beta = 1.0 + slope
    t1 = _BJS_SPLIT * t
    i1, i2 = (1.0 - np.expm1(-2.0 * sigma * np.sqrt(u) * slope) / slope for u in (t1, t))
    lx, l1, l2 = np.log(np.minimum(x, i2)), np.log(i1), np.log(i2)  # at or above i2 the option is exercised (below)
    rho = float(np.sqrt(_BJS_SPLIT))
    s1, s = sigma * np.sqrt(t1), sigma * np.sqrt(t)

    def scaled(log_scale: np.ndarray, probability: np.ndarray) -> np.ndarray:
        return np.exp(np.minimum(log_scale, _MAX_EXP)) * probability

    def phi(power: Any, base: np.ndarray, lh: Any) -> np.ndarray:
        """First period, ``i2`` as barrier: ``E[x_t1 ^ power]`` discounted, on paths ending below ``exp(lh)``."""
        d = -(lx - lh + (power - 0.5) * sigma**2 * t1) / s1
        image = (2.0 * power - 1.0) * (l2 - lx)
        return scaled(base, norm_cdf(d, np)) - scaled(base + image, norm_cdf(d - 2.0 * (l2 - lx) / s1, np))

    def psi(power: Any, base: np.ndarray, lh: Any) -> np.ndarray:
        """Both periods: barrier ``i2`` until ``t1``, ``i1`` afterwards, on paths ending below ``exp(lh)``."""
        kappa = 2.0 * power - 1.0
        d1, d = (power - 0.5) * sigma**2 * t1, (power - 0.5) * sigma**2 * t
        e1, e2 = (lx - l1 + d1) / s1, (2.0 * l2 - lx - l1 + d1) / s1
        e3, e4 = (lx - l1 - d1) / s1, (2.0 * l2 - lx - l1 - d1) / s1
        f1, f2 = (lx - lh + d) / s, (2.0 * l2 - lx - lh + d) / s
        f3, f4 = (2.0 * l1 - lx - lh + d) / s, (lx + 2.0 * l1 - lh - 2.0 * l2 + d) / s
        return (
            scaled(base, norm_cdf2(-e1, -f1, rho, np))
            - scaled(base + kappa * (l2 - lx), norm_cdf2(-e2, -f2, rho, np))
            - scaled(base + kappa * (l1 - lx), norm_cdf2(-e3, -f3, -rho, np))
            + scaled(base + kappa * (l1 - l2), norm_cdf2(-e4, -f4, -rho, np))
        )

    # discount and power of x of the three payoffs: the rebate (x / i) ^ beta (no discount left), the future, the strike
    up2, up1 = beta * (lx - l2), beta * (lx - l1)
    now, later = -r * t1, -r * t
    a2, a1 = i2 - 1.0, i1 - 1.0
    value = (
        a2 * np.exp(up2) - a2 * phi(beta, up2, l2)
        + phi(1.0, lx + now, l2) - phi(1.0, lx + now, l1)
        - phi(0.0, now, l2) + phi(0.0, now, l1)
        + a1 * phi(beta, up1, l1) - a1 * psi(beta, up1, l1)
        + psi(1.0, lx + later, l1) - psi(1.0, lx + later, 0.0)
        - psi(0.0, later, l1) + psi(0.0, later, 0.0)
    )  # fmt: skip
    return np.where(x >= i2, x - 1.0, value)


def bjs_price(f: Any, k: Any, t: Any, sigma: Any, r: Any = 0.0, is_call: Any = True) -> Any:
    """Bjerksund-Stensland (2002) price of American options on futures (cost of carry 0).

    The holder follows a simple rule: exercise when the future touches one flat trigger in the first 61.8 % of the
    life, another one after that. The rule can be valued in closed form (bivariate normal). The best rule is worth at
    least as much, so the result is a lower bound: **it may underprice, never overprice**. It is floored at the
    European and the intrinsic value, which are lower bounds too. A put is a call with the future and the strike
    swapped. With ``r <= 0`` there is no early-exercise premium and the Black-76 value is returned.

    Size of the shortfall against a binomial tree (future at 0.4 to 2.5 times the strike, up to three years, vols 15 to
    60 %, rates 1 to 10 %): within 20 % of the money at most 0.16 % of the strike up to half a year, 0.21 % up to one
    year and 0.73 % up to three. It is largest deep in the money, before the trigger: about 3.2 % of the option's price
    (5.1 % of the strike) at a vol of 60 % and three years. On average :func:`baw_price` errs less up to about two years
    (up to about half a year within 20 % of the money); at three years this formula is usually the closer one.
    :func:`baw_price` can err on either side.

    Args:
        f: Futures prices (> 0: a negative forward needs :func:`bachelier_price`).
        k: Strikes (> 0).
        t: Years to expiry (>= 0).
        sigma: Lognormal volatilities (>= 0).
        r: Continuously compounded rates.
        is_call: True for calls, False for puts.

    Returns:
        Prices, broadcast (a float for all-scalar input); an expired or zero-vol option is worth its intrinsic value.
        A row with NaN, ``t < 0``, ``sigma < 0`` or ``f, k <= 0`` is NaN (one warning).
    """
    cs = np.asarray(is_call, dtype=bool)
    shape = np.broadcast_shapes(*(np.shape(x) for x in (f, k, t, sigma, r)), cs.shape)
    fs, ks, ts, ss, rs, bad = _clean(*_arrays(f, k, t, sigma, r), positive=True)
    fs, ks, ts, ss, rs, bad, cs = (np.broadcast_to(x, shape).ravel() for x in (fs, ks, ts, ss, rs, bad, cs))
    out = np.maximum(np.where(cs, fs - ks, ks - fs), 0.0)
    alive = np.flatnonzero((ts > 0) & (ss > 0) & ~bad)
    for i in range(0, alive.size, _BJS_CHUNK):
        j = alive[i : i + _BJS_CHUNK]
        european = np.asarray(black76_price(fs[j], ks[j], ts[j], ss[j], rs[j], cs[j], device="cpu"))
        early = -np.expm1(-rs[j] * ts[j]) > _NO_DISCOUNT
        out[j] = np.where(early, np.maximum(out[j], european), european)
        j = j[early]
        if j.size:
            up, strike = np.where(cs[j], fs[j], ks[j]), np.where(cs[j], ks[j], fs[j])
            out[j] = np.maximum(out[j], strike * _bjs_rule(up / strike, ts[j], ss[j], rs[j]))
    out[bad] = np.nan
    out = out.reshape(shape)
    return float(out) if out.ndim == 0 else out


def american_tree(
    f: float, k: float, t: float, sigma: float, r: float = 0.0, is_call: bool = True, steps: int = TREE_STEPS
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


def _tree_prices(steps: int, *args: np.ndarray) -> np.ndarray:
    """:func:`american_tree` of each element of 1-D arrays without bad rows (a loop: slow for many options)."""
    rows = zip(*args, strict=True)
    prices = [
        american_tree(float(f), float(k), float(t), float(s), float(r), bool(c), steps) for f, k, t, s, r, c in rows
    ]
    return np.array(prices, dtype=float)


def _american(model: str, steps: int, *args: np.ndarray) -> np.ndarray:
    """Prices of 1-D arrays without bad rows by one of :data:`AMERICAN_MODELS`."""
    if model == "tree":
        return _tree_prices(steps, *args)
    return np.asarray((baw_price if model == "baw" else bjs_price)(*args))


def _american_inputs(
    model: str, steps: int, is_call: Any, *values: Any
) -> tuple[tuple[np.ndarray, ...], np.ndarray, Any]:
    """Check the model, broadcast and flatten ``f, k, t, sigma, r, is_call``; bad rows come back safe and marked."""
    if model not in AMERICAN_MODELS:
        raise ConfigError(f"model must be one of {', '.join(AMERICAN_MODELS)}, got {model!r}")
    if steps < 1:
        raise ConfigError(f"steps must be >= 1, got {steps}")
    cs = np.asarray(is_call, dtype=bool)
    shape = np.broadcast_shapes(*(np.shape(x) for x in values), cs.shape)
    *clean, bad = (np.broadcast_to(x, shape).ravel() for x in _clean(*_arrays(*values), positive=True))
    return (*clean, np.broadcast_to(cs, shape).ravel()), bad, shape


def american_greeks(
    f: Any,
    k: Any,
    t: Any,
    sigma: Any,
    r: Any = 0.0,
    is_call: Any = True,
    model: str = "baw",
    steps: int = TREE_STEPS,
) -> dict[str, Any]:
    """Greeks of the American models by central differences: delta, gamma, vega (per 1.00 vol), theta (per year), rho.

    The formulas move the future by 0.01 standard deviations of its log over the life of the option, the time by
    0.03 % and the rate by 0.00001. The tree moves the future by two nodes and the time by two steps, so that all
    prices come from one lattice and its discretisation error cancels. Vega needs no price of its own: a price depends
    on ``sigma sqrt(t)`` and ``r t`` only, hence ``vega = 2 (t dV/dt - r dV/dr) / sigma`` exactly. A rate within the
    bump above zero uses the slope for rising rates, because the early-exercise premium starts there. Near the exercise
    trigger the Greeks of the approximations are less accurate than their prices (gamma most of all).

    Args:
        f: Futures prices (> 0).
        k: Strikes (> 0).
        t: Years to expiry (>= 0).
        sigma: Lognormal volatilities (>= 0).
        r: Continuously compounded rates.
        is_call: True for calls, False for puts.
        model: ``baw``, ``bjs`` or ``tree``.
        steps: Tree steps (>= 3; ``tree`` only).

    Returns:
        Greek name -> array (floats for scalar input). An expired or zero-vol option has the delta of its intrinsic
        value and zeros; a bad row (see :func:`baw_price`) is NaN.

    Raises:
        ConfigError: An unknown model, or fewer than 3 steps for the tree.
    """
    if model == "tree" and steps < 3:
        raise ConfigError(f"tree Greeks need steps >= 3, got {steps}")
    (fs, ks, ts, ss, rs, cs), bad, shape = _american_inputs(model, steps, is_call, f, k, t, sigma, r)
    itm = np.where(cs, (fs > ks) * 1.0, (fs < ks) * -1.0)
    out = {name: (itm if name == "delta" else np.zeros_like(fs)) for name in GREEKS}
    live = (ts > 0) & (ss > 0) & ~bad
    if live.any():
        fl, kl, tl, sl, rl, cl = (x[live] for x in (fs, ks, ts, ss, rs, cs))
        tree = model == "tree"
        width = sl * np.sqrt(tl) * (2.0 / np.sqrt(steps) if tree else _BUMP_F)
        up, down = fl * np.exp(width), fl * np.exp(-width)
        mid = _american(model, steps, fl, kl, tl, sl, rl, cl)
        rise = (_american(model, steps, up, kl, tl, sl, rl, cl) - mid) / (up - fl)
        fall = (mid - _american(model, steps, down, kl, tl, sl, rl, cl)) / (fl - down)
        out["delta"][live] = ((fl - down) * rise + (up - fl) * fall) / (up - down)
        out["gamma"][live] = 2.0 * (rise - fall) / (up - down)
        dt, more = (2.0 / steps, 2) if tree else (_BUMP_T, 0)
        longer = _american(model, steps + more, fl, kl, tl * (1.0 + dt), sl, rl, cl)
        shorter = _american(model, steps - more, fl, kl, tl * (1.0 - dt), sl, rl, cl)
        slope_t = (longer - shorter) / (2.0 * dt * tl)
        high, low = rl + _BUMP_R, np.where(rl >= 0, np.maximum(rl - _BUMP_R, 0.0), rl - _BUMP_R)
        richer, poorer = (_american(model, steps, fl, kl, tl, sl, rate, cl) for rate in (high, low))
        slope_r = (richer - poorer) / (high - low)
        out["theta"][live], out["rho"][live] = -slope_t, slope_r
        out["vega"][live] = 2.0 * (tl * slope_t - rl * slope_r) / sl
    result = {name: np.where(bad, np.nan, v).reshape(shape) for name, v in out.items()}
    return {name: (float(v) if v.ndim == 0 else v) for name, v in result.items()}


def _bracketed_root(
    func: Callable[[np.ndarray, np.ndarray], np.ndarray], low: float, high: float, size: int
) -> np.ndarray:
    """Roots of ``size`` increasing functions on ``[low, high]`` by Chandrupatla's method.

    Inverse quadratic steps, or bisection where they are not safe. ``func(x, at)`` evaluates the elements ``at``.
    NaN where the bracket holds no root.
    """
    out, at = np.full(size, np.nan), np.arange(size)
    a, b = np.full(size, high), np.full(size, low)
    fa, fb = func(a, at), func(b, at)
    keep = (fa > 0) & (fb < 0)
    a, b, fa, fb, at = (x[keep] for x in (a, b, fa, fb, at))
    frac = np.full(at.size, 0.5)
    for _ in range(_ROOT_ITER):
        if at.size == 0:
            break
        x = a + frac * (b - a)
        fx = func(x, at)
        same = (fx > 0) == (fa > 0)
        c, fc = np.where(same, a, b), np.where(same, fa, fb)  # the last point replaced
        b, fb = np.where(same, b, a), np.where(same, fb, fa)
        a, fa = x, fx
        best = np.where(np.abs(fa) < np.abs(fb), a, b)
        width = np.abs(b - a)
        done = (width < _ROOT_TOL) | (fa == 0)
        out[at[done]] = np.where(fa == 0, a, best)[done]
        a, b, c, fa, fb, fc, width, at = (v[~done] for v in (a, b, c, fa, fb, fc, width, at))
        if at.size == 0:
            break
        with np.errstate(divide="ignore", invalid="ignore"):
            xi, ph = (a - b) / (c - b), (fa - fb) / (fc - fb)
            quad = (ph**2 < xi) & ((1.0 - ph) ** 2 < 1.0 - xi)
            step = fa / (fb - fa) * fc / (fb - fc) + (c - a) / (b - a) * fa / (fc - fa) * fb / (fc - fb)
        frac = np.where(quad & np.isfinite(step), step, 0.5)
        edge = 0.5 * _ROOT_TOL / width
        frac = np.clip(frac, edge, 1.0 - edge)
    return out


def american_implied_vol(
    price: Any,
    f: Any,
    k: Any,
    t: Any,
    r: Any = 0.0,
    is_call: Any = True,
    model: str = "baw",
    steps: int = TREE_STEPS,
) -> Any:
    """Implied volatility of American premiums by a bracketed root search on the log of the vol.

    One element takes about 15 prices of the model.

    Args:
        price: Market premiums.
        f: Futures prices (> 0).
        k: Strikes (> 0).
        t: Years to expiry.
        r: Continuously compounded rates.
        is_call: True for calls, False for puts.
        model: ``baw``, ``bjs`` or ``tree``.
        steps: Tree steps (``tree`` only).

    Returns:
        Lognormal vols, broadcast (a float for all-scalar input). NaN (one warning) where the premium is at or below
        the intrinsic value (every vol low enough to exercise now gives that price), not below the price at a vol of
        1000 %, or ``t <= 0``; NaN for bad inputs.
    """
    premium = np.asarray(price, dtype=float)
    shape = np.broadcast_shapes(*(np.shape(x) for x in (premium, f, k, t, r, is_call)))
    (fs, ks, ts, _, rs, cs), bad, _ = _american_inputs(model, steps, np.broadcast_to(is_call, shape), f, k, t, 1.0, r)
    p = np.broadcast_to(premium, shape).ravel()
    excess = p - np.maximum(np.where(cs, fs - ks, ks - fs), 0.0)
    itm = np.where(cs, fs > ks, fs < ks)
    ok = ~bad & (ts > 0) & np.isfinite(p) & (excess > np.where(itm, 1e-12 * ks, 0.0))
    out = np.full(p.shape, np.nan)
    if ok.any():
        fl, kl, tl, rl, cl, target = (x[ok] for x in (fs, ks, ts, rs, cs, p))

        def miss(log_vol: np.ndarray, at: np.ndarray) -> np.ndarray:
            return _american(model, steps, fl[at], kl[at], tl[at], np.exp(log_vol), rl[at], cl[at]) - target[at]

        root = _bracketed_root(miss, np.log(_AM_VOL_LOW), np.log(_AM_VOL_HIGH), target.size)
        out[ok] = np.exp(root)
    missing = int((np.isnan(out) & ~bad & np.isfinite(p)).sum())
    if missing:
        logger.warning("american_implied_vol: %d premium(s) without an implied vol (at or below intrinsic, above every "
                       "model price, or expired); NaN", missing)  # fmt: skip
    out = out.reshape(shape)
    return float(out) if out.ndim == 0 else out


def resolve_model(
    model: str | None = None, style: str | None = None, defaults: Mapping[str, Any] | None = None
) -> tuple[str, str]:
    """The model and the exercise style of a request that names either, both or neither.

    Args:
        model: ``black76``, ``bachelier`` (European), ``baw``, ``bjs``, ``tree`` (American) or None.
        style: ``european``, ``american`` or None.
        defaults: ``[parameters.price_option]`` of the settings: ``default_style`` when neither is named, and the
            ``european_model`` and ``american_model`` of a style without a model (default: :data:`STYLES`).

    Returns:
        ``(model, style)``: no model gives the style's default, neither gives that of the default style.

    Raises:
        ConfigError: An unknown name, or a model that does not price the style.
    """
    given = defaults or {}
    if model is None and style is None:
        style = given.get("default_style", "european")
    if style is not None and style not in STYLES:
        raise ConfigError(f"style must be european or american, got {style!r}")
    if model is None and style is not None:
        model = given.get(f"{style}_model", STYLES[style])
    if model not in EUROPEAN_MODELS + AMERICAN_MODELS:
        raise ConfigError(f"model must be one of {', '.join(EUROPEAN_MODELS + AMERICAN_MODELS)}, got {model!r}")
    own = "american" if model in AMERICAN_MODELS else "european"
    if style is not None and style != own:
        use = "baw, bjs or tree" if style == "american" else "black76 or bachelier"
        raise ConfigError(f"{model} prices {own} options; for {style} use {use}")
    return model, own


@dataclass(frozen=True)
class OptionValue:
    """Prices of one model, with their Greeks when asked for.

    Attributes:
        model: The model used.
        style: ``european`` or ``american``.
        price: Prices, broadcast.
        greeks: Greek name -> values (delta, gamma, vega, theta, rho), or None.
    """

    model: str
    style: str
    price: Any
    greeks: dict[str, Any] | None = None


def price_option(
    f: Any,
    k: Any,
    t: Any,
    sigma: Any,
    r: Any = 0.0,
    is_call: Any = True,
    *,
    model: str | None = None,
    style: str | None = None,
    greeks: bool = False,
    steps: int = TREE_STEPS,
    device: str | None = None,
) -> OptionValue:
    """Price options on futures with any model of the package (the command and the API call this).

    Args:
        f: Futures prices.
        k: Strikes.
        t: Years to expiry.
        sigma: Volatilities (lognormal; for ``bachelier`` in price units per sqrt(year)).
        r: Continuously compounded rates.
        is_call: True for calls, False for puts.
        model: See :func:`resolve_model` (a bad choice raises ``ConfigError``).
        style: ``european`` or ``american``; see :func:`resolve_model`.
        greeks: Compute the Greeks too.
        steps: Tree steps (``tree`` only).
        device: As in :func:`~commodities_quant.options.black76_price` (``black76`` only).

    Returns:
        :class:`OptionValue`.
    """
    model, style = resolve_model(model, style)
    args = (f, k, t, sigma, r, is_call)
    if model == "black76":
        return OptionValue(
            model, style, black76_price(*args, device), black76_greeks(*args, device) if greeks else None
        )
    if model == "bachelier":
        return OptionValue(model, style, bachelier_price(*args), bachelier_greeks(*args) if greeks else None)
    if model == "tree":
        flat, bad, shape = _american_inputs(model, steps, is_call, f, k, t, sigma, r)
        price = np.full(bad.shape, np.nan)
        price[~bad] = _tree_prices(steps, *(x[~bad] for x in flat))
        price = float(price[0]) if shape == () else price.reshape(shape)
    else:
        price = (baw_price if model == "baw" else bjs_price)(*args)
    return OptionValue(model, style, price, american_greeks(*args, model, steps) if greeks else None)


def option_vol(
    price: Any,
    f: Any,
    k: Any,
    t: Any,
    r: Any = 0.0,
    is_call: Any = True,
    *,
    model: str | None = None,
    style: str | None = None,
    steps: int = TREE_STEPS,
    device: str | None = None,
) -> Any:
    """Implied volatility of premiums with any model of the package.

    Args:
        price: Market premiums.
        f: Futures prices.
        k: Strikes.
        t: Years to expiry.
        r: Continuously compounded rates.
        is_call: True for calls, False for puts.
        model: See :func:`resolve_model` (a bad choice raises ``ConfigError``).
        style: ``european`` or ``american``; see :func:`resolve_model`.
        steps: Tree steps (``tree`` only).
        device: As in :func:`~commodities_quant.options.implied_vol` (``black76`` only).

    Returns:
        Vols in the model's unit; NaN where the premium has none.
    """
    model, _ = resolve_model(model, style)
    if model == "black76":
        return implied_vol(price, f, k, t, r, is_call, device)
    if model == "bachelier":
        return bachelier_implied_vol(price, f, k, t, r, is_call)
    return american_implied_vol(price, f, k, t, r, is_call, model, steps)


@dataclass(frozen=True)
class SviParams:
    """Raw SVI total-variance parameters: ``w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2))``.

    Attributes:
        a: Level.
        b: Wing slope scale (>= 0).
        rho: Skew in [-1, 1].
        m: Horizontal shift.
        sigma: Smile width (> 0).
    """

    a: float
    b: float
    rho: float
    m: float
    sigma: float


@dataclass(frozen=True)
class SviFit:
    """A fitted SVI slice and its arbitrage report.

    Attributes:
        params: Fitted parameters (NaN when ``ok`` is False).
        rmse: Root mean squared error in total variance (NaN when ``ok`` is False).
        min_g: Smallest butterfly density factor ``g(k)`` on the check grid (>= 0 means no butterfly arbitrage).
        butterfly_ok: ``min_g >= -1e-8``.
        n: Points used.
        ok: True when a fit was produced.
    """

    params: SviParams
    rmse: float
    min_g: float
    butterfly_ok: bool
    n: int
    ok: bool


_SVI_MIN_POINTS = 5
_G_TOL = -1e-8


def svi_total_variance(params: SviParams, k: Any) -> Any:
    """Raw SVI total implied variance at log-moneyness ``k``.

    Args:
        params: SVI parameters.
        k: Log-moneyness ``ln(K / F)``.

    Returns:
        ``w(k)`` (float for scalar ``k``).

    Raises:
        ConfigError: If ``sigma <= 0``, ``b < 0`` or ``rho`` is outside [-1, 1].
    """
    if any(np.isnan(x) for x in (params.a, params.b, params.rho, params.m, params.sigma)):
        nan = np.full(np.shape(k), np.nan)  # a failed fit flows through as NaN
        return float(nan) if nan.ndim == 0 else nan
    if not params.sigma > 0:
        raise ConfigError(f"SVI sigma must be > 0, got {params.sigma}")
    if not (-1.0 <= params.rho <= 1.0) or params.b < 0:
        raise ConfigError(f"SVI needs b >= 0 and rho in [-1, 1], got b={params.b}, rho={params.rho}")
    x = np.asarray(k, dtype=float) - params.m
    out = params.a + params.b * (params.rho * x + np.sqrt(x * x + params.sigma**2))
    return float(out) if out.ndim == 0 else out


def svi_butterfly(params: SviParams, k: Any = None) -> float:
    """Smallest Gatheral-Jacquier density factor ``g(k)`` of a slice (>= 0: no butterfly arbitrage).

    ``g = (1 - k w' / 2w)^2 - w'^2 / 4 (1 / w + 1 / 4) + w'' / 2``; the risk-neutral density is ``g / sqrt(2 pi w)``
    times a positive factor.

    Args:
        params: SVI parameters.
        k: Check grid; default ``linspace(-2, 2, 801)`` around the shift ``m``.

    Returns:
        ``min g(k)`` over the grid (-inf where ``w <= 0``). Parameters are validated as in
        :func:`svi_total_variance`.
    """
    if np.isnan(params.sigma):
        return float("nan")
    grid = params.m + np.linspace(-2.0, 2.0, 801) if k is None else np.asarray(k, dtype=float)
    w = np.asarray(svi_total_variance(params, grid))
    x = grid - params.m
    r = np.sqrt(x * x + params.sigma**2)
    w1 = params.b * (params.rho + x / r)
    w2 = params.b * params.sigma**2 / r**3
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (1.0 - grid * w1 / (2.0 * w)) ** 2 - w1**2 / 4.0 * (1.0 / w + 0.25) + w2 / 2.0
    g = np.where(w > 0, g, -np.inf)
    return float(np.min(g))


def _svi_inner(k: np.ndarray, w: np.ndarray, m: float, s: float) -> tuple[float, SviParams]:
    """Zeliade reduction: for fixed ``(m, sigma)`` the other three parameters solve a linear least squares."""
    y = (k - m) / s
    r = np.sqrt(y * y + 1.0)
    design = np.column_stack([np.ones_like(y), y, r])
    _, d, c = np.linalg.lstsq(design, w, rcond=None)[0]
    c = float(np.clip(c, 0.0, 2.0 * s))  # c = b sigma; Lee's wing bound b (1 + |rho|) <= 2
    dmax = min(c, 2.0 * s - c)
    d = float(np.clip(d, -dmax, dmax))
    a = float(np.mean(w - d * y - c * r))
    rho = d / c if c > 0 else 0.0
    a = max(a, -c * np.sqrt(1.0 - rho * rho) + 1e-12)  # keeps min w positive
    resid = a + d * y + c * r - w
    return float(np.sum(resid * resid)), SviParams(a, c / s, rho, m, s)


def svi_fit(k: Any, w: Any) -> SviFit:
    """Fit a raw SVI slice to total variances by Zeliade's reduction (grid over ``(m, sigma)``, linear solve inside).

    The linear part is projected on ``0 <= b sigma <= 2 sigma``, ``|rho| <= 1`` and Lee's wing bound
    ``b (1 + |rho|) <= 2``, and the level is lifted so that the minimum variance stays positive. The density
    condition is not imposed: it is measured (``min_g``) and reported, never assumed.

    Args:
        k: Log-moneyness points.
        w: Total variances ``sigma_impl^2 t`` at those points.

    Returns:
        :class:`SviFit`; ``ok`` False (NaN parameters, one warning) with fewer than 5 finite points.

    Raises:
        ConfigError: If ``k`` and ``w`` differ in length.
    """
    ka, wa = np.asarray(k, dtype=float), np.asarray(w, dtype=float)
    if ka.shape != wa.shape or ka.ndim != 1:
        raise ConfigError(f"k and w must be 1-D with the same length, got {ka.shape} and {wa.shape}")
    keep = np.isfinite(ka) & np.isfinite(wa) & (wa > 0)
    ka, wa = ka[keep], wa[keep]
    nan = float("nan")
    if ka.size < _SVI_MIN_POINTS or np.ptp(ka) <= 0:
        logger.warning("svi_fit: %d usable point(s), need %d; no fit", ka.size, _SVI_MIN_POINTS)
        return SviFit(SviParams(nan, nan, nan, nan, nan), nan, nan, False, int(ka.size), False)
    span = float(np.ptp(ka))
    m_lo, m_hi = float(ka.min() - 0.5 * span), float(ka.max() + 0.5 * span)
    s_lo, s_hi = 0.01 * span, 2.0 * span
    best = (np.inf, SviParams(nan, nan, nan, nan, nan))
    for _ in range(8):
        for m in np.linspace(m_lo, m_hi, 21):
            for s in np.geomspace(s_lo, s_hi, 21):
                cand = _svi_inner(ka, wa, float(m), float(s))
                if cand[0] < best[0]:
                    best = cand
        m0, s0 = best[1].m, best[1].sigma
        dm, f = (m_hi - m_lo) / 10.0, (s_hi / s_lo) ** 0.1
        m_lo, m_hi, s_lo, s_hi = m0 - dm, m0 + dm, s0 / f, s0 * f
    params = best[1]
    rmse = float(np.sqrt(best[0] / ka.size))
    grid = np.linspace(ka.min() - 0.5 * span, ka.max() + 0.5 * span, 801)
    min_g = svi_butterfly(params, grid)
    return SviFit(params, rmse, min_g, min_g >= _G_TOL, int(ka.size), True)


def svi_calendar_violations(slices: Any, k: Any = None) -> float:
    """Largest fall of total variance from one expiry to the next, over a log-moneyness grid (0: none).

    Calendar arbitrage-free slices ordered by expiry have ``w`` non-decreasing at every ``k``.

    Args:
        slices: :class:`SviParams` ordered by increasing expiry.
        k: Check grid; default ``linspace(-1, 1, 401)``.

    Returns:
        ``min over k and neighbouring expiries of (w_next - w_prev)``, capped at 0 (so a clean surface gives 0.0).
        Parameters are validated as in :func:`svi_total_variance`.
    """
    grid = np.linspace(-1.0, 1.0, 401) if k is None else np.asarray(k, dtype=float)
    ws = [np.asarray(svi_total_variance(p, grid)) for p in slices if not np.isnan(p.sigma)]  # failed fits are skipped
    gaps = [float(np.min(nxt - prev)) for prev, nxt in pairwise(ws)]
    return min([0.0, *gaps])


def svi_skew(params: SviParams, t: float, k: float = 0.1) -> float:
    """Skew of a slice: implied vol at ``-k`` minus implied vol at ``+k`` (positive: puts richer than calls).

    Args:
        params: SVI parameters.
        t: Years to expiry (> 0).
        k: Log-moneyness distance (> 0).

    Returns:
        The vol difference in vol units.

    Raises:
        ConfigError: If ``t <= 0`` or ``k <= 0``.
    """
    if not (t > 0 and k > 0):
        raise ConfigError(f"need t > 0 and k > 0, got t={t}, k={k}")
    lo = np.sqrt(float(svi_total_variance(params, -k)) / t)
    hi = np.sqrt(float(svi_total_variance(params, k)) / t)
    return float(lo - hi)


def _skew_ratio(z: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """``z / x(z)`` of Hagan's formula, exact down to ``z = 0`` (``log1p``; ``x`` is odd in ``(z, rho)``)."""
    a, p = np.abs(z), np.where(z < 0, -rho, rho)
    root = np.hypot(a - p, np.sqrt(1.0 - p * p))  # sqrt(1 - 2 p a + a^2)
    x = np.log1p(a * (a - 2.0 * p + root + 1.0) / ((root + 1.0) * (1.0 - p)))
    return np.where(a > 0, a / np.where(a > 0, x, 1.0), 1.0)


def _hagan(f: Any, k: Any, t: Any, alpha: Any, beta: float, rho: Any, nu: Any) -> np.ndarray:
    """Lognormal vol of Hagan et al. (2002), equation 2.17a, on valid inputs."""
    b = 1.0 - beta
    log_fk = np.log(f / k)
    mid = (f * k) ** (0.5 * b)
    wing = 1.0 + b**2 / 24.0 * log_fk**2 + b**4 / 1920.0 * log_fk**4
    drift = (
        b**2 / 24.0 * (alpha / mid) ** 2 + 0.25 * rho * beta * nu * alpha / mid + (2.0 - 3.0 * rho**2) / 24.0 * nu**2
    )
    return alpha / (mid * wing) * _skew_ratio(nu / alpha * mid * log_fk, rho) * (1.0 + drift * t)


def _hagan_normal(f: Any, k: Any, t: Any, alpha: Any, rho: Any, nu: Any) -> np.ndarray:
    """Normal vol of the same paper for ``beta = 0``, on valid inputs."""
    return alpha * _skew_ratio(nu / alpha * (f - k), rho) * (1.0 + (2.0 - 3.0 * rho**2) / 24.0 * nu**2 * t)


def _check_beta(beta: float) -> None:
    if not 0.0 <= beta <= 1.0:
        raise ConfigError(f"beta must be in [0, 1], got {beta}")


def _sabr(f: Any, k: Any, t: Any, alpha: Any, rho: Any, nu: Any, beta: float, normal: bool) -> Any:
    fs, ks, ts, al, rh, vv = np.broadcast_arrays(*_arrays(f, k, t, alpha, rho, nu))
    good = np.isfinite(fs) & np.isfinite(ks) & np.isfinite(ts) & np.isfinite(al) & np.isfinite(vv)
    good = good & (ts >= 0) & (al > 0) & (np.abs(rh) < 1) & (vv >= 0)
    if not normal:
        good = good & (fs > 0) & (ks > 0)
    fs, ks, ts, al, rh, vv = (
        np.where(good, x, y) for x, y in ((fs, 1.0), (ks, 1.0), (ts, 0.0), (al, 1.0), (rh, 0.0), (vv, 0.0))
    )
    out = _hagan_normal(fs, ks, ts, al, rh, vv) if normal else _hagan(fs, ks, ts, al, beta, rh, vv)
    good &= out > 0
    if not good.all():
        logger.warning("sabr: %d invalid row(s) (NaN, t < 0, alpha <= 0, |rho| >= 1, nu < 0, a non-positive price in "
                       "the lognormal version, or an expansion that gives no positive vol); result NaN",
                       int((~good).sum()))  # fmt: skip
    out = np.where(good, out, np.nan)
    return float(out) if out.ndim == 0 else out


def sabr_vol(f: Any, k: Any, t: Any, alpha: Any, beta: float, rho: Any, nu: Any) -> Any:
    """Lognormal (Black) implied vol of the SABR model by the formula of Hagan et al. (2002).

    The model is ``dF = a F^beta dW``, ``da = nu a dZ``, ``corr(dW, dZ) = rho``, ``a(0) = alpha``. The formula is an
    expansion for short expiries: it loses accuracy when ``nu^2 t`` is not small, and at low strikes it can imply a
    negative density (see :func:`sabr_density`).

    Args:
        f: Futures prices (> 0; for others see :func:`sabr_normal_vol`).
        k: Strikes (> 0).
        t: Years to expiry (>= 0).
        alpha: Initial vol (> 0), in units of ``F^(1 - beta)`` per sqrt(year).
        beta: Elasticity in [0, 1], one number, chosen by the caller.
        rho: Correlation, inside (-1, 1).
        nu: Vol of vol (>= 0).

    Returns:
        Vols, broadcast (a float for all-scalar input); an invalid row is NaN (one warning). A beta outside [0, 1]
        raises ``ConfigError``.
    """
    _check_beta(beta)
    return _sabr(f, k, t, alpha, rho, nu, beta, normal=False)


def sabr_normal_vol(f: Any, k: Any, t: Any, alpha: Any, rho: Any, nu: Any) -> Any:
    """Normal (Bachelier) implied vol of the SABR model with ``beta = 0``: any sign of the future and the strike.

    Args:
        f: Futures prices.
        k: Strikes.
        t: Years to expiry (>= 0).
        alpha: Initial normal vol (> 0), price units per sqrt(year).
        rho: Correlation, inside (-1, 1).
        nu: Vol of vol (>= 0).

    Returns:
        Vols for :func:`bachelier_price`, broadcast (a float for all-scalar input); an invalid row is NaN (one warning).
    """
    return _sabr(f, k, t, alpha, rho, nu, 0.0, normal=True)


@dataclass(frozen=True)
class SabrParams:
    """SABR parameters of one expiry.

    Attributes:
        alpha: Initial vol (> 0).
        beta: Elasticity in [0, 1], fixed by the caller.
        rho: Correlation, inside (-1, 1).
        nu: Vol of vol (>= 0).
    """

    alpha: float
    beta: float
    rho: float
    nu: float


@dataclass(frozen=True)
class SabrFit:
    """A fitted SABR smile and its arbitrage report.

    Attributes:
        params: Fitted parameters (NaN when ``ok`` is False).
        rmse: Root mean squared error in vol units (NaN when ``ok`` is False).
        min_g: Smallest density factor (:func:`sabr_density`) on the check grid: the quoted strikes widened by half
            their range on each side (the range of the log strikes, unless normal).
        butterfly_ok: ``min_g`` is not below zero (tolerance 1e-6).
        n: Points used.
        ok: True when a fit was produced.
        arbitrage: ``(lowest, highest)`` strike of every stretch of the check grid with a negative density, in order.
        note: Why there is no fit, that the search stopped before it settled, or where the fit allows arbitrage; empty
            when clean.
    """

    params: SabrParams
    rmse: float
    min_g: float
    butterfly_ok: bool
    n: int
    ok: bool
    arbitrage: tuple[tuple[float, float], ...] = ()
    note: str = ""


def sabr_density(params: SabrParams, f: float, k: Any, t: float, normal: bool = False) -> Any:
    """Risk-neutral density of a SABR smile over that of a flat smile at the same strike's vol.

    A negative value is a butterfly arbitrage: a call spread around the strike with a negative price. The derivatives
    of the formula in the strike are central differences.

    Args:
        params: SABR parameters.
        f: Futures price.
        k: Strikes.
        t: Years to expiry (> 0).
        normal: The smile is :func:`sabr_normal_vol` (else :func:`sabr_vol`).

    Returns:
        Density factors, one per strike (1 everywhere for a flat smile); -inf where the formula gives no positive vol,
        NaN for the parameters of a failed fit.
    """
    strikes = np.atleast_1d(np.asarray(k, dtype=float))
    p, step = params, 1e-4

    def total(shift: float) -> np.ndarray:
        if normal:
            return _hagan_normal(f, strikes + shift, t, p.alpha, p.rho, p.nu) * np.sqrt(t)
        return _hagan(f, strikes * np.exp(shift), t, p.alpha, p.beta, p.rho, p.nu) ** 2 * t

    if normal:
        step *= p.alpha * np.sqrt(t)
    with np.errstate(all="ignore"):  # a degenerate fit (alpha near 0) overflows: reported below as -inf
        mid, up, down = total(0.0), total(step), total(-step)
        d1, d2 = (up - down) / (2.0 * step), (up - 2.0 * mid + down) / step**2
        if normal:
            g = (1.0 + (f - strikes) / mid * d1) ** 2 + mid * d2
        else:
            x = np.log(strikes / f)
            g = (1.0 - x * d1 / (2.0 * mid)) ** 2 - d1**2 / 4.0 * (1.0 / mid + 0.25) + d2 / 2.0
    out = np.where((mid > 0) & np.isfinite(g), g, np.nan if np.isnan(p.alpha) else -np.inf)
    return float(out[0]) if np.ndim(k) == 0 else out


def _sabr_search(
    model: Callable[[np.ndarray], np.ndarray], vol: np.ndarray, level: float, t: float
) -> tuple[np.ndarray, bool]:
    """Least squares over ``(ln alpha, rho nu, nu sqrt(1 - rho^2))``: a grid of starts, then Levenberg-Marquardt.

    ``alpha`` is not the at-the-money vol: the expiry term of the formula moves the level too, by more the larger ``nu``
    and ``t`` are. So every start gets the ``alpha`` that matches the mean quote (else the starts are ranked by their
    level, not by their shape), and every step is tried as it is and with its level matched again (else the search
    crawls along a curved valley between ``alpha`` and ``nu``).

    Returns:
        The best point, and whether its search settled within the step cap.
    """

    def match_level(theta: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            shift = np.log(vol.mean() / model(theta).mean(axis=1))
        out = theta.copy()
        out[:, 0] += np.where(np.isfinite(shift), shift, 0.0)
        return out

    def errors(theta: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return np.nan_to_num(model(theta) - vol, nan=1e6, posinf=1e6, neginf=-1e6)

    rho, nu = np.meshgrid(np.linspace(-0.9, 0.9, 13), np.geomspace(0.05, 4.0, 14) / max(np.sqrt(t), 0.25))
    starts = np.stack([np.full(rho.size, level), (rho * nu).ravel(), (nu * np.sqrt(1.0 - rho**2)).ravel()], axis=1)
    for _ in range(_SABR_LEVEL_ITER):
        starts = match_level(starts)
    order = np.argsort((errors(starts) ** 2).sum(axis=1), kind="stable")[:_SABR_STARTS]
    best, best_cost, best_settled = starts[order[0]], np.inf, False
    for start in starts[order]:
        theta = start
        error = errors(theta[None])[0]
        cost, damp, settled = float(error @ error), 1e-3, False
        for _ in range(_SABR_ITER):
            step = 1e-6 * np.eye(3)
            jac = (errors(theta + step) - errors(theta - step)).T / 2e-6
            grad, hess = jac.T @ error, jac.T @ jac
            move = np.linalg.solve(hess + damp * np.diag(np.diag(hess) + 1e-12), -grad)
            plain = (theta + move)[None]
            points = np.concatenate([plain, match_level(plain)])
            trials = errors(points)
            costs = (trials**2).sum(axis=1)
            pick = int(costs.argmin())
            new = float(costs[pick])
            if new < cost:
                gain = cost - new
                theta, error, cost, damp = points[pick], trials[pick], new, max(damp / 10.0, 1e-12)
                settled = gain <= 1e-14 * cost or bool(np.abs(move).max() < 1e-12)
            else:
                damp *= 10.0
                settled = damp > 1e12
            if settled:
                break
        if cost < best_cost:
            best, best_cost, best_settled = theta, cost, settled
    return best, best_settled


def sabr_fit(f: float, k: Any, t: float, vol: Any, beta: float, normal: bool = False) -> SabrFit:
    """Fit ``alpha``, ``rho`` and ``nu`` of one expiry to implied vols, ``beta`` fixed by the caller.

    Beta and rho both tilt the smile, so quotes of one expiry cannot tell them apart: choose beta first (1 lognormal,
    0 normal, 0.5 between). The fit is not constrained to be free of arbitrage: the density is checked beyond the
    quoted strikes and what fails is reported in the result and logged. Quotes close to the money say little about
    ``rho`` and ``nu``: the search can then reach its step cap before it settles, which is reported the same way.

    Args:
        f: Futures price of the expiry.
        k: Strikes, 1-D.
        t: Years to expiry (> 0).
        vol: Implied vols at those strikes: lognormal, or normal with ``normal=True``.
        beta: Elasticity in [0, 1]; 0 with ``normal=True``.
        normal: Fit :func:`sabr_normal_vol`, for prices near or below zero.

    Returns:
        :class:`SabrFit`; ``ok`` False (NaN parameters, a note, one warning) with fewer than 3 usable strikes, or a
        future or expiry the model cannot use. Points that are NaN or not positive are left out.

    Raises:
        ConfigError: If ``k`` and ``vol`` differ in length, or beta is out of range.
    """
    _check_beta(beta)
    if normal and beta > 0.0:
        raise ConfigError(f"beta must be 0 for the normal version, got {beta}")
    ks, vs = np.asarray(k, dtype=float), np.asarray(vol, dtype=float)
    if ks.shape != vs.shape or ks.ndim != 1:
        raise ConfigError(f"k and vol must be 1-D with the same length, got {ks.shape} and {vs.shape}")
    keep = np.isfinite(ks) & np.isfinite(vs) & (vs > 0) & (normal | (ks > 0))
    ks, vs = ks[keep], vs[keep]
    count = int(ks.size)
    note = ""
    if np.unique(ks).size < _SABR_MIN_POINTS:
        note = f"no fit: {np.unique(ks).size} usable strike(s), need {_SABR_MIN_POINTS}"
    elif not (np.isfinite(t) and t > 0):
        note = f"no fit: t must be > 0, got {t}"
    elif not (np.isfinite(f) and (normal or f > 0)):
        note = f"no fit: the future is {f}; a price at or below zero needs normal=True"
    nan = float("nan")
    if note:
        logger.warning("sabr_fit: %s", note)
        return SabrFit(SabrParams(nan, beta, nan, nan), nan, nan, False, count, False, (), note)

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nu = np.hypot(theta[:, 1], theta[:, 2])
        rho = np.where(nu > 0, theta[:, 1] / np.where(nu > 0, nu, 1.0), 0.0)
        return np.exp(theta[:, 0]), np.clip(rho, -_SABR_MAX_RHO, _SABR_MAX_RHO), nu

    def model(theta: np.ndarray) -> np.ndarray:
        alpha, rho, nu = (x[:, None] for x in unpack(theta))
        return _hagan_normal(f, ks, t, alpha, rho, nu) if normal else _hagan(f, ks, t, alpha, beta, rho, nu)

    near = float(vs[np.argmin(np.abs(ks - f))])  # the quote closest to the money sets the starting level
    theta, settled = _sabr_search(model, vs, np.log(near if normal else near * f ** (1.0 - beta)), t)
    params = SabrParams(float(unpack(theta[None])[0][0]), float(beta), *(float(x[0]) for x in unpack(theta[None])[1:]))
    rmse = float(np.sqrt(np.mean((model(theta[None])[0] - vs) ** 2)))
    axis = ks if normal else np.log(ks)
    span = float(np.ptp(axis))
    grid = np.linspace(axis.min() - 0.5 * span, axis.max() + 0.5 * span, 801)
    grid = grid if normal else np.exp(grid)
    g = np.asarray(sabr_density(params, f, grid, t, normal))
    min_g = float(g.min())
    notes = (
        [] if settled else [f"the search had not settled after {_SABR_ITER} iterations; the parameters are uncertain"]
    )
    if min_g >= _SABR_G_TOL:
        for note in notes:
            logger.warning("sabr_fit: %s", note)
        return SabrFit(params, rmse, min_g, True, count, True, (), "; ".join(notes))
    edges = np.diff(np.concatenate([[0], (g < _SABR_G_TOL).astype(int), [0]]))  # +1 opens a stretch, -1 closes it
    firsts, lasts = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    stretches = tuple((float(grid[i]), float(grid[j])) for i, j in zip(firsts, lasts, strict=True))
    where = " and ".join(f"{low:.6g} to {high:.6g}" for low, high in stretches)
    notes.append(f"butterfly arbitrage at strikes {where} (smallest density factor {min_g:.3g})")
    note = "; ".join(notes)
    logger.warning("sabr_fit: %s", note)
    return SabrFit(params, rmse, min_g, False, count, True, stretches, note)


def delta_hedged_pnl(
    f: Any, k: float, t: Any, sigma: Any, r: float = 0.0, is_call: bool = True
) -> dict[str, np.ndarray]:
    """Daily P&L of a long Black-76 option hedged with the future, split into gamma, theta and vega.

    Each day's attribution uses the Greeks of the previous day: ``gamma = 0.5 Gamma dF^2``, ``theta = Theta dt``,
    ``vega = Vega dsigma``, ``pnl = dV - Delta dF`` and ``residual = pnl - gamma - theta - vega`` (higher-order
    terms and the rate).

    Args:
        f: Futures prices, one per day (>= 2).
        k: Strike.
        t: Years to expiry at each day (strictly decreasing).
        sigma: Implied vol at each day (scalar or one per day).
        r: Continuously compounded rate.
        is_call: True for a call.

    Returns:
        Dict of arrays of length ``len(f) - 1``: ``pnl``, ``gamma``, ``theta``, ``vega``, ``residual``.

    Raises:
        ConfigError: If fewer than two days, mismatched lengths or ``t`` not strictly decreasing.
    """
    fs, ts = np.asarray(f, dtype=float), np.asarray(t, dtype=float)
    sa = np.asarray(sigma, dtype=float)
    if fs.ndim != 1 or fs.size < 2:
        raise ConfigError("need at least two days")
    if ts.shape != fs.shape or (sa.size != 1 and sa.shape != fs.shape):
        raise ConfigError(f"f, t and sigma must have the same length, got {fs.shape}, {ts.shape}, {sa.shape}")
    ss = np.broadcast_to(sa.reshape(()) if sa.size == 1 else sa, fs.shape)
    if np.any(np.diff(ts) >= 0):
        raise ConfigError("t must be strictly decreasing (time passes)")
    value = np.asarray(black76_price(fs, k, ts, ss, r, is_call))
    greeks = black76_greeks(fs[:-1], k, ts[:-1], ss[:-1], r, is_call)
    df, dt, dsig = np.diff(fs), -np.diff(ts), np.diff(ss)
    pnl = np.diff(value) - greeks["delta"] * df
    gamma = 0.5 * greeks["gamma"] * df**2
    theta = greeks["theta"] * dt
    vega = greeks["vega"] * dsig
    return {"pnl": pnl, "gamma": gamma, "theta": theta, "vega": vega, "residual": pnl - gamma - theta - vega}


def iv_minus_rv(iv: pd.Series, returns: pd.Series, window: int = 21, periods: int = 252) -> pd.Series:
    """Point-in-time variance-premium predictor: implied vol minus trailing realised vol.

    Only returns up to each row enter, so it is a legitimate signal (positive: options dear, sell volatility).

    Args:
        iv: Annualised implied vol (e.g. the 30-day at-the-money vol), indexed by date.
        returns: Daily returns of the underlying (any index; aligned on ``iv``'s dates, missing = NaN).
        window: Trailing rows for the realised vol (>= 2).
        periods: Rows per year.

    Returns:
        Series on ``iv``'s index; NaN until ``window`` returns exist.

    Raises:
        ConfigError: If ``window < 2``.
    """
    if window < 2:
        raise ConfigError(f"window must be >= 2, got {window}")
    if returns.index.has_duplicates or iv.index.has_duplicates:
        raise ConfigError("duplicate dates in the index")
    rv = returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(periods)
    return iv - rv.reindex(iv.index)


def variance_risk_premium(iv: pd.Series, returns: pd.Series, horizon: int = 21, periods: int = 252) -> pd.Series:
    """Realised variance risk premium: ``iv^2`` minus the variance realised over the NEXT ``horizon`` rows.

    This looks into the future by construction: use it to evaluate a signal such as :func:`iv_minus_rv`, never as
    one.

    Args:
        iv: Annualised implied vol, indexed by date.
        returns: Daily returns of the underlying.
        horizon: Rows ahead (>= 1).
        periods: Rows per year.

    Returns:
        Series on ``iv``'s index; NaN where fewer than ``horizon`` later returns exist.

    Raises:
        ConfigError: If ``horizon < 1``.
    """
    if horizon < 1:
        raise ConfigError(f"horizon must be >= 1, got {horizon}")
    if returns.index.has_duplicates or iv.index.has_duplicates:
        raise ConfigError("duplicate dates in the index")
    fwd = (returns**2).rolling(horizon, min_periods=horizon).mean().shift(-horizon) * periods
    return iv**2 - fwd.reindex(iv.index)

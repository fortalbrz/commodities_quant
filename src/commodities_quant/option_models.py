"""Option models beyond Black-76: Bachelier, American options on futures, SVI, hedged P&L and the variance premium.

Pure NumPy (the arrays are small, no GPU path pays). Prices are discounted by ``exp(-r t)``, as in
:func:`~commodities_quant.options.black76_price`; Bachelier vols are in price units per sqrt(year).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.options import black76_greeks, black76_price
from commodities_quant.special import norm_cdf, norm_pdf

logger = logging.getLogger(__name__)

_IV_ITER = 100
_BAW_ITER = 60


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
    premium = phi * (crit / q) * (1.0 - df * norm_cdf(phi * d1(crit), np)) * (f / crit) ** q
    early = np.where(call, f >= crit, f <= crit)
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
    live = (ts > 0) & (ss > 0) & (-np.expm1(-rs * ts) > 1e-12) & ~bad
    european = (ts > 0) & (ss > 0) & ~live & ~bad  # no discounting: no early-exercise premium
    out[european] = np.asarray(black76_price(fs, ks, ts, ss, rs, cs, device="cpu"))[european]
    if live.any():
        out[live] = _baw_live(fs[live], ks[live], ts[live], ss[live], rs[live], phi[live])
    out[bad] = np.nan
    out = out.reshape(shape)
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

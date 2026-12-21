"""Tail-risk models on a return series: GARCH filtered simulation, EVT, VaR backtests, stress and attribution.

Pure NumPy. Returns are log returns; losses are positive numbers in the return's unit (a fraction of capital). A data
problem (too short, flat, NaN) gives a NaN result with a note and a log line, never an exception; only a bad argument
raises :class:`~commodities_quant.errors.ConfigError`.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from commodities_quant.errors import ConfigError
from commodities_quant.risk import var_es

logger = logging.getLogger(__name__)

#: Fewest finite returns for a GARCH fit.
MIN_GARCH = 100
#: Fewest tail exceedances for a generalised Pareto fit.
MIN_EXCEEDANCES = 20
_PERSISTENCE_MAX = 0.9999


@dataclass(frozen=True)
class GarchFit:
    """Gaussian GARCH(1,1) fit with variance targeting.

    Attributes:
        omega: Constant of the variance recursion.
        alpha: Weight of the last squared shock.
        beta: Weight of the last variance.
        mean: Sample mean removed from the returns.
        loglik: Gaussian log-likelihood.
        sigma: Conditional volatility of each finite return (the one used for that day's shock).
        resid: Standardised residuals ``(r - mean) / sigma``.
        next_sigma2: Variance forecast for the day after the last return.
        n: Finite returns used.
        ok: False when no fit was possible (parameters NaN).
    """

    omega: float
    alpha: float
    beta: float
    mean: float
    loglik: float
    sigma: np.ndarray
    resid: np.ndarray
    next_sigma2: float
    n: int
    ok: bool


@dataclass(frozen=True)
class TailRisk:
    """VaR and ES from a tail model (positive = loss, a fraction of capital).

    Attributes:
        method: ``fhs`` or ``evt``.
        level: Confidence level.
        horizon: Days.
        var: Value at risk (NaN when the model could not be fitted).
        es: Expected shortfall.
        n: Observations (``fhs``) or exceedances over the threshold (``evt``).
        xi: Tail index of the fitted Pareto (``evt``; NaN otherwise).
        note: Why the result is NaN, else empty.
    """

    method: str
    level: float
    horizon: int
    var: float
    es: float
    n: int
    xi: float = math.nan
    note: str = ""


def _finite(returns: Any) -> np.ndarray:
    arr = np.asarray(returns, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def _check(level: float, horizon: int = 1) -> None:
    if not 0.0 < level < 1.0:
        raise ConfigError(f"level must be in (0, 1), got {level}")
    if horizon < 1:
        raise ConfigError(f"horizon must be >= 1, got {horizon}")


def _nan_garch(n: int) -> GarchFit:
    nan = math.nan
    empty = np.empty(0)
    return GarchFit(nan, nan, nan, nan, nan, empty, empty, nan, n, False)


def _nll(e2: np.ndarray, v: float, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Negative Gaussian log-likelihood (without constants) of every ``(alpha, beta)`` pair, one pass over the data."""
    omega = v * (1.0 - alpha - beta)
    s2 = np.full_like(alpha, v)
    total = np.zeros_like(alpha)
    for x in e2:
        total += np.log(s2) + x / s2
        s2 = omega + alpha * x + beta * s2
    return total


def garch_fit(returns: Any) -> GarchFit:
    """Fit a Gaussian GARCH(1,1) by quasi-maximum likelihood with variance targeting.

    ``s2_t = omega + alpha e_(t-1)^2 + beta s2_(t-1)`` with ``omega = var (1 - alpha - beta)``, ``alpha, beta >= 0``
    and ``alpha + beta <= 0.9999``. The two parameters are found by a grid evaluated in one vectorised pass over the
    data, then refined around the best point; the result is deterministic.

    Args:
        returns: Daily returns (NaN dropped).

    Returns:
        :class:`GarchFit`; ``ok`` False (NaN parameters, one warning) with fewer than 100 finite returns or no variance.
    """
    r = _finite(returns)
    if r.size < MIN_GARCH or float(np.std(r)) <= 0.0:
        logger.warning("garch_fit: %d finite return(s) (need %d with variance); no fit", r.size, MIN_GARCH)
        return _nan_garch(int(r.size))
    mean = float(r.mean())
    e = r - mean
    e2, v = e * e, float(np.mean(e * e))
    a_lo, a_hi, b_lo, b_hi = 0.005, 0.35, 0.40, 0.995
    best = (0.05, 0.90)
    for step in range(6):
        aa, bb = np.meshgrid(np.linspace(a_lo, a_hi, 17), np.linspace(b_lo, b_hi, 17), indexing="ij")
        aa, bb = aa.ravel(), bb.ravel()
        keep = aa + bb <= _PERSISTENCE_MAX
        aa, bb = aa[keep], bb[keep]
        nll = _nll(e2, v, aa, bb)
        i = int(np.argmin(nll))
        best = (float(aa[i]), float(bb[i]))
        da, db = (a_hi - a_lo) / 8.0, (b_hi - b_lo) / 8.0
        a_lo, a_hi = max(best[0] - da, 1e-4), best[0] + da
        b_lo, b_hi = max(best[1] - db, 1e-4), min(best[1] + db, 0.9998)
        if step == 5:
            break
    alpha, beta = best
    omega = v * (1.0 - alpha - beta)
    s2 = np.empty(e.size)
    s2[0] = v
    for t in range(1, e.size):
        s2[t] = omega + alpha * e2[t - 1] + beta * s2[t - 1]
    sigma = np.sqrt(s2)
    loglik = float(-0.5 * (e.size * math.log(2.0 * math.pi) + np.sum(np.log(s2) + e2 / s2)))
    next_s2 = float(omega + alpha * e2[-1] + beta * s2[-1])
    return GarchFit(omega, alpha, beta, mean, loglik, sigma, e / sigma, next_s2, int(e.size), True)


def _nan_tail(method: str, level: float, horizon: int, n: int, note: str, xi: float = math.nan) -> TailRisk:
    logger.warning("%s: %s", method, note)
    return TailRisk(method, level, horizon, math.nan, math.nan, n, xi, note)


def fhs_var(returns: Any, level: float = 0.99, horizon: int = 1, n_sims: int = 10_000, seed: int = 0) -> TailRisk:
    """Filtered historical simulation VaR and ES of the ``horizon``-day return.

    A GARCH(1,1) filters the volatility out of the returns; its standardised residuals are bootstrapped through the
    fitted recursion from today's conditional variance, so the tail follows the current volatility.

    Args:
        returns: Daily returns of the book (a fraction of capital).
        level: Confidence level in (0, 1).
        horizon: Days (>= 1).
        n_sims: Simulated paths (>= 1).
        seed: Seed of the generator (the same inputs and seed give the same result).

    Returns:
        :class:`TailRisk`; NaN with a note when the GARCH cannot be fitted.

    Raises:
        ConfigError: If ``level`` is outside (0, 1) or ``horizon``, ``n_sims`` is below 1.
    """
    _check(level, horizon)
    if n_sims < 1:
        raise ConfigError(f"n_sims must be >= 1, got {n_sims}")
    fit = garch_fit(returns)
    if not fit.ok:
        return _nan_tail("fhs", level, horizon, fit.n, f"GARCH needs {MIN_GARCH} finite returns with variance")
    rng = np.random.default_rng(seed)
    z = fit.resid[rng.integers(0, fit.resid.size, size=(n_sims, horizon))]
    s2 = np.full(n_sims, fit.next_sigma2)
    cum = np.zeros(n_sims)
    for h in range(horizon):
        shock = np.sqrt(s2) * z[:, h]
        cum += fit.mean + shock
        s2 = fit.omega + fit.alpha * shock * shock + fit.beta * s2
    var, es = var_es(cum, level)
    return TailRisk("fhs", level, horizon, var, es, fit.n)


def gpd_fit(excesses: Any) -> tuple[float, float]:
    """Generalised Pareto ``(xi, beta)`` of the excesses over a threshold by probability-weighted moments.

    Hosking and Wallis (1987): ``a0 = mean(y)``, ``a1 = mean((1 - p_i) y_(i))`` with ``p_i = (i - 0.35) / n``;
    ``xi = 2 - a0 / (a0 - 2 a1)`` and ``beta = 2 a0 a1 / (a0 - 2 a1)``. Closed form, valid for ``xi < 1``.

    Args:
        excesses: Positive excesses (NaN dropped).

    Returns:
        ``(xi, beta)``; NaN pair for fewer than two excesses or a degenerate sample.
    """
    y = np.sort(_finite(excesses))
    n = y.size
    if n < 2:
        return math.nan, math.nan
    p = (np.arange(1, n + 1) - 0.35) / n
    a0, a1 = float(y.mean()), float(np.mean((1.0 - p) * y))
    den = a0 - 2.0 * a1
    if not den > 0.0 or a0 <= 0.0:
        return math.nan, math.nan
    return 2.0 - a0 / den, 2.0 * a0 * a1 / den


def evt_var(returns: Any, level: float = 0.99, threshold_q: float = 0.95, horizon: int = 1) -> TailRisk:
    """Peaks-over-threshold VaR and ES of the loss tail (McNeil and Frey 2000).

    Losses above the ``threshold_q`` quantile are fitted with a generalised Pareto; then
    ``VaR = u + (beta / xi) (((n / N_u) (1 - level))^(-xi) - 1)`` and ``ES = VaR / (1 - xi) + (beta - xi u) / (1 - xi)``
    (``xi = 0``: ``u + beta ln(N_u / (n (1 - level)))``). With ``xi >= 1`` the mean is infinite and ES is NaN. A
    multi-day figure is the one-day figure times ``sqrt(horizon)`` (independent days: a shortcut, use
    :func:`fhs_var` when clustering matters).

    Args:
        returns: Daily returns of the book.
        level: Confidence level in (0, 1); must exceed ``threshold_q``.
        threshold_q: Quantile of the losses used as the threshold, in (0, 1).
        horizon: Days (>= 1).

    Returns:
        :class:`TailRisk` with ``n`` exceedances and the tail index ``xi``; NaN with a note on too few exceedances
        (fewer than 20) or a degenerate tail.

    Raises:
        ConfigError: If ``level`` or ``threshold_q`` is outside (0, 1), ``level <= threshold_q`` or ``horizon < 1``.
    """
    _check(level, horizon)
    if not 0.0 < threshold_q < level:
        raise ConfigError(f"threshold_q must be in (0, level); got {threshold_q} for level {level}")
    losses = -_finite(returns)
    n = losses.size
    u = float(np.quantile(losses, threshold_q)) if n else math.nan
    exceed = losses[losses > u] - u if n else np.empty(0)
    if exceed.size < MIN_EXCEEDANCES:
        return _nan_tail(
            "evt", level, horizon, int(exceed.size), f"{exceed.size} exceedance(s), need {MIN_EXCEEDANCES}"
        )
    xi, beta = gpd_fit(exceed)
    if not (math.isfinite(xi) and beta > 0.0):
        return _nan_tail("evt", level, horizon, int(exceed.size), "the exceedances do not fit a Pareto tail")
    ratio = n / exceed.size * (1.0 - level)
    var = u + beta * math.log(1.0 / ratio) if abs(xi) < 1e-9 else u + beta / xi * (ratio ** (-xi) - 1.0)
    es = var / (1.0 - xi) + (beta - xi * u) / (1.0 - xi) if xi < 1.0 else math.nan
    scale = math.sqrt(horizon)
    return TailRisk("evt", level, horizon, var * scale, es * scale, int(exceed.size), xi)

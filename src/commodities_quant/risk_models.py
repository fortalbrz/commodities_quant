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
from commodities_quant.special import student_t_pdf, student_t_ppf

logger = logging.getLogger(__name__)

#: Fewest finite returns for a GARCH fit.
MIN_GARCH = 100
#: Fewest tail exceedances for a generalised Pareto fit.
MIN_EXCEEDANCES = 20
_PERSISTENCE_MAX = 0.9999
#: Shock distributions of :func:`garch_fit`.
GARCH_DISTS = ("normal", "t")
_ALPHA_MAX = 0.95
#: Range of the fitted degrees of freedom: a finite variance below, practically normal above.
_NU_MIN, _NU_MAX = 2.1, 100.0
#: Largest ``n_sims * horizon`` of :func:`fhs_var` (the simulation holds that many shocks).
MAX_FHS_CELLS = 10**7


@dataclass(frozen=True)
class GarchFit:
    """GARCH(1,1) fit with variance targeting.

    Attributes:
        omega: Constant of the variance recursion.
        alpha: Weight of the last squared shock.
        beta: Weight of the last variance.
        mean: Sample mean removed from the returns.
        loglik: Log-likelihood under ``dist``.
        sigma: Conditional volatility of each finite return (the one used for that day's shock).
        resid: Standardised residuals ``(r - mean) / sigma``.
        next_sigma2: Variance forecast for the day after the last return.
        n: Finite returns used.
        ok: False when no fit was possible (parameters NaN).
        dist: Distribution of the shocks: ``normal`` or ``t`` (scaled to unit variance).
        nu: Degrees of freedom of the t (NaN for ``normal``).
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
    dist: str = "normal"
    nu: float = math.nan


@dataclass(frozen=True)
class TailRisk:
    """VaR and ES from a tail model (positive = loss, a fraction of capital).

    Attributes:
        method: ``fhs``, ``garch_t``, ``evt``, ``historical`` or ``normal``.
        level: Confidence level.
        horizon: Days.
        var: Value at risk (NaN when the model could not be fitted).
        es: Expected shortfall.
        n: Observations, or exceedances over the threshold (``evt``).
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


def _check_dist(dist: str) -> None:
    if dist not in GARCH_DISTS:
        raise ConfigError(f"unknown dist {dist!r}; expected one of {', '.join(GARCH_DISTS)}")


def _nan_garch(n: int, dist: str) -> GarchFit:
    nan = math.nan
    empty = np.empty(0)
    return GarchFit(nan, nan, nan, nan, nan, empty, empty, nan, n, False, dist)


def _nll(e2: np.ndarray, v: float, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Twice the negative Gaussian log-likelihood (no constants) of every ``(alpha, beta)`` pair, in one pass."""
    omega = v * (1.0 - alpha - beta)
    s2 = np.full_like(alpha, v)
    total = np.zeros_like(alpha)
    for x in e2:
        total += np.log(s2) + x / s2
        s2 = omega + alpha * x + beta * s2
    return total


def _nll_t(e2: np.ndarray, v: float, alpha: np.ndarray, beta: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """Twice the negative log-likelihood of unit-variance t shocks, shape ``(len(nu), len(alpha))``.

    The variance path does not depend on ``nu``, so each ``(alpha, beta)`` pair is filtered once for all of them.
    """
    omega = v * (1.0 - alpha - beta)
    s2 = np.full_like(alpha, v)
    log_c = [math.lgamma((d + 1) / 2) - math.lgamma(d / 2) - 0.5 * math.log(math.pi * (d - 2)) for d in nu.tolist()]
    total = np.tile(-2.0 * e2.size * np.array(log_c)[:, None], (1, alpha.size))
    for lo in range(0, e2.size, 1024):  # blocks keep the stored paths small
        x = e2[lo : lo + 1024]
        path = np.empty((x.size, alpha.size))
        for t, shock in enumerate(x.tolist()):
            path[t] = s2
            s2 = omega + alpha * shock + beta * s2
        total += np.log(path).sum(axis=0)
        ratio = x[:, None] / path
        for k, d in enumerate(nu.tolist()):
            total[k] += (d + 1.0) * np.log1p(ratio / (d - 2.0)).sum(axis=0)
    return total


def _narrow_search(e2: np.ndarray, v: float) -> tuple[float, float, float, bool]:
    """Zooming grid over the usual range (``alpha`` up to about 0.4, ``beta`` from about 0.3), normal likelihood.

    Returns:
        ``(alpha, beta, nll, cut)``; ``cut`` is True when the range may have cut the search short: the best point of
        some pass lay on the edge of its grid and the answer is outside the first grid (``alpha >= 0.35`` or
        ``beta <= 0.40``).
    """
    a_max, b_min = 0.35, 0.40
    a_lo, a_hi, b_lo, b_hi = 0.005, a_max, b_min, 0.995
    alpha, beta, nll, on_edge = math.nan, math.nan, math.inf, False
    for _ in range(6):
        ax, bx = np.linspace(a_lo, a_hi, 17), np.linspace(b_lo, b_hi, 17)
        aa, bb = (g.ravel() for g in np.meshgrid(ax, bx, indexing="ij"))
        keep = aa + bb <= _PERSISTENCE_MAX
        aa, bb = aa[keep], bb[keep]
        values = _nll(e2, v, aa, bb)
        i = int(np.argmin(values))
        alpha, beta, nll = float(aa[i]), float(bb[i]), float(values[i])
        on_edge = on_edge or alpha in {ax[0], ax[-1]} or beta in {bx[0], bx[-1]}
        da, db = (a_hi - a_lo) / 8.0, (b_hi - b_lo) / 8.0
        a_lo, a_hi = max(alpha - da, 1e-4), alpha + da
        b_lo, b_hi = max(beta - db, 1e-4), min(beta + db, 0.9998)
    return alpha, beta, nll, on_edge and (alpha >= a_max or beta <= b_min)


def _wide_search(e2: np.ndarray, v: float, student: bool) -> tuple[float, float, float, float]:
    """Best ``(alpha, beta, nu, nll)`` for ``alpha`` up to 0.95 and ``beta`` from 0 (``nu`` NaN for the normal).

    The first grid is dense where the likelihood is narrow: small ``alpha`` and persistence near 1. Then a box around
    the best point shrinks, but only while that point is inside it: a best point on an edge moves the box instead, so
    the search can follow a slanted ridge. The t likelihood can have two hills, and the lower one can win on the first
    grid: when that grid has a second local minimum, it is refined too and the better result is kept.
    """

    def evaluate(a: np.ndarray, b: np.ndarray, log_nu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Best ``log_nu`` of every ``(alpha, beta)`` pair and its value."""
        values = _nll_t(e2, v, a, b, 2.0 + np.exp(log_nu)) if student else _nll(e2, v, a, b)[None, :]
        return log_nu[np.argmin(values, axis=0)], values.min(axis=0)

    lower = np.array([1e-4, 0.0, math.log(_NU_MIN - 2.0)])
    upper = np.array([_ALPHA_MAX, 0.9998, math.log(_NU_MAX - 2.0)])

    def refine(best: np.ndarray, nll: float) -> tuple[np.ndarray, float]:
        half = 0.5 * best[0] + 0.005
        width = np.array([half, max(half, 0.4 * (1.0 - best[0] - best[1])), np.ptp(log_nu) / 8.0])
        for _ in range(60):
            if max(width[0], width[1]) <= 8e-5:
                break
            lo, hi = np.maximum(best - width, lower), np.minimum(best + width, upper)
            axes = [np.linspace(lo[i], hi[i], 9) for i in range(2)]
            aa, bb = (g.ravel() for g in np.meshgrid(*axes, indexing="ij"))
            keep = aa + bb <= _PERSISTENCE_MAX
            aa, bb = aa[keep], bb[keep]
            nus, values = evaluate(aa, bb, np.linspace(lo[2], hi[2], 9) if student else log_nu)
            i = int(np.argmin(values))
            if values[i] < nll:
                point = np.array([aa[i], bb[i], nus[i]])
                on_edge = ((point <= lo) & (lo > lower)) | ((point >= hi) & (hi < upper))
                best, nll = point, float(values[i])
                if (on_edge & (width > 0.0)).any():  # `nu` has no width for the normal
                    continue
            width /= 2.5
        return best, nll

    log_nu = np.linspace(lower[2], upper[2], 9 if student else 1)
    alphas = np.minimum(np.geomspace(0.004, _ALPHA_MAX, 14), _ALPHA_MAX)
    gaps = np.r_[np.geomspace(1e-3, 0.6, 11), 0.8, 0.95, 1.0]  # 1 - alpha - beta; the last column is beta = 0
    aa, bb = np.meshgrid(alphas, 1.0 - gaps, indexing="ij")
    bb = np.maximum(bb - aa, 0.0)
    nus, values = (g.reshape(aa.shape) for g in evaluate(aa.ravel(), bb.ravel(), log_nu))
    starts = [np.unravel_index(int(np.argmin(values)), values.shape)]
    if student:
        starts += _local_minima(values)[1:2]
    best, nll = min((refine(np.array([aa[k], bb[k], nus[k]]), float(values[k])) for k in starts), key=lambda x: x[1])
    return float(best[0]), float(best[1]), 2.0 + math.exp(best[2]) if student else math.nan, nll


def _local_minima(values: np.ndarray) -> list[tuple[int, ...]]:
    """Cells of a 2-D grid lower than their eight neighbours, lowest first (a run of equal cells counts once)."""
    padded = np.pad(values, 1, constant_values=np.inf)
    rows, cols = values.shape
    low = np.ones(values.shape, dtype=bool)
    for i, j in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        near = padded[1 + i : 1 + i + rows, 1 + j : 1 + j + cols]
        low &= values < near if (i, j) < (0, 0) else values <= near
    cells = [(int(i), int(j)) for i, j in np.argwhere(low)]
    return sorted(cells, key=lambda k: values[k])


def garch_fit(returns: Any, dist: str = "normal") -> GarchFit:
    """Fit a GARCH(1,1) with normal or Student-t shocks by maximum likelihood with variance targeting.

    ``s2_t = omega + alpha e_(t-1)^2 + beta s2_(t-1)`` with ``omega = var (1 - alpha - beta)``, ``alpha, beta >= 0``
    and ``alpha + beta <= 0.9999``. The t shocks are scaled to unit variance, with ``nu`` between 2.1 and 100. The
    parameters are found by a grid evaluated in one vectorised pass over the data, then refined around the best point;
    the result is deterministic.

    ``normal`` first searches from a grid with ``alpha`` up to 0.35 and ``beta`` from 0.40, and an answer inside that
    grid is returned. When the answer is outside and the search was cut short, and always for ``t``, ``alpha`` goes up
    to 0.95 and ``beta`` down to 0. No grid search is certain to find the highest of several hills of the likelihood: on
    short or nearly unclustered series the answer can be a local maximum with almost the same likelihood. Variance
    targeting ties the fit to the sample variance: with ``alpha`` near 0.6 and fat tails that variance converges slowly,
    and ``alpha`` is known to about 0.1 even with 8,000 returns.

    Args:
        returns: Daily returns (NaN dropped).
        dist: ``normal`` or ``t``. Another value is a ``ConfigError``.

    Returns:
        :class:`GarchFit`; ``ok`` False (NaN parameters, one warning) with fewer than 100 finite returns or no variance.
    """
    _check_dist(dist)
    r = _finite(returns)
    if r.size < MIN_GARCH or float(np.std(r)) <= 0.0:
        logger.warning("garch_fit: %d finite return(s) (need %d with variance); no fit", r.size, MIN_GARCH)
        return _nan_garch(int(r.size), dist)
    mean = float(r.mean())
    e = r - mean
    e2, v = e * e, float(np.mean(e * e))
    if dist == "t":
        alpha, beta, nu, _ = _wide_search(e2, v, student=True)
    else:
        nu = math.nan
        alpha, beta, nll, cut = _narrow_search(e2, v)
        if cut:
            wide = _wide_search(e2, v, student=False)
            if wide[3] < nll - 2e-6:  # better by more than 1e-6 in log-likelihood
                alpha, beta = wide[:2]
    omega = v * (1.0 - alpha - beta)
    s2 = np.empty(e.size)
    s2[0] = v
    for t in range(1, e.size):
        s2[t] = omega + alpha * e2[t - 1] + beta * s2[t - 1]
    sigma = np.sqrt(s2)
    if dist == "t":
        loglik = -0.5 * float(_nll_t(e2, v, np.array([alpha]), np.array([beta]), np.array([nu]))[0, 0])
    else:
        loglik = float(-0.5 * (e.size * math.log(2.0 * math.pi) + np.sum(np.log(s2) + e2 / s2)))
    next_s2 = float(omega + alpha * e2[-1] + beta * s2[-1])
    return GarchFit(omega, alpha, beta, mean, loglik, sigma, e / sigma, next_s2, int(e.size), True, dist, nu)


def _nan_tail(method: str, level: float, horizon: int, n: int, note: str, xi: float = math.nan) -> TailRisk:
    logger.warning("%s: %s", method, note)
    return TailRisk(method, level, horizon, math.nan, math.nan, n, xi, note)


def _check_sims(n_sims: int, horizon: int, seed: int) -> None:
    if n_sims < 1 or seed < 0:
        raise ConfigError(f"n_sims must be >= 1 and seed >= 0, got {n_sims} and {seed}")
    if n_sims * horizon > MAX_FHS_CELLS:
        raise ConfigError(f"n_sims * horizon = {n_sims * horizon} cells; at most {MAX_FHS_CELLS}")


def _simulate(fit: GarchFit, z: np.ndarray) -> np.ndarray:
    """Cumulative returns of the paths ``z`` (paths x days of unit shocks) from the variance forecast of ``fit``."""
    s2 = np.full(z.shape[0], fit.next_sigma2)
    cum = np.zeros(z.shape[0])
    for h in range(z.shape[1]):
        shock = np.sqrt(s2) * z[:, h]
        cum += fit.mean + shock
        s2 = fit.omega + fit.alpha * shock * shock + fit.beta * s2
    return cum


def fhs_var(
    returns: Any, level: float = 0.99, horizon: int = 1, n_sims: int = 10_000, seed: int = 0, dist: str = "normal"
) -> TailRisk:
    """Filtered historical simulation VaR and ES of the ``horizon``-day return.

    A GARCH(1,1) filters the volatility out of the returns; its standardised residuals are bootstrapped through the
    fitted recursion from today's conditional variance, so the tail follows the current volatility.

    Args:
        returns: Daily returns of the book (a fraction of capital).
        level: Confidence level in (0, 1).
        horizon: Days (>= 1).
        n_sims: Simulated paths (>= 1).
        seed: Seed of the generator (the same inputs and seed give the same result).
        dist: Shocks assumed when fitting the GARCH, ``normal`` or ``t``. The simulated shocks are the residuals
            either way, so this changes the volatility filter and not the tail (see :func:`garch_t_var`).

    Returns:
        :class:`TailRisk`; NaN with a note when the GARCH cannot be fitted. A ``level`` outside (0, 1), ``horizon`` or
        ``n_sims`` below 1, a negative ``seed``, ``n_sims * horizon`` above 10^7 or an unknown ``dist`` is a
        ``ConfigError``.
    """
    _check(level, horizon)
    _check_sims(n_sims, horizon, seed)
    fit = garch_fit(returns, dist)
    if not fit.ok:
        return _nan_tail("fhs", level, horizon, fit.n, f"GARCH needs {MIN_GARCH} finite returns with variance")
    rng = np.random.default_rng(seed)
    z = fit.resid[rng.integers(0, fit.resid.size, size=(n_sims, horizon))]
    var, es = var_es(_simulate(fit, z), level)
    return TailRisk("fhs", level, horizon, var, es, fit.n)


def _unit_t_quantile(level: float, nu: float) -> float:
    """Upper ``level`` quantile of a Student-t scaled to unit variance."""
    return student_t_ppf(level, nu) * math.sqrt((nu - 2.0) / nu)


def garch_t_var(returns: Any, level: float = 0.99, horizon: int = 1, n_sims: int = 10_000, seed: int = 0) -> TailRisk:
    """Parametric VaR and ES of a GARCH(1,1) with Student-t shocks.

    One day is a closed form: with ``q`` the ``level`` quantile of the t with ``nu`` degrees of freedom, ``f`` its
    density and ``c = sqrt((nu - 2) / nu)`` (unit variance), ``VaR = -mean + sigma c q`` and
    ``ES = -mean + sigma c f(q) / (1 - level) (nu + q^2) / (nu - 1)``, where ``sigma`` is the volatility forecast for
    the next day. The sum of several GARCH days is not a t, so ``horizon > 1`` draws independent t shocks and runs them
    through the fitted recursion: no square-root rule is assumed, and the figures carry simulation noise.

    Args:
        returns: Daily returns of the book (a fraction of capital).
        level: Confidence level in (0, 1).
        horizon: Days (>= 1).
        n_sims: Simulated paths (>= 1; used when ``horizon > 1``).
        seed: Seed of the generator (likewise).

    Returns:
        :class:`TailRisk`; NaN with a note when the GARCH cannot be fitted. A ``level`` outside (0, 1), ``horizon`` or
        ``n_sims`` below 1, a negative ``seed`` or ``n_sims * horizon`` above 10^7 is a ``ConfigError``.
    """
    _check(level, horizon)
    _check_sims(n_sims, horizon, seed)
    fit = garch_fit(returns, "t")
    if not fit.ok:
        return _nan_tail("garch_t", level, horizon, fit.n, f"GARCH needs {MIN_GARCH} finite returns with variance")
    unit = math.sqrt((fit.nu - 2.0) / fit.nu)
    if horizon > 1:
        z = np.random.default_rng(seed).standard_t(fit.nu, size=(n_sims, horizon)) * unit
        var, es = var_es(_simulate(fit, z), level)
        return TailRisk("garch_t", level, horizon, var, es, fit.n)
    q, scale = student_t_ppf(level, fit.nu), math.sqrt(fit.next_sigma2) * unit
    tail_mean = student_t_pdf(q, fit.nu) / (1.0 - level) * (fit.nu + q * q) / (fit.nu - 1.0)
    return TailRisk("garch_t", level, horizon, -fit.mean + scale * q, -fit.mean + scale * tail_mean, fit.n)


def ccc_covariance(returns: Any, dist: str = "normal") -> Any:
    """Covariance of the next day's returns with constant conditional correlation (Bollerslev 1990).

    ``H = D R D``: ``D`` holds the volatility forecast of each asset's own GARCH(1,1) and ``R`` the correlation of the
    standardised residuals on the days every fitted asset has one. The volatilities follow the market from day to day,
    the correlations do not. ``H`` is positive semidefinite by construction.

    Args:
        returns: Daily returns, time x asset (frame or 2-D array). Each forecast is for the day after that asset's
            last finite return, so drop assets that stopped trading.
        dist: Shocks of the univariate fits: ``normal`` or ``t``.

    Returns:
        Asset x asset covariance (a frame for a frame). An asset that cannot be fitted has a NaN row and column; with
        fewer than 100 common days everything is NaN. Both are logged.

    Raises:
        ConfigError: If ``returns`` is not 2-D or ``dist`` is unknown.
    """
    import pandas as pd

    _check_dist(dist)
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2:
        raise ConfigError(f"returns must be 2-D (time x asset), got {x.ndim} dimension(s)")
    names = list(returns.columns) if isinstance(returns, pd.DataFrame) else list(range(x.shape[1]))
    fits = [garch_fit(x[:, j], dist) for j in range(x.shape[1])]
    good = [j for j, fit in enumerate(fits) if fit.ok]
    if len(good) < len(fits):
        bad = [str(names[j]) for j in range(len(fits)) if j not in good]
        logger.warning("ccc_covariance: no GARCH fit for %s; NaN covariance", ", ".join(bad))
    resid = np.full((x.shape[0], len(good)), math.nan)
    for k, j in enumerate(good):
        resid[np.isfinite(x[:, j]), k] = fits[j].resid
    common = resid[np.isfinite(resid).all(axis=1)]
    out = np.full((x.shape[1], x.shape[1]), math.nan)
    if good and len(common) < MIN_GARCH:
        logger.warning("ccc_covariance: %d common day(s), need %d; NaN covariance", len(common), MIN_GARCH)
    elif good:
        vol = np.sqrt([fits[j].next_sigma2 for j in good])
        cov = np.atleast_2d(np.corrcoef(common, rowvar=False)) * np.outer(vol, vol)
        out[np.ix_(good, good)] = 0.5 * (cov + cov.T)  # exactly symmetric
    return pd.DataFrame(out, index=names, columns=names) if isinstance(returns, pd.DataFrame) else out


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
    if ratio >= 1.0:  # many losses tie at the threshold: the level lies below it, the formula would extrapolate down
        return _nan_tail(
            "evt", level, horizon, int(exceed.size), "too many tied losses at the threshold for this level"
        )
    var = u + beta * math.log(1.0 / ratio) if abs(xi) < 1e-9 else u + beta / xi * (ratio ** (-xi) - 1.0)
    es = var / (1.0 - xi) + (beta - xi * u) / (1.0 - xi) if xi < 1.0 else math.nan
    scale = math.sqrt(horizon)
    return TailRisk("evt", level, horizon, var * scale, es * scale, int(exceed.size), xi)


@dataclass(frozen=True)
class TestResult:
    """A likelihood-ratio test of a VaR series.

    Attributes:
        stat: Likelihood-ratio statistic (NaN when it cannot be computed).
        pvalue: Chi-square p-value (a small value rejects the model).
        n: Observations.
        exceptions: Days on which the loss exceeded the VaR.
    """

    __test__ = False  # not a pytest class

    stat: float
    pvalue: float
    n: int
    exceptions: int


def var_exceptions(returns: Any, var: Any) -> Any:
    """Days on which the return fell below ``-VaR`` (a NaN on either side is no exception).

    Args:
        returns: Realised returns (array or Series).
        var: VaR, positive losses, one per return (a Series is aligned on ``returns``' index).

    Returns:
        Boolean array (Series on ``returns``' index when ``returns`` is a Series).

    Raises:
        ConfigError: If the two have different lengths.
    """
    import pandas as pd

    series = isinstance(returns, pd.Series)
    r = np.asarray(returns, dtype=float)
    v = np.asarray(var.reindex(returns.index) if series and isinstance(var, pd.Series) else var, dtype=float)
    if r.shape != v.shape:
        raise ConfigError(f"returns and var need the same length, got {r.shape} and {v.shape}")
    with np.errstate(invalid="ignore"):
        out = np.asarray(r < -v)
    return pd.Series(out, index=returns.index) if series else out


def _xlogy(x: float, y: float) -> float:
    return 0.0 if x == 0 else x * math.log(y)


def kupiec_pof(exceptions: Any, level: float) -> TestResult:
    """Kupiec's proportion-of-failures test: do exceptions occur at the rate ``1 - level``?

    Args:
        exceptions: Boolean exceptions, one per day (:func:`var_exceptions`).
        level: The VaR confidence level in (0, 1).

    Returns:
        The statistic (1 degree of freedom) and its p-value; NaN for an empty series. A ``level`` outside (0, 1) is a
        ``ConfigError``.
    """
    _check(level)
    ex = np.asarray(exceptions, dtype=bool).ravel()
    n, x = int(ex.size), int(ex.sum())
    if n == 0:
        return TestResult(math.nan, math.nan, 0, 0)
    p, pi = 1.0 - level, x / n
    ll0 = _xlogy(n - x, 1.0 - p) + _xlogy(x, p)
    ll1 = _xlogy(n - x, 1.0 - pi) + _xlogy(x, pi)
    stat = max(-2.0 * (ll0 - ll1), 0.0)
    return TestResult(stat, math.erfc(math.sqrt(stat / 2.0)), n, x)


def christoffersen_independence(exceptions: Any) -> TestResult:
    """Christoffersen's independence test: is an exception more likely right after an exception?

    Args:
        exceptions: Boolean exceptions, one per day, in time order.

    Returns:
        The statistic (1 degree of freedom) and its p-value; NaN for fewer than two days. No exceptions at all gives
        a statistic of 0 (nothing to cluster).
    """
    ex = np.asarray(exceptions, dtype=bool).ravel()
    n, x = int(ex.size), int(ex.sum())
    if n < 2:
        return TestResult(math.nan, math.nan, n, x)
    prev, cur = ex[:-1], ex[1:]
    n00, n01 = int(np.sum(~prev & ~cur)), int(np.sum(~prev & cur))
    n10, n11 = int(np.sum(prev & ~cur)), int(np.sum(prev & cur))
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    ll0 = _xlogy(n00 + n10, 1.0 - pi) + _xlogy(n01 + n11, pi)
    ll1 = _xlogy(n00, 1.0 - p01) + _xlogy(n01, p01) + _xlogy(n10, 1.0 - p11) + _xlogy(n11, p11)
    stat = max(-2.0 * (ll0 - ll1), 0.0)
    return TestResult(stat, math.erfc(math.sqrt(stat / 2.0)), n, x)


def christoffersen_cc(exceptions: Any, level: float) -> TestResult:
    """Conditional coverage: Kupiec plus independence (2 degrees of freedom).

    Args:
        exceptions: Boolean exceptions in time order.
        level: The VaR confidence level.

    Returns:
        The summed statistic and its p-value (``exp(-stat / 2)``); NaN when either part is NaN. A ``level`` outside
        (0, 1) is a ``ConfigError``.
    """
    pof, ind = kupiec_pof(exceptions, level), christoffersen_independence(exceptions)
    stat = pof.stat + ind.stat
    return TestResult(stat, math.exp(-stat / 2.0) if math.isfinite(stat) else math.nan, pof.n, pof.exceptions)


ROLLING_METHODS = ("historical", "normal", "ewma", "fhs", "garch_t")
EWMA_LAMBDA = 0.94
MIN_ROLLING_WINDOW = 10


def _roll_historical(r: np.ndarray, out: np.ndarray, level: float, window: int) -> None:
    for t in range(window, r.size):
        out[t] = var_es(r[t - window : t], level)[0]


def _roll_normal(r: np.ndarray, out: np.ndarray, level: float, window: int) -> None:
    from commodities_quant.special import norm_ppf

    z = float(norm_ppf(level, np))
    for t in range(window, r.size):
        w = r[t - window : t]
        w = w[np.isfinite(w)]
        if w.size > 1:
            out[t] = -float(w.mean()) + z * float(w.std(ddof=1))


def _roll_ewma(r: np.ndarray, out: np.ndarray, level: float, window: int) -> None:
    from commodities_quant.special import norm_ppf

    z = float(norm_ppf(level, np))
    w0 = r[:window][np.isfinite(r[:window])]
    s2 = float(np.mean(w0 * w0)) if w0.size else math.nan
    for t in range(window, r.size):
        prev = r[t - 1]
        if t > window and math.isfinite(prev):
            s2 = EWMA_LAMBDA * s2 + (1.0 - EWMA_LAMBDA) * prev * prev
        out[t] = z * math.sqrt(s2) if math.isfinite(s2) else math.nan


def _roll_garch(
    r: np.ndarray, out: np.ndarray, level: float, window: int, refit: int, dist: str, parametric: bool
) -> None:
    """GARCH volatility times the quantile of the residuals, or of the fitted t when ``parametric``."""
    fit, s2, q = None, math.nan, math.nan
    for t in range(window, r.size):
        if fit is None or (t - window) % refit == 0:
            fit = garch_fit(r[t - window : t], dist)
            s2 = fit.next_sigma2
            if not fit.ok:
                q = math.nan
            elif parametric:
                q = -_unit_t_quantile(level, fit.nu)
            else:
                q = float(np.quantile(fit.resid, 1.0 - level))
        else:
            e = r[t - 1] - fit.mean
            s2 = fit.omega + fit.alpha * (e * e if math.isfinite(e) else s2) + fit.beta * s2
        out[t] = -(fit.mean + math.sqrt(s2) * q) if fit.ok else math.nan


def rolling_var(
    returns: Any,
    method: str = "historical",
    level: float = 0.99,
    window: int = 250,
    refit: int = 21,
    dist: str = "normal",
) -> Any:
    """Point-in-time one-day VaR for every date: the VaR of day ``t`` uses only returns before ``t``.

    ``historical``: the empirical quantile of the last ``window`` returns. ``normal``: mean and standard deviation of
    the window. ``ewma``: RiskMetrics variance (lambda 0.94, zero mean), started on the first window. ``fhs``:
    a GARCH(1,1) refitted every ``refit`` days on the last ``window`` returns, its parameters held between refits
    while the variance recursion runs on each new return; the quantile is that of the standardised residuals.
    ``garch_t``: the same recursion fitted with Student-t shocks, and the quantile of the fitted t, as in
    :func:`garch_t_var`.

    Args:
        returns: Daily returns (Series or array).
        method: One of ``historical``, ``normal``, ``ewma``, ``fhs``, ``garch_t``.
        level: Confidence level in (0, 1).
        window: Returns per estimate (>= 10).
        refit: Days between GARCH refits (``fhs`` and ``garch_t``; >= 1).
        dist: Shocks assumed by the GARCH fit of ``fhs``: ``normal`` or ``t`` (``garch_t`` always uses ``t``).

    Returns:
        Series on the returns' index (positive losses); NaN for the first ``window`` dates, and everywhere when the
        series is not longer than the window.

    Raises:
        ConfigError: On an unknown method or dist, a bad level, ``window < 10`` or ``refit < 1``.
    """
    import pandas as pd

    _check(level)
    _check_dist(dist)
    if method not in ROLLING_METHODS:
        raise ConfigError(f"unknown method {method!r}; expected one of {', '.join(ROLLING_METHODS)}")
    if window < MIN_ROLLING_WINDOW:
        raise ConfigError(f"window must be >= {MIN_ROLLING_WINDOW}, got {window}")
    if refit < 1:
        raise ConfigError(f"refit must be >= 1, got {refit}")
    series = returns if isinstance(returns, pd.Series) else pd.Series(np.asarray(returns, dtype=float))
    r = series.to_numpy(dtype=float)
    out = np.full(r.size, np.nan)
    if r.size <= window:
        return pd.Series(out, index=series.index, name=f"{method}_var")
    if method == "historical":
        _roll_historical(r, out, level, window)
    elif method == "normal":
        _roll_normal(r, out, level, window)
    elif method == "ewma":
        _roll_ewma(r, out, level, window)
    else:
        parametric = method == "garch_t"
        _roll_garch(r, out, level, window, refit, "t" if parametric else dist, parametric)
    return pd.Series(out, index=series.index, name=f"{method}_var")


#: Named historical windows (public dates; the P&L comes from the return history the caller supplies).
STRESS_WINDOWS: dict[str, tuple[str, str]] = {
    "lehman_2008": ("2008-09-15", "2008-12-31"),
    "covid_2020": ("2020-02-20", "2020-04-21"),
    "oil_negative_2020": ("2020-04-01", "2020-04-30"),
    "us_drought_2012": ("2012-06-01", "2012-08-31"),
}
#: Fewest aligned rows for a factor regression, beyond the number of factors.
MIN_FACTOR_ROWS = 20


@dataclass(frozen=True)
class StressResult:
    """Stress P&L of a set of exposures.

    Attributes:
        pnl: Total P&L (NaN when the window is not covered by the data).
        by_asset: P&L of each exposure.
        worst_day_pnl: Worst single-day P&L inside a historical window (NaN for a hypothetical shock).
        covered_days: Return dates of the window found in the data.
        note: What is missing, else empty.
    """

    pnl: float
    by_asset: Any
    worst_day_pnl: float
    covered_days: int
    note: str = ""


def shock_stress(exposures: Any, shocks: Any) -> StressResult:
    """P&L of exposures under a hypothetical shock: ``exposure * shock`` per root (assets without a shock: 0).

    Args:
        exposures: Series of signed money exposures by root.
        shocks: Mapping root -> simple return (``-0.3`` for a 30 % fall).

    Returns:
        The stress result; ``covered_days`` is 0 and ``worst_day_pnl`` NaN.

    Raises:
        ConfigError: If a shock names a root without an exposure.
    """
    import pandas as pd

    exp = pd.Series(exposures, dtype=float)
    shocks = dict(shocks)
    unknown = [a for a in shocks if a not in exp.index]
    if unknown:
        raise ConfigError(f"shock for unknown exposure(s): {', '.join(map(str, unknown))}")
    by = exp * pd.Series({a: shocks.get(a, 0.0) for a in exp.index}, dtype=float)
    return StressResult(float(by.sum(skipna=False)), by, math.nan, 0)


def window_stress(returns: Any, exposures: Any, start: Any, end: Any) -> StressResult:
    """P&L of exposures over a historical window of the caller's own log returns.

    Each root's window return is ``expm1`` of its summed log returns; the worst day is the lowest daily P&L.

    Args:
        returns: Date x root frame of daily log returns.
        exposures: Series of signed money exposures by root (all must be columns of ``returns``).
        start: First date of the window (inclusive).
        end: Last date of the window (inclusive).

    Returns:
        The stress result; the part of the window the data covers is used (with a note); a window with no data
        gives NaN, a note and a warning.

    Raises:
        ConfigError: If ``start`` is after ``end`` or an exposure is not a column of ``returns``.
    """
    import pandas as pd

    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    if lo > hi:
        raise ConfigError(f"start {lo.date()} is after end {hi.date()}")
    exp = pd.Series(exposures, dtype=float)
    unknown = [a for a in exp.index if a not in returns.columns]
    if unknown:
        raise ConfigError(f"unknown root(s) in the exposures: {', '.join(map(str, unknown))}")
    win = returns.loc[lo:hi, list(exp.index)]
    if win.empty:
        note = f"stress window {lo.date()} to {hi.date()} is not in the data"
        logger.warning("%s", note)
        return StressResult(math.nan, exp * math.nan, math.nan, 0, note)
    by = np.expm1(win.sum(min_count=1)) * exp  # a root with no return in the window is NaN, never 0
    gaps = int(win.loc[:, win.notna().any()].isna().to_numpy().sum())
    daily = (np.expm1(win.fillna(0.0)) * exp).sum(axis=1)  # a missing day counts as 0 in the daily path only
    first, last = win.index.min(), win.index.max()
    notes = []
    if first - lo > pd.Timedelta(days=7) or hi - last > pd.Timedelta(days=7):
        notes.append(f"the data covers {first.date()} to {last.date()} of the window {lo.date()} to {hi.date()}")
    absent = [str(a) for a in by.index[by.isna()]]
    if absent:
        notes.append(f"no return in the window for {', '.join(absent)}")
    if gaps:
        notes.append(f"{gaps} missing return(s) inside the window counted as 0")
    note = "; ".join(notes)
    if absent:
        logger.warning("window_stress: %s", note)
    return StressResult(float(by.sum(skipna=False)), by, math.nan if absent else float(daily.min()), len(win), note)


@dataclass(frozen=True)
class RiskContribution:
    """Euler decomposition of a portfolio volatility.

    Attributes:
        volatility: ``sqrt(w' S w)``.
        contribution: ``w_i (S w)_i / volatility`` per asset; adds up to the volatility.
        share: ``contribution / volatility``; adds up to 1 (NaN for a zero-risk portfolio).
    """

    volatility: float
    contribution: np.ndarray
    share: np.ndarray


def risk_contributions(cov: Any, weights: Any) -> RiskContribution:
    """Volatility contribution of each position (Euler: ``w_i d vol / d w_i``).

    Args:
        cov: Covariance matrix of the asset returns (N x N).
        weights: Positions (N), any unit consistent with ``cov``.

    Returns:
        The decomposition; NaN contributions when the portfolio has no risk.

    Raises:
        ConfigError: If the shapes do not match.
    """
    c, w = np.asarray(cov, dtype=float), np.asarray(weights, dtype=float).ravel()
    if c.shape != (w.size, w.size):
        raise ConfigError(f"cov shape {c.shape} does not match {w.size} weights")
    vol = math.sqrt(max(float(w @ c @ w), 0.0))
    if vol <= 0.0:
        nan = np.full(w.size, math.nan)
        return RiskContribution(vol, nan, nan.copy())
    contrib = w * (c @ w) / vol
    return RiskContribution(vol, contrib, contrib / vol)


@dataclass(frozen=True)
class FactorAttribution:
    """Regression of a portfolio return on factor returns.

    Attributes:
        betas: Exposure to each factor.
        shares: Share of the portfolio variance explained by each factor (adds up to ``r2``).
        idiosyncratic: Share left unexplained (``1 - r2``).
        r2: Explained share of the variance.
        alpha: Intercept (per day).
        n: Aligned rows used.
    """

    betas: Any
    shares: Any
    idiosyncratic: float
    r2: float
    alpha: float
    n: int


def factor_attribution(asset_returns: Any, weights: Any, factors: Any) -> FactorAttribution:
    """Split a portfolio's variance into factor and idiosyncratic parts by an OLS on factor returns.

    The portfolio return is ``asset_returns[weights.index] @ weights``; the share of factor ``k`` is
    ``beta_k cov(f_k, p) / var(p)`` (the shares add up to R squared).

    Args:
        asset_returns: Date x root frame of returns.
        weights: Series of portfolio weights by root.
        factors: Date x factor frame (e.g. :func:`sector_factors`).

    Returns:
        The attribution. A constant factor explains nothing: its beta is NaN and its share 0, with a warning. All NaN
        (with a warning) when fewer than ``20 + number of factors`` aligned rows exist or the
        portfolio return is constant.
    """
    import pandas as pd

    w = pd.Series(weights, dtype=float)
    port = (asset_returns[list(w.index)] * w).sum(axis=1, min_count=len(w))
    table = pd.concat([port.rename("_p"), factors], axis=1, join="inner").dropna()
    names = list(factors.columns)
    nan = pd.Series(math.nan, index=names)
    if len(table) < MIN_FACTOR_ROWS + len(names) or float(table["_p"].var()) <= 0.0:
        logger.warning("factor_attribution: %d usable row(s) or no variance; no attribution", len(table))
        return FactorAttribution(nan, nan.copy(), math.nan, math.nan, math.nan, len(table))
    p = table["_p"].to_numpy()
    moves = np.ptp(table[names].to_numpy(dtype=float), axis=0) > 0.0
    if not moves.all():
        still = ", ".join(str(n) for n, m in zip(names, moves, strict=True) if not m)
        logger.warning("factor_attribution: constant factor(s) %s: no beta", still)
    x = np.column_stack([np.ones(len(table)), table[names].to_numpy(dtype=float)[:, moves]])
    fit = np.linalg.lstsq(x, p, rcond=None)[0]
    coef = np.full(len(names) + 1, math.nan)
    coef[np.r_[True, moves]] = fit
    var_p = float(np.var(p, ddof=1))
    shares = np.array([
        coef[i + 1] * float(np.cov(table[n].to_numpy(), p)[0, 1]) / var_p if moves[i] else 0.0
        for i, n in enumerate(names)
    ])  # fmt: skip
    r2 = float(shares.sum())
    return FactorAttribution(
        pd.Series(coef[1:], index=names), pd.Series(shares, index=names), 1.0 - r2, r2, float(coef[0]), len(table)
    )


def sector_factors(returns: Any, sectors: Any) -> Any:
    """Equal-weight return of each sector (roots without a sector are ignored).

    Args:
        returns: Date x root frame of returns.
        sectors: Mapping root -> sector name.

    Returns:
        Date x sector frame (sectors sorted by name).

    Raises:
        ConfigError: If a root of ``sectors`` is not a column of ``returns``.
    """
    import pandas as pd

    unknown = [a for a in sectors if a not in returns.columns]
    if unknown:
        raise ConfigError(f"unknown root(s) in the sector map: {', '.join(map(str, unknown))}")
    names = sorted(set(sectors.values()))
    return pd.DataFrame({n: returns[[a for a, s in sectors.items() if s == n]].mean(axis=1) for n in names})


def historical_tail(returns: Any, level: float = 0.99, horizon: int = 1) -> TailRisk:
    """Historical VaR and ES of the ``horizon``-day return (overlapping sums of the daily returns).

    Args:
        returns: Daily returns of the book.
        level: Confidence level in (0, 1).
        horizon: Days (>= 1).

    Returns:
        :class:`TailRisk`; NaN with a note when fewer than ``horizon + 1`` finite returns exist. A ``level`` outside
        (0, 1) or ``horizon < 1`` is a ``ConfigError``.
    """
    _check(level, horizon)
    r = _finite(returns)
    if r.size <= horizon:
        return _nan_tail("historical", level, horizon, int(r.size), f"{r.size} finite return(s) for {horizon} day(s)")
    c = np.r_[0.0, np.cumsum(r)]
    var, es = var_es(c[horizon:] - c[:-horizon], level)
    return TailRisk("historical", level, horizon, var, es, int(r.size - horizon + 1))


def normal_tail(returns: Any, level: float = 0.99, horizon: int = 1) -> TailRisk:
    """Gaussian VaR and ES of the ``horizon``-day return (mean times ``horizon``, volatility times ``sqrt(horizon)``).

    Args:
        returns: Daily returns of the book.
        level: Confidence level in (0, 1).
        horizon: Days (>= 1).

    Returns:
        :class:`TailRisk`; NaN with a note for fewer than 30 finite returns or no variance. A ``level`` outside
        (0, 1) or ``horizon < 1`` is a ``ConfigError``.
    """
    from commodities_quant.special import norm_pdf, norm_ppf

    _check(level, horizon)
    r = _finite(returns)
    if r.size < 30 or float(np.std(r)) <= 0.0:
        return _nan_tail("normal", level, horizon, int(r.size), "need 30 finite returns with variance")
    mu, sd = float(r.mean()) * horizon, float(r.std(ddof=1)) * math.sqrt(horizon)
    z = float(norm_ppf(level, np))
    var = -mu + z * sd
    es = -mu + sd * float(norm_pdf(z, np)) / (1.0 - level)
    return TailRisk("normal", level, horizon, var, es, int(r.size))

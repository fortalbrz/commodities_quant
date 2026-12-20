"""Validation of backtests: how much of a searched-for Sharpe ratio is luck.

A grid search such as :func:`commodities_quant.sweep.momentum_sweep` returns the best of many trials, and the best of
many is biased upward by their number. This module answers four questions about such a search with published
statistics: the probabilistic and deflated Sharpe ratio (Bailey and Lopez de Prado 2012, 2014), multiple-testing
adjusted p-values and the Harvey-Liu-Zhu haircut (2016), White's Reality Check and Hansen's SPA on the stationary
bootstrap (2000, 2005, Politis and Romano 1994), the probability of backtest overfitting by combinatorially symmetric
cross-validation (Bailey, Borwein, Lopez de Prado and Zhu 2017), plus bootstrap intervals and purged splits
(Lopez de Prado 2018).

Conventions: returns are daily net returns, one column per trial. Sharpe ratios inside the formulas are **per period**
(mean over standard deviation, ddof 1) as the published formulas are; tables for people also carry the annualised value
(``x sqrt(periods)``). Kurtosis is the non-excess one (normal = 3). Data problems return NaN statistics and log; only
configuration errors raise.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.special import erfc, norm_cdf, norm_ppf

logger = logging.getLogger(__name__)

#: Euler-Mascheroni constant (expected maximum of normal trials).
EULER_GAMMA = 0.5772156649015329


def _scalar(out: Any, *inputs: Any) -> Any:
    """A float when every input was a scalar, else the array."""
    if all(np.ndim(x) == 0 for x in inputs):
        return float(np.asarray(out))
    return out


def _moments(x: np.ndarray) -> tuple[float, int, float, float]:
    """Per-period Sharpe ratio, observations, skewness (g1) and non-excess kurtosis of the finite values of ``x``.

    Args:
        x: Daily returns of one trial.

    Returns:
        ``(sharpe, n, skew, kurtosis)``; the Sharpe ratio, skewness and kurtosis are NaN when fewer than 2 values are
        finite or the standard deviation is zero.
    """
    v = np.asarray(x, dtype=float)
    v = v[np.isfinite(v)]
    n = int(v.size)
    if n < 2:
        return math.nan, n, math.nan, math.nan
    mean = float(v.mean())
    dev = v - mean
    std = float(np.sqrt((dev**2).sum() / (n - 1)))
    m2 = float((dev**2).mean())
    if not std > 0 or not m2 > 0:
        return math.nan, n, math.nan, math.nan
    return mean / std, n, float((dev**3).mean() / m2**1.5), float((dev**4).mean() / m2**2)


def _radicand(sharpe: Any, skew: Any, kurtosis: Any) -> Any:
    """``1 - g3 SR + (g4 - 1) / 4 SR^2``: the variance factor of the Sharpe estimator under non-normal returns."""
    return 1.0 - skew * sharpe + (kurtosis - 1.0) / 4.0 * sharpe**2


def probabilistic_sharpe(sharpe: Any, n_obs: Any, skew: Any = 0.0, kurtosis: Any = 3.0, benchmark: Any = 0.0) -> Any:
    """Probabilistic Sharpe ratio: the probability that the true Sharpe ratio exceeds ``benchmark``.

    ``PSR = Phi((SR - SR*) sqrt(n - 1) / sqrt(1 - g3 SR + (g4 - 1) / 4 SR^2))`` (Bailey and Lopez de Prado 2012).

    Args:
        sharpe: Per-period Sharpe ratio (scalar or array).
        n_obs: Number of returns behind it.
        skew: Skewness of the returns.
        kurtosis: Kurtosis of the returns (non-excess, normal = 3).
        benchmark: Per-period Sharpe ratio to beat.

    Returns:
        The probability (float for scalar inputs, else an array); NaN when ``n_obs < 2`` or the variance factor is
        not positive.
    """
    sr, n, g3, g4, b = (np.asarray(v, dtype=float) for v in (sharpe, n_obs, skew, kurtosis, benchmark))
    rad = _radicand(sr, g3, g4)
    ok = (rad > 0) & (n >= 2)
    z = (sr - b) * np.sqrt(np.where(ok, n - 1.0, 1.0)) / np.sqrt(np.where(ok, rad, 1.0))
    out = np.where(ok, norm_cdf(np.where(ok, z, 0.0), np), np.nan)
    return _scalar(out, sharpe, n_obs, skew, kurtosis, benchmark)


def min_track_record(
    sharpe: Any, skew: Any = 0.0, kurtosis: Any = 3.0, benchmark: Any = 0.0, confidence: float = 0.95
) -> Any:
    """Observations needed for the Sharpe ratio to beat ``benchmark`` with ``confidence``.

    ``n* = 1 + (1 - g3 SR + (g4 - 1) / 4 SR^2) (z / (SR - SR*))^2`` with ``z = Phi^-1(confidence)``.

    Args:
        sharpe: Per-period Sharpe ratio (scalar or array).
        skew: Skewness of the returns.
        kurtosis: Kurtosis of the returns (non-excess).
        benchmark: Per-period Sharpe ratio to beat.
        confidence: Probability level in (0, 1).

    Returns:
        Number of returns (float; ``inf`` when ``sharpe <= benchmark``; NaN when the variance factor is not positive).
    """
    sr, g3, g4, b = (np.asarray(v, dtype=float) for v in (sharpe, skew, kurtosis, benchmark))
    z = float(norm_ppf(confidence, np))
    rad = _radicand(sr, g3, g4)
    gap = sr - b
    ok = gap > 0
    n = 1.0 + rad * (z / np.where(ok, gap, 1.0)) ** 2
    out = np.where(ok, np.where(rad > 0, n, np.nan), np.inf)
    return _scalar(out, sharpe, skew, kurtosis, benchmark)


def expected_max_sharpe(n_trials: int, trial_variance: float) -> float:
    """Expected maximum per-period Sharpe ratio of ``n_trials`` independent trials with no skill.

    ``SR0 = sqrt(V) [(1 - gamma) Phi^-1(1 - 1/N) + gamma Phi^-1(1 - 1/(N e))]`` (Bailey and Lopez de Prado 2014),
    ``V`` the variance of the trials' Sharpe ratios and ``gamma`` the Euler-Mascheroni constant.

    Args:
        n_trials: Number of trials ``N``.
        trial_variance: Variance of the trials' per-period Sharpe ratios.

    Returns:
        ``SR0``; 0.0 for fewer than 2 trials; NaN for a negative or NaN variance.
    """
    if n_trials < 2:
        return 0.0
    if not trial_variance >= 0:
        return math.nan
    a = float(norm_ppf(1.0 - 1.0 / n_trials, np))
    b = float(norm_ppf(1.0 - 1.0 / (n_trials * math.e), np))
    return math.sqrt(trial_variance) * ((1.0 - EULER_GAMMA) * a + EULER_GAMMA * b)


def sharpe_pvalue(sharpe: Any, n_obs: Any, skew: Any = 0.0, kurtosis: Any = 3.0) -> Any:
    """One-sided p-value of ``H0: true Sharpe <= 0``: ``1 - PSR(SR; 0)``.

    Args:
        sharpe: Per-period Sharpe ratio (scalar or array).
        n_obs: Number of returns behind it.
        skew: Skewness of the returns.
        kurtosis: Kurtosis of the returns (non-excess).

    Returns:
        The p-value (float for scalar inputs, else an array).
    """
    return 1.0 - probabilistic_sharpe(sharpe, n_obs, skew, kurtosis, 0.0)


@dataclass(frozen=True)
class DeflatedSharpe:
    """The best trial's Sharpe ratio, deflated for the number of trials.

    Attributes:
        column: Label of the best trial (None when no trial has a defined Sharpe ratio).
        sharpe: Its per-period Sharpe ratio.
        annual_sharpe: ``sharpe x sqrt(periods)``.
        sr0: Expected maximum per-period Sharpe ratio of ``n_trials`` trials without skill.
        annual_sr0: ``sr0 x sqrt(periods)``.
        psr0: ``PSR`` against a zero benchmark (the Sharpe ratio before deflation).
        dsr: ``PSR`` against ``sr0``: the probability that the true Sharpe ratio beats what luck alone would reach.
        n_trials: Trials the deflation accounts for.
        n_obs: Returns behind the best trial.
        skew: Its skewness.
        kurtosis: Its kurtosis (non-excess).
        trial_variance: Variance of the trials' per-period Sharpe ratios (NaN for a single trial).
    """

    column: Any
    sharpe: float
    annual_sharpe: float
    sr0: float
    annual_sr0: float
    psr0: float
    dsr: float
    n_trials: int
    n_obs: int
    skew: float
    kurtosis: float
    trial_variance: float


def deflated_sharpe(
    returns: pd.DataFrame | pd.Series, n_trials: int | None = None, periods: int = 252
) -> DeflatedSharpe:
    """Deflated Sharpe ratio of the best of the trials in ``returns``.

    ``DSR = PSR(SR_best; SR0)`` with ``SR0`` the expected maximum Sharpe ratio of ``n_trials`` trials without skill
    (:func:`expected_max_sharpe`). It deflates the *expected* maximum, so it is a conservative reading rather than a
    size-``alpha`` test (the Reality Check is that). Trials whose Sharpe ratio is undefined (fewer than 2 returns or no
    variance) are left out. A grid of correlated trials counts as more independent trials than it has; pass an
    effective ``n_trials`` when you know it.

    Args:
        returns: Daily net returns, one column per trial (a Series is one trial).
        n_trials: Trials to deflate for (default: the columns with a defined Sharpe ratio).
        periods: Periods per year for the annualised values.

    Returns:
        The result; NaN fields, ``column`` None and ``n_trials`` 0 when no trial has a defined Sharpe ratio.
    """
    frame = returns.to_frame() if isinstance(returns, pd.Series) else returns
    stats = [(c, *_moments(frame[c].to_numpy(dtype=float))) for c in frame.columns]
    valid = [s for s in stats if np.isfinite(s[1])]
    if len(valid) < len(stats):
        logger.info("deflated_sharpe: %d column(s) without a defined Sharpe ratio left out", len(stats) - len(valid))
    if not valid:
        nan = math.nan
        return DeflatedSharpe(None, nan, nan, nan, nan, nan, nan, 0, 0, nan, nan, nan)
    best = max(valid, key=lambda s: s[1])
    count = int(n_trials) if n_trials is not None else len(valid)
    variance = float(np.var([s[1] for s in valid], ddof=1)) if len(valid) > 1 else math.nan
    sr0 = expected_max_sharpe(count, variance) if count >= 2 else 0.0
    column, sr, n, g3, g4 = best
    root = math.sqrt(periods)
    return DeflatedSharpe(
        column=column,
        sharpe=sr,
        annual_sharpe=sr * root,
        sr0=sr0,
        annual_sr0=sr0 * root,
        psr0=float(probabilistic_sharpe(sr, n, g3, g4, 0.0)),
        dsr=float(probabilistic_sharpe(sr, n, g3, g4, sr0)),
        n_trials=count,
        n_obs=n,
        skew=g3,
        kurtosis=g4,
        trial_variance=variance,
    )


# --- multiple testing ----------------------------------------------------------------------------------------------

_METHODS = ("bonferroni", "holm", "bh", "bhy")


def adjust_pvalues(pvalues: Any, method: str = "holm") -> np.ndarray:
    """Multiple-testing adjusted p-values.

    ``bonferroni`` and ``holm`` control the family-wise error rate (Holm is uniformly less conservative);
    ``bh`` (Benjamini-Hochberg, independent or positively dependent tests) and ``bhy`` (Benjamini-Yekutieli, any
    dependence: ``bh`` times ``c(m) = sum 1/i``) control the false discovery rate.

    Args:
        pvalues: Raw p-values in [0, 1]; NaN is passed through and not counted in the number of tests.
        method: ``bonferroni``, ``holm``, ``bh`` or ``bhy`` (case-insensitive).

    Returns:
        Adjusted p-values in the input order, clipped to 1.

    Raises:
        ConfigError: On an unknown method or a p-value outside [0, 1].
    """
    name = method.strip().lower()
    if name not in _METHODS:
        raise ConfigError(f"unknown method {method!r}; expected one of {', '.join(_METHODS)}")
    p = np.asarray(pvalues, dtype=float).ravel()
    ok = np.isfinite(p)
    if ((p[ok] < 0) | (p[ok] > 1)).any():
        raise ConfigError("p-values must lie in [0, 1]")
    out = np.full(p.shape, np.nan)
    m = int(ok.sum())
    if m == 0:
        return out
    order = np.argsort(p[ok], kind="stable")
    ps = p[ok][order]
    rank = np.arange(1, m + 1)
    if name == "bonferroni":
        adj = ps * m
    elif name == "holm":
        adj = np.maximum.accumulate(ps * (m - rank + 1))
    else:
        scale = m / rank * (np.sum(1.0 / rank) if name == "bhy" else 1.0)
        adj = np.minimum.accumulate((ps * scale)[::-1])[::-1]
    back = np.empty(m)
    back[order] = np.minimum(adj, 1.0)
    out[ok] = back
    return out


def haircut_sharpe(annual_sharpes: Any, n_obs: Any, method: str = "holm", periods: int = 252) -> np.ndarray:
    """Share of each Sharpe ratio that does not survive the number of trials (Harvey, Liu and Zhu 2016).

    Each Sharpe ratio gives ``t = SR sqrt(n)`` (per period) and the two-sided p-value ``2 (1 - Phi(|t|))``; the
    p-values of all the trials are adjusted together (:func:`adjust_pvalues`), turned back into a t-statistic
    ``t_adj = Phi^-1(1 - p_adj / 2)`` and the haircut is ``1 - t_adj / t``. This two-sided plain-t scale is the paper's;
    it differs from the one-sided :func:`sharpe_pvalue`.

    Args:
        annual_sharpes: Annualised Sharpe ratio of every trial (the family of tests).
        n_obs: Returns behind each (scalar or one per trial).
        method: Adjustment, as in :func:`adjust_pvalues`.
        periods: Periods per year.

    Returns:
        The haircut of each trial in [0, 1] (1 = nothing survives); NaN for a Sharpe ratio that is not finite or not
        positive.
    """
    sr = np.asarray(annual_sharpes, dtype=float)
    n = np.broadcast_to(np.asarray(n_obs, dtype=float), sr.shape)
    t = sr / math.sqrt(periods) * np.sqrt(n)
    p2 = np.where(np.isfinite(t), erfc(np.abs(np.where(np.isfinite(t), t, 0.0)) / math.sqrt(2.0), np), np.nan)
    p_adj = adjust_pvalues(p2, method)
    half = np.where(p_adj > 0, p_adj, 0.5) / 2.0
    t_adj = np.where(p_adj > 0, -norm_ppf(half, np), np.abs(t))
    ratio = t_adj / np.where(t > 0, t, 1.0)
    return np.where(np.isfinite(sr) & (sr > 0), np.clip(1.0 - ratio, 0.0, 1.0), np.nan)


def hlz_hurdle(n_tests: int, level: float = 0.05) -> float:
    """Two-sided t-statistic a single claim needs when ``n_tests`` were tried (Bonferroni).

    ``Phi^-1(1 - level / (2 n_tests))``: about 1.96 for one test and 3.48 for 100. The step-wise methods have no single
    hurdle because their thresholds depend on the whole vector of p-values.

    Args:
        n_tests: Number of tests tried (>= 1).
        level: Family-wise level in (0, 1).

    Returns:
        The t-statistic hurdle.

    Raises:
        ConfigError: On ``n_tests < 1`` or a level outside (0, 1).
    """
    if n_tests < 1:
        raise ConfigError(f"n_tests must be >= 1, got {n_tests}")
    if not 0 < level < 1:
        raise ConfigError(f"level must be in (0, 1), got {level}")
    return float(-norm_ppf(level / (2.0 * n_tests), np))

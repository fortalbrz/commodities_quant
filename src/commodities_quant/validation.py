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

import itertools
import logging
import math
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.backend import array_module, resolve_device, to_numpy
from commodities_quant.errors import ConfigError
from commodities_quant.performance import PERIODS_PER_YEAR, cummax
from commodities_quant.special import erfc, norm_cdf, norm_ppf

logger = logging.getLogger(__name__)

#: Euler-Mascheroni constant (expected maximum of normal trials).
EULER_GAMMA = 0.5772156649015329

#: Whether the GPU beats the CPU end to end for :func:`bootstrap_ci` in the recorded benchmark
#: (``scripts/bench_validation.py``; T=5000 rows, B=2000 replicates; 2026-12-24, RTX 5060 Ti, GPU already warm: CPU
#: 0.77 s, GPU 0.22 s; x3.1 to x3.9 over four runs, equal within 1e-8). With ``device=None``, :func:`reality_check` (a
#: tie) and :func:`pbo` (0.06 s against 0.03 s, too little to gain) stay on the CPU.
VALIDATION_GPU_PAYS = True

#: Fewest resampled values (rows x replicates) :func:`bootstrap_ci` sends to the GPU when ``device=None``. The first GPU
#: call of a process costs 0.5 to 0.8 s more, so in a new process the devices tie at 10^7 values (T=5000, B=2000: 0.84 s
#: each) and the GPU wins above (B=4000: CPU 2.26 s, GPU 1.35 s). Once the GPU is warm it wins from about 2.5 x 10^6.
VALIDATION_GPU_MIN_CELLS = 10_000_000

#: Memory budget (bytes) of one chunk of bootstrap replicates; results do not depend on it.
_BYTES_BUDGET = 2**28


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
    if not np.ptp(v) > 0 or not std > 0 or not m2 > 0:  # ptp: the float mean of a constant is inexact, std ~ 1e-19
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
    if n_trials is not None and n_trials < 1:
        raise ConfigError(f"n_trials must be >= 1, got {n_trials}")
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


# --- the stationary bootstrap -------------------------------------------------------------------------------------


def _resolve_bootstrap(device: str | None, cells: int) -> ModuleType:
    """Array module of :func:`bootstrap_ci`: by default the GPU only for ``cells`` (rows x replicates) that repay it."""
    return array_module(resolve_device(device, gpu_pays=VALIDATION_GPU_PAYS and cells >= VALIDATION_GPU_MIN_CELLS))


def _check_seed(seed: int) -> None:
    if seed < 0:
        raise ConfigError(f"seed must be >= 0, got {seed}")


def _block_length(mean_block: float | None, n_obs: int) -> float:
    """The mean block length to use: the default rule, or the request clamped to half the sample.

    A block as long as the sample turns every replicate into a rotation of the series: the bootstrap spread collapses to
    zero and any mean looks significant. A longer request is clamped and logged.
    """
    block = float(mean_block) if mean_block is not None else float(_default_block(max(n_obs, 1)))
    limit = max(1.0, n_obs / 2.0)
    if block > limit:
        logger.warning("mean_block %g exceeds half the sample (%d rows); using %g", block, n_obs, limit)
        return limit
    return block


def _default_block(n_obs: int) -> int:
    """Mean block length of the stationary bootstrap: ``max(2, round(n ** (1/3)))`` (a rule of thumb)."""
    return max(2, round(n_obs ** (1.0 / 3.0)))


def _rows(seed: int, first: int, stop: int, n_obs: int, mean_block: float) -> np.ndarray:
    """Replicates ``first .. stop - 1`` of the stationary bootstrap, each drawn from its own ``SeedSequence`` child.

    A replicate depends only on ``(seed, its number, n_obs, mean_block)``, so results do not depend on how replicates
    are chunked or spread over workers, and every device gets the same indices.
    """
    p = min(1.0, 1.0 / mean_block)
    t = np.arange(n_obs)
    out = np.empty((stop - first, n_obs), dtype=np.int64)
    for row, b in enumerate(range(first, stop)):
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(b,)))
        start = rng.integers(0, n_obs, size=n_obs)
        jump = rng.random(n_obs) < p
        jump[0] = True
        last = np.maximum.accumulate(np.where(jump, t, 0))  # where the current block began
        out[row] = (start[last] + t - last) % n_obs
    return out


def stationary_indices(n_obs: int, n_boot: int, mean_block: float, seed: int) -> np.ndarray:
    """Politis-Romano stationary-bootstrap resamples: blocks of geometric length, wrapping around the sample.

    Args:
        n_obs: Length of the series (>= 1).
        n_boot: Number of resamples (>= 1).
        mean_block: Mean block length (>= 1; 1 is the i.i.d. bootstrap).
        seed: Seed; replicate ``b`` depends only on ``(seed, b)``.

    Returns:
        Row indices ``(n_boot, n_obs)``, int64, in ``[0, n_obs)``.

    Raises:
        ConfigError: On ``n_obs < 1``, ``n_boot < 1`` or ``mean_block < 1``.
    """
    if n_obs < 1 or n_boot < 1 or not mean_block >= 1:
        raise ConfigError(f"need n_obs >= 1, n_boot >= 1 and mean_block >= 1, got {n_obs}, {n_boot}, {mean_block}")
    return _rows(seed, 0, n_boot, n_obs, mean_block)


def _chunk_size(n_obs: int, max_bytes: int) -> int:
    """Replicates per chunk: indices, flat indices, counts and weights are four ``(chunk, n_obs)`` 8-byte arrays."""
    return max(1, max_bytes // (32 * n_obs))


def _weights(idx: np.ndarray) -> np.ndarray:
    """Resample count matrix / n: ``weights @ x`` is the mean of every resample of ``x``."""
    b, n = idx.shape
    flat = (np.arange(b)[:, None] * n + idx).ravel()
    return np.bincount(flat, minlength=b * n).reshape(b, n) / float(n)


def _boot_means(x: np.ndarray, n_boot: int, mean_block: float, seed: int, xp: ModuleType, max_bytes: int) -> np.ndarray:
    """Mean of every column of ``x`` over every resample: ``(n_boot, K)``; one matrix product per chunk on ``xp``."""
    n = x.shape[0]
    xd = xp.asarray(x)
    step = _chunk_size(n, max_bytes)
    parts = []
    for first in range(0, n_boot, step):
        stop = min(first + step, n_boot)
        w = xp.asarray(_weights(_rows(seed, first, stop, n, mean_block)))
        parts.append(to_numpy(w @ xd))
    return np.concatenate(parts, axis=0)


@dataclass(frozen=True)
class _Sample:
    """The common sample of several trials: the rows where every kept column is finite."""

    values: np.ndarray
    columns: pd.Index
    index: pd.Index


def _common_sample(frame: pd.DataFrame) -> _Sample:
    """Drop all-NaN and flat columns, then the rows where any remaining column is not finite (all logged)."""
    kept = frame.loc[:, frame.notna().any(axis=0)]
    if kept.shape[1] < frame.shape[1]:
        logger.info("validation: %d column(s) with no finite value left out", frame.shape[1] - kept.shape[1])
    kept = kept.replace([np.inf, -np.inf], np.nan)
    rows = kept.notna().all(axis=1)
    if not rows.all():
        logger.info("validation: %d row(s) with a missing value left out (common sample)", int((~rows).sum()))
    kept = kept.loc[rows]
    flat = kept.nunique(dropna=True) < 2
    if flat.any():
        logger.info("validation: %d column(s) with no variance left out", int(flat.sum()))
        kept = kept.loc[:, ~flat]
    return _Sample(kept.to_numpy(dtype=float), kept.columns, kept.index)


# --- Reality Check and SPA -----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SPAResult:
    """White's Reality Check and Hansen's SPA of the best of several trials against a benchmark.

    Attributes:
        best: Trial with the largest studentised statistic (None when undefined).
        statistic_rc: ``max_k sqrt(n) mean(d_k)`` (White 2000).
        statistic_spa: ``max(max_k sqrt(n) mean(d_k) / omega_k, 0)`` (Hansen 2005).
        pvalue_rc: Reality Check p-value (unstudentised, null recentred at the sample mean).
        p_lower: SPA p-value with the lower recentring (the most favourable to the trials).
        p_consistent: SPA p-value with the consistent recentring (the one to read).
        p_upper: SPA p-value with the upper recentring (the Reality Check's recentring, studentised).
        n_boot: Bootstrap replicates.
        mean_block: Mean block length of the stationary bootstrap.
        n_obs: Rows in the common sample.
        n_trials: Trials tested.
    """

    best: Any
    statistic_rc: float
    statistic_spa: float
    pvalue_rc: float
    p_lower: float
    p_consistent: float
    p_upper: float
    n_boot: int
    mean_block: float
    n_obs: int
    n_trials: int


def _nan_spa(n_boot: int, mean_block: float, n_obs: int, n_trials: int) -> SPAResult:
    nan = math.nan
    return SPAResult(None, nan, nan, nan, nan, nan, nan, n_boot, mean_block, n_obs, n_trials)


def reality_check(
    returns: pd.DataFrame | pd.Series,
    benchmark: Any = None,
    n_boot: int = 2000,
    mean_block: float | None = None,
    seed: int = 0,
    device: str | None = None,
    max_bytes: int = _BYTES_BUDGET,
) -> SPAResult:
    """Does the best of the trials beat the benchmark once the search is accounted for?

    Tests ``H0: no trial has a positive expected return over the benchmark`` with the stationary bootstrap:
    White's Reality Check and Hansen's SPA (lower, consistent and upper p-values, ``p_lower <= p_consistent <=
    p_upper``). The differential is ``returns - benchmark``; the sample is the rows where every trial is finite;
    columns without variance are left out (logged). Degenerate inputs give NaN statistics.

    Args:
        returns: Daily net returns, one column per trial.
        benchmark: Benchmark returns, one per row (default 0: the trials are tested for a positive mean).
        n_boot: Bootstrap replicates (>= 2).
        mean_block: Mean block length (default ``max(2, round(n ** (1/3)))``).
        seed: Seed of the bootstrap (the same indices on every device).
        device: ``"cpu"``, ``"gpu"``, ``"auto"``; None = ``"cpu"`` (the GPU gains too little here).
        max_bytes: Memory budget of one chunk of replicates.

    Returns:
        The result.

    Raises:
        ConfigError: On ``n_boot < 2``, ``mean_block < 1`` or a benchmark of the wrong length.
    """
    if n_boot < 2:
        raise ConfigError(f"n_boot must be >= 2, got {n_boot}")
    if mean_block is not None and not mean_block >= 1:
        raise ConfigError(f"mean_block must be >= 1, got {mean_block}")
    _check_seed(seed)
    frame = returns.to_frame() if isinstance(returns, pd.Series) else returns
    if benchmark is not None:
        bench = np.asarray(benchmark, dtype=float).ravel()
        if bench.shape[0] != len(frame):
            raise ConfigError(f"benchmark has {bench.shape[0]} values for {len(frame)} rows")
        frame = frame.sub(bench, axis=0)
    sample = _common_sample(frame)
    n, k = sample.values.shape
    block = _block_length(mean_block, n)
    if n < 3 or k < 1:
        logger.warning("reality_check: %d row(s) and %d usable trial(s); statistics are NaN", n, k)
        return _nan_spa(n_boot, block, n, k)
    d = sample.values
    dbar = d.mean(axis=0)
    means = _boot_means(d, n_boot, block, seed, array_module(resolve_device(device, gpu_pays=False)), max_bytes)
    root = math.sqrt(n)
    z = root * (means - dbar)  # the bootstrap null of root-n times the mean
    omega = z.std(axis=0, ddof=1)
    v = root * dbar
    t_rc = float(v.max())
    p_rc = float(np.mean(z.max(axis=1) >= t_rc))
    stud = v / omega
    t_spa = float(max(stud.max(), 0.0))
    cut = math.sqrt(2.0 * math.log(math.log(n)))
    g = {"p_lower": np.maximum(dbar, 0.0), "p_consistent": np.where(stud >= -cut, dbar, 0.0), "p_upper": dbar}
    p = {
        name: float(np.mean(np.maximum(((z + root * (dbar - gk)) / omega).max(axis=1), 0.0) >= t_spa))
        for name, gk in g.items()
    }
    return SPAResult(
        best=sample.columns[int(np.argmax(stud))],
        statistic_rc=t_rc,
        statistic_spa=t_spa,
        pvalue_rc=p_rc,
        p_lower=p["p_lower"],
        p_consistent=p["p_consistent"],
        p_upper=p["p_upper"],
        n_boot=n_boot,
        mean_block=block,
        n_obs=n,
        n_trials=k,
    )


# --- bootstrap intervals -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapCI:
    """Percentile bootstrap intervals of the Sharpe ratio and the maximum drawdown of one return series.

    Attributes:
        sharpe: Annualised Sharpe ratio of the sample.
        sharpe_lo: Lower bound of its interval.
        sharpe_hi: Upper bound.
        max_drawdown: Largest fall of the cumulative sum of returns from its running peak (peak floored at 0), positive.
        dd_lo: Lower bound of its interval.
        dd_hi: Upper bound.
        sharpe_samples: Annualised Sharpe ratio of every resample.
        dd_samples: Maximum drawdown of every resample.
        level: Confidence level of the intervals.
        n_boot: Bootstrap replicates.
        mean_block: Mean block length of the stationary bootstrap.
        n_obs: Returns used.
    """

    sharpe: float
    sharpe_lo: float
    sharpe_hi: float
    max_drawdown: float
    dd_lo: float
    dd_hi: float
    sharpe_samples: np.ndarray
    dd_samples: np.ndarray
    level: float
    n_boot: int
    mean_block: float
    n_obs: int


def _nan_ci(level: float, n_boot: int, block: float, n_obs: int) -> BootstrapCI:
    nan, none = math.nan, np.empty(0)
    return BootstrapCI(nan, nan, nan, nan, nan, nan, none, none, level, n_boot, block, n_obs)


def _interval(x: np.ndarray, level: float) -> tuple[float, float]:
    ok = x[np.isfinite(x)]
    if ok.size == 0:
        return math.nan, math.nan
    lo, hi = np.quantile(ok, [(1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0])
    return float(lo), float(hi)


def bootstrap_ci(
    returns: Any,
    n_boot: int = 2000,
    mean_block: float | None = None,
    level: float = 0.95,
    seed: int = 0,
    periods: int = PERIODS_PER_YEAR,
    device: str | None = None,
    max_bytes: int = _BYTES_BUDGET,
) -> BootstrapCI:
    """Percentile bootstrap intervals of the Sharpe ratio and the maximum drawdown of a return series.

    The stationary bootstrap keeps the series' short-range dependence. The Sharpe ratio of every resample comes from
    its first two moments (one matrix product); the drawdown from the resampled cumulative path. A non-finite return is
    dropped (logged); fewer than 3 returns or no variance give NaN.

    Args:
        returns: Daily net returns of one trial.
        n_boot: Bootstrap replicates (>= 1).
        mean_block: Mean block length (default ``max(2, round(n ** (1/3)))``).
        level: Confidence level in (0, 1).
        seed: Seed of the bootstrap (the same indices on every device).
        periods: Periods per year for the annualised Sharpe ratio.
        device: ``"cpu"``, ``"gpu"``, ``"auto"``; None = ``"auto"`` from :data:`VALIDATION_GPU_MIN_CELLS` resampled
            values up, ``"cpu"`` below.
        max_bytes: Memory budget of one chunk of replicates.

    Returns:
        The intervals, the sample values and the resample values.

    Raises:
        ConfigError: On ``n_boot < 1``, ``mean_block < 1`` or a level outside (0, 1).
    """
    if n_boot < 1:
        raise ConfigError(f"n_boot must be >= 1, got {n_boot}")
    if mean_block is not None and not mean_block >= 1:
        raise ConfigError(f"mean_block must be >= 1, got {mean_block}")
    if not 0 < level < 1:
        raise ConfigError(f"level must be in (0, 1), got {level}")
    _check_seed(seed)
    r = np.asarray(returns, dtype=float).ravel()
    finite = np.isfinite(r)
    if not finite.all():
        logger.info("bootstrap_ci: %d non-finite return(s) dropped", int((~finite).sum()))
    r = r[finite]
    n = int(r.size)
    block = _block_length(mean_block, n)
    if n < 3 or not np.ptp(r) > 0:
        logger.warning("bootstrap_ci: %d return(s) or no variance; the intervals are NaN", n)
        return _nan_ci(level, n_boot, block, n)
    root = math.sqrt(periods)
    cum = np.cumsum(r)
    point_dd = float((np.maximum(np.maximum.accumulate(cum), 0.0) - cum).max())
    xp = _resolve_bootstrap(device, n * n_boot)
    rx = xp.asarray(r)
    moments = xp.asarray(np.column_stack([r, r * r]))
    sharpe_s: list[np.ndarray] = []
    dd_s: list[np.ndarray] = []
    step = _chunk_size(n, max_bytes)
    for first in range(0, n_boot, step):
        idx = _rows(seed, first, min(first + step, n_boot), n, block)
        m = to_numpy(xp.asarray(_weights(idx)) @ moments)
        var = (m[:, 1] - m[:, 0] ** 2) * n / (n - 1.0)
        sharpe_s.append(np.where(var > 0, m[:, 0] / np.sqrt(np.where(var > 0, var, 1.0)) * root, np.nan))
        paths = xp.cumsum(rx[xp.asarray(idx)], axis=1)
        dd_s.append(to_numpy((xp.maximum(cummax(paths, xp), 0.0) - paths).max(axis=1)))
    sharpe_all, dd_all = np.concatenate(sharpe_s), np.concatenate(dd_s)
    s_lo, s_hi = _interval(sharpe_all, level)
    d_lo, d_hi = _interval(dd_all, level)
    return BootstrapCI(
        sharpe=float(r.mean() / r.std(ddof=1) * root),
        sharpe_lo=s_lo,
        sharpe_hi=s_hi,
        max_drawdown=point_dd,
        dd_lo=d_lo,
        dd_hi=d_hi,
        sharpe_samples=sharpe_all,
        dd_samples=dd_all,
        level=level,
        n_boot=n_boot,
        mean_block=block,
        n_obs=n,
    )


# --- probability of backtest overfitting -----------------------------------------------------------------------------

#: Most blocks :func:`pbo` accepts (``C(20, 10) = 184 756`` combinations).
MAX_BLOCKS = 20

_TIE = 1e-12  # Sharpe ratios closer than this share a rank


@dataclass(frozen=True)
class PBOResult:
    """Probability of backtest overfitting by combinatorially symmetric cross-validation (CSCV).

    Attributes:
        pbo: Share of the combinations in which the in-sample best trial ranks in the lower half out of sample
            (``logit <= 0``); about 0.5 when no trial has skill, near 0 when the best one keeps its rank.
        prob_loss: Share of the combinations in which the in-sample best trial loses money out of sample.
        logits: ``ln(w / (1 - w))`` of the relative out-of-sample rank ``w`` of the in-sample best trial, per
            combination.
        is_sharpe: Its per-period Sharpe ratio in sample, per combination.
        oos_sharpe: Its per-period Sharpe ratio out of sample, per combination.
        n_combinations: ``C(n_blocks, n_blocks / 2)``.
        n_blocks: Blocks the sample was cut into.
        n_trials: Trials ranked.
    """

    pbo: float
    prob_loss: float
    logits: np.ndarray
    is_sharpe: np.ndarray
    oos_sharpe: np.ndarray
    n_combinations: int
    n_blocks: int
    n_trials: int


def _pooled_sharpe(s1: Any, s2: Any, count: int, xp: ModuleType) -> Any:
    """Per-period Sharpe ratio from the sum and the sum of squares of ``count`` returns (NaN without variance)."""
    mean = s1 / count
    var = (s2 - count * mean**2) / (count - 1.0)
    ok = var > 0
    return xp.where(ok, mean / xp.sqrt(xp.where(ok, var, 1.0)), xp.nan)


def pbo(
    returns: pd.DataFrame, n_blocks: int = 16, device: str | None = None, max_bytes: int = _BYTES_BUDGET
) -> PBOResult:
    """Probability of backtest overfitting (Bailey, Borwein, Lopez de Prado and Zhu 2017).

    The common sample (the rows where every trial is finite; flat trials are left out) loses its leading
    ``n % n_blocks`` rows and is cut into ``n_blocks`` equal contiguous blocks. For every way of choosing half of
    them as the in-sample set, the trial with the best pooled Sharpe ratio in sample is ranked among all trials out of
    sample (ascending: rank 1 is the worst; ties share the mean rank), ``w = rank / (K + 1)``, and
    ``PBO = share(ln(w / (1 - w)) <= 0)``. With an odd number of trials the median rank gives a logit of exactly 0, so
    noise yields ``(K + 1) / (2 K)``, slightly above 0.5. Fewer than 2 usable trials or fewer than ``2 * n_blocks`` rows
    give NaN (logged).

    Args:
        returns: Daily net returns, one column per trial.
        n_blocks: Even number of blocks, 4 to :data:`MAX_BLOCKS`.
        device: ``"cpu"``, ``"gpu"``, ``"auto"``; None = ``"cpu"`` (the GPU gains too little here).
        max_bytes: Memory budget of one chunk of combinations.

    Returns:
        The result.

    Raises:
        ConfigError: If ``n_blocks`` is odd, below 4 or above :data:`MAX_BLOCKS`.
    """
    if n_blocks < 4 or n_blocks % 2 or n_blocks > MAX_BLOCKS:
        raise ConfigError(f"n_blocks must be even, from 4 to {MAX_BLOCKS}, got {n_blocks}")
    sample = _common_sample(returns)
    n, k = sample.values.shape
    count = math.comb(n_blocks, n_blocks // 2)
    if k < 2 or n < 2 * n_blocks:
        logger.warning("pbo: %d usable trial(s) and %d row(s) for %d blocks; the result is NaN", k, n, n_blocks)
        nan, none = math.nan, np.empty(0)
        return PBOResult(nan, nan, none, none, none, count, n_blocks, k)
    xp = array_module(resolve_device(device, gpu_pays=False))
    m = n // n_blocks
    blocks = sample.values[n - m * n_blocks :].reshape(n_blocks, m, k)
    s1, s2 = xp.asarray(blocks.sum(axis=1)), xp.asarray((blocks**2).sum(axis=1))
    tot1, tot2 = s1.sum(axis=0), s2.sum(axis=0)
    half = n_blocks // 2
    combos = np.array(list(itertools.combinations(range(n_blocks), half)))
    step = max(1, max_bytes // (64 * k))
    logits, ins, oos = [], [], []
    for first in range(0, count, step):
        chosen = combos[first : first + step]
        mask = np.zeros((len(chosen), n_blocks))
        mask[np.arange(len(chosen))[:, None], chosen] = 1.0
        w = xp.asarray(mask)
        a1, a2 = w @ s1, w @ s2
        sr_in = _pooled_sharpe(a1, a2, half * m, xp)
        sr_out = _pooled_sharpe(tot1 - a1, tot2 - a2, half * m, xp)
        pick = xp.argmax(xp.where(xp.isfinite(sr_in), sr_in, -xp.inf), axis=1)
        rows = xp.arange(len(chosen))
        chosen_out = sr_out[rows, pick]
        less = (sr_out < chosen_out[:, None] - _TIE).sum(axis=1)
        same = (xp.abs(sr_out - chosen_out[:, None]) <= _TIE).sum(axis=1)  # includes the pick itself
        omega = (less + (same + 1.0) / 2.0) / (k + 1.0)
        logits.append(to_numpy(xp.log(omega / (1.0 - omega))))
        ins.append(to_numpy(sr_in[rows, pick]))
        oos.append(to_numpy(chosen_out))
    lg, is_s, oos_s = np.concatenate(logits), np.concatenate(ins), np.concatenate(oos)
    return PBOResult(
        pbo=float(np.mean(lg <= 0)),
        prob_loss=float(np.mean(oos_s < 0)),
        logits=lg,
        is_sharpe=is_s,
        oos_sharpe=oos_s,
        n_combinations=count,
        n_blocks=n_blocks,
        n_trials=k,
    )


# --- purged splits ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Split:
    """One train / test division of the rows ``0 .. n_obs - 1``.

    Attributes:
        train: Sorted training rows (after purging and embargo), int64.
        test: Sorted test rows, int64.
    """

    train: np.ndarray
    test: np.ndarray


def purged_kfold(n_obs: int, n_splits: int = 5, horizon: int = 0, embargo: int = 0) -> list[Split]:
    """Contiguous K-fold with purging and an embargo (Lopez de Prado 2018, ch. 7).

    The label of row ``i`` spans rows ``i .. i + horizon``. For a test fold ``a .. b`` the training set excludes every
    row whose label overlaps the test labels' span ``a .. b + horizon`` and the ``embargo`` rows after those labels,
    that is the rows ``a - horizon .. b + horizon + embargo``: the embargo starts where the last test label ends.

    Args:
        n_obs: Rows (>= ``n_splits``).
        n_splits: Folds (>= 2).
        horizon: Rows a label looks ahead (>= 0).
        embargo: Rows after a test fold kept out of training (>= 0).

    Returns:
        One :class:`Split` per fold, in time order; the test folds partition the rows.

    Raises:
        ConfigError: On ``n_splits < 2``, ``n_splits > n_obs``, or a negative ``horizon`` or ``embargo``.
    """
    if n_splits < 2 or n_splits > n_obs:
        raise ConfigError(f"n_splits must be from 2 to n_obs ({n_obs}), got {n_splits}")
    if horizon < 0 or embargo < 0:
        raise ConfigError(f"horizon and embargo must be >= 0, got {horizon} and {embargo}")
    rows = np.arange(n_obs, dtype=np.int64)
    out = []
    for fold in np.array_split(rows, n_splits):
        a, b = int(fold[0]), int(fold[-1])
        cut = (rows >= a - horizon) & (rows <= b + horizon + embargo)
        out.append(Split(rows[~cut], fold))
    return out


def walk_forward(
    n_obs: int,
    train_size: int,
    test_size: int,
    step: int | None = None,
    horizon: int = 0,
    expanding: bool = False,
) -> list[Split]:
    """Walk-forward splits: a training window, then the test window right after it, rolled forward.

    The training rows whose label (``horizon`` rows ahead) reaches the test window are purged, so the last ``horizon``
    training rows are dropped. There is no embargo: nothing trains after a test window.

    Args:
        n_obs: Rows.
        train_size: Rows of the first training window (>= 1).
        test_size: Rows of every test window (>= 1).
        step: Rows the windows move each time (default ``test_size``).
        horizon: Rows a label looks ahead (>= 0, below ``train_size``).
        expanding: Keep the training start at row 0 instead of rolling a fixed-size window.

    Returns:
        One :class:`Split` per window that fits, in time order.

    Raises:
        ConfigError: On non-positive sizes or step, ``horizon >= train_size``, or a first window that does not fit.
    """
    stride = test_size if step is None else step
    if train_size < 1 or test_size < 1 or stride < 1:
        raise ConfigError(f"train_size, test_size and step must be >= 1, got {train_size}, {test_size}, {stride}")
    if not 0 <= horizon < train_size:
        raise ConfigError(f"horizon must be from 0 to train_size - 1, got {horizon}")
    if train_size + test_size > n_obs:
        raise ConfigError(f"the first window needs {train_size + test_size} rows, got {n_obs}")
    out = []
    start = train_size
    while start + test_size <= n_obs:
        first = 0 if expanding else start - train_size
        out.append(
            Split(
                np.arange(first, start - horizon, dtype=np.int64),
                np.arange(start, start + test_size, dtype=np.int64),
            )
        )
        start += stride
    return out


# --- the report ------------------------------------------------------------------------------------------------------

_TABLE_COLUMNS = ["annual_sharpe", "psr", "pvalue", "p_holm", "p_bhy", "haircut_holm", "haircut_bhy"]

#: Thresholds of the verdict: least deflated probability, largest PBO, largest SPA p-value (conventions: 95 %, a
#: majority of combinations, 5 %).
VERDICT_LIMITS = (0.95, 0.5, 0.05)


@dataclass(frozen=True)
class ValidationReport:
    """Everything :func:`validate_trials` says about a set of trials.

    Attributes:
        table: One row per trial, indexed like the input columns: ``annual_sharpe`` and its ``psr`` (probability the
            true Sharpe is positive), one-sided ``pvalue``, ``p_holm`` / ``p_bhy`` (that p-value adjusted over all
            trials) and the Harvey-Liu-Zhu ``haircut_holm`` / ``haircut_bhy`` (fraction of the Sharpe that does not
            survive). All computed on the common sample, so the Sharpe ratios differ from a sweep's own-start ones.
        best: The trial with the highest Sharpe ratio (None when undefined).
        dsr: :func:`deflated_sharpe` of the best trial.
        pbo: :func:`pbo` of the trials.
        spa: :func:`reality_check` of the trials against zero.
        ci: :func:`bootstrap_ci` of the best trial.
        n_trials: Trials tested (columns with a defined Sharpe ratio on the common sample).
        n_obs: Rows of the common sample.
        first_row: Index label of the first row of the common sample.
        verdict: ``"robust"`` (``dsr >= 0.95``, ``pbo < 0.5`` and ``spa.p_consistent < 0.05``, or the
            ``limits`` given), ``"overfit"`` (none of them) or ``"inconclusive"`` (some, or an undefined statistic).
    """

    table: pd.DataFrame
    best: Any
    dsr: DeflatedSharpe
    pbo: PBOResult
    spa: SPAResult
    ci: BootstrapCI
    n_trials: int
    n_obs: int
    first_row: Any
    verdict: str


def _verdict(dsr: float, pbo_value: float, spa_p: float, limits: tuple[float, float, float] = VERDICT_LIMITS) -> str:
    """``robust`` when all three criteria hold, ``overfit`` when none does, else ``inconclusive`` (also for NaN)."""
    if not all(np.isfinite([dsr, pbo_value, spa_p])):
        return "inconclusive"
    holds = (dsr >= limits[0], pbo_value < limits[1], spa_p < limits[2])
    if all(holds):
        return "robust"
    return "overfit" if not any(holds) else "inconclusive"


def validate_trials(
    returns: pd.DataFrame | pd.Series,
    n_trials: int | None = None,
    n_boot: int = 1000,
    mean_block: float | None = None,
    n_blocks: int = 16,
    seed: int = 0,
    periods: int = PERIODS_PER_YEAR,
    device: str | None = None,
    limits: tuple[float, float, float] = VERDICT_LIMITS,
) -> ValidationReport:
    """Is the best of these trials more than luck? Deflated Sharpe, PBO, SPA, adjusted p-values, a bootstrap interval.

    Columns without any finite value or without variance are left out, then everything is computed on the **common
    sample**: the rows where every remaining trial is finite (the trials of a sweep start at different rows; theory
    needs one sample length for all of them). Fewer than 2 trials or fewer than ``2 * n_blocks`` rows give NaN
    statistics and the verdict ``"inconclusive"``, never an exception.

    Args:
        returns: Daily net returns, one column per trial (e.g. :func:`commodities_quant.sweep.sweep_returns`).
        n_trials: Trials to deflate the Sharpe ratio for (default: the trials tested); pass an effective count for a
            grid of correlated trials.
        n_boot: Bootstrap replicates (Reality Check / SPA and the interval).
        mean_block: Mean block length of the stationary bootstrap (default ``max(2, round(n ** (1/3)))``).
        n_blocks: Blocks of the cross-validation of :func:`pbo` (even, 4 to :data:`MAX_BLOCKS`).
        seed: Seed of the bootstrap.
        periods: Periods per year.
        device: ``"cpu"``, ``"gpu"``, ``"auto"``; None = the default of each routine (the GPU only for a large
            :func:`bootstrap_ci`).
        limits: Thresholds of the verdict, see :data:`VERDICT_LIMITS`.

    Returns:
        The report.
    """
    _check_seed(seed)
    frame = returns.to_frame() if isinstance(returns, pd.Series) else returns
    sample = _common_sample(frame)
    n, k = sample.values.shape
    clean = pd.DataFrame(sample.values, index=sample.index, columns=sample.columns)
    first = sample.index[0] if n else None
    if k < 2 or n < 2 * n_blocks:
        logger.warning("validate_trials: %d usable trial(s) and %d row(s); the report is NaN", k, n)
        nan = math.nan
        block = _block_length(mean_block, n)
        return ValidationReport(
            table=pd.DataFrame(np.nan, index=sample.columns, columns=_TABLE_COLUMNS),
            best=None,
            dsr=DeflatedSharpe(None, nan, nan, nan, nan, nan, nan, k, n, nan, nan, nan),
            pbo=pbo(clean, n_blocks, device),
            spa=_nan_spa(n_boot, block, n, k),
            ci=_nan_ci(0.95, n_boot, block, n),
            n_trials=k,
            n_obs=n,
            first_row=first,
            verdict="inconclusive",
        )
    moments = np.array([_moments(sample.values[:, j]) for j in range(k)])  # sharpe, n, skew, kurtosis
    sr, obs, skew, kurt = moments.T
    psr = probabilistic_sharpe(sr, obs, skew, kurt, 0.0)
    annual = sr * math.sqrt(periods)
    pvalue = 1.0 - psr
    table = pd.DataFrame(
        {
            "annual_sharpe": annual,
            "psr": psr,
            "pvalue": pvalue,
            "p_holm": adjust_pvalues(pvalue, "holm"),
            "p_bhy": adjust_pvalues(pvalue, "bhy"),
            "haircut_holm": haircut_sharpe(annual, obs, "holm", periods),
            "haircut_bhy": haircut_sharpe(annual, obs, "bhy", periods),
        },
        index=sample.columns,
    )
    dsr = deflated_sharpe(clean, n_trials, periods)
    spa = reality_check(clean, None, n_boot, mean_block, seed, device)
    ci = bootstrap_ci(clean[dsr.column], n_boot, mean_block, 0.95, seed, periods, device)
    result = pbo(clean, n_blocks, device)
    return ValidationReport(
        table=table,
        best=dsr.column,
        dsr=dsr,
        pbo=result,
        spa=spa,
        ci=ci,
        n_trials=k,
        n_obs=n,
        first_row=first,
        verdict=_verdict(dsr.dsr, result.pbo, spa.p_consistent, limits),
    )

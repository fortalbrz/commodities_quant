"""Regimes: a Gaussian hidden Markov model filtered forward (EM in NumPy), and a CUSUM change-point detector.

The HMM is fitted by EM on the first ``fit_rows`` observations only; every row is then filtered forward with those
fixed parameters, so a row's regime probability uses only data up to that row (rows inside the fit window are flagged
``in_sample``: their parameters saw the whole window). States are ordered by volatility, state 0 the calmest.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError

logger = logging.getLogger(__name__)

MAX_STATES = 4
MIN_FIT_ROWS = 50
_VAR_FLOOR = 1e-12
#: A state may not be narrower than 10 % of the sample deviation: stops a state collapsing onto exact-zero returns.
_REL_FLOOR = 1e-2


@dataclass(frozen=True)
class RegimeResult:
    """A fitted and filtered HMM.

    Attributes:
        prob: Filtered state probabilities (row ``t`` uses data up to ``t``), columns ``0 .. K-1`` (volatility order).
        means: State means.
        sigmas: State standard deviations.
        trans: Transition matrix (row = from, column = to).
        in_sample: True on the rows of the fit window.
        loglik: Log-likelihood of the fit window.
    """

    prob: pd.DataFrame
    means: np.ndarray
    sigmas: np.ndarray
    trans: np.ndarray
    in_sample: pd.Series
    loglik: float


def _emission(x: np.ndarray, means: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Density of each finite observation under each state, shape ``(T, K)``; 1 where the observation is NaN."""
    z = (x[:, None] - means[None, :]) ** 2 / var[None, :]
    dens = np.exp(-0.5 * z) / np.sqrt(2.0 * math.pi * var[None, :])
    return np.where(np.isfinite(x)[:, None], np.maximum(dens, 1e-300), 1.0)


def _forward(b: np.ndarray, trans: np.ndarray, pi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scaled forward pass: filtered probabilities ``(T, K)`` and the per-row scales."""
    t_len, k = b.shape
    alpha = np.empty((t_len, k))
    scale = np.empty(t_len)
    a = pi * b[0]
    scale[0] = a.sum()
    alpha[0] = a / scale[0]
    for t in range(1, t_len):
        a = (alpha[t - 1] @ trans) * b[t]
        scale[t] = a.sum()
        alpha[t] = a / scale[t]
    return alpha, scale


def _em(x: np.ndarray, k: int, n_iter: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    finite = np.isfinite(x)
    centred = np.abs(x - np.nanmean(x))
    cut = np.nanquantile(centred, np.linspace(0.0, 1.0, k + 1)[1:-1])
    group = np.where(finite, np.searchsorted(cut, np.nan_to_num(centred)), 0)
    gamma = np.eye(k)[group]
    pi = np.full(k, 1.0 / k)
    trans = np.full((k, k), 0.05 / max(k - 1, 1)) + np.eye(k) * (0.95 - 0.05 / max(k - 1, 1))
    loglik = -np.inf
    means = np.zeros(k)
    var = np.ones(k)
    floor = max(_VAR_FLOOR, _REL_FLOOR * float(np.nanvar(x)))
    for _ in range(n_iter):
        w = gamma * finite[:, None]
        n_k = np.maximum(w.sum(axis=0), 1e-9)
        xf = np.nan_to_num(x)
        means = (w * xf[:, None]).sum(axis=0) / n_k
        var = np.maximum((w * (xf[:, None] - means[None, :]) ** 2).sum(axis=0) / n_k, floor)
        b = _emission(x, means, var)
        alpha, scale = _forward(b, trans, pi)
        new = float(np.log(scale).sum())
        beta = np.empty_like(alpha)
        beta[-1] = 1.0
        for t in range(len(x) - 2, -1, -1):
            beta[t] = (trans @ (b[t + 1] * beta[t + 1])) / scale[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = np.zeros((k, k))
        for t in range(len(x) - 1):
            m = alpha[t][:, None] * trans * (b[t + 1] * beta[t + 1])[None, :]
            xi += m / m.sum()
        trans = xi / np.maximum(xi.sum(axis=1, keepdims=True), 1e-12)
        pi = gamma[0]
        if abs(new - loglik) < 1e-7 * (1.0 + abs(new)):
            loglik = new
            break
        loglik = new
    return pi, trans, means, np.sqrt(var), loglik


def hmm_filter(returns: pd.Series, n_states: int = 2, fit_rows: int = 756, n_iter: int = 100) -> RegimeResult:
    """Fit a Gaussian HMM on the first ``fit_rows`` rows and filter every row forward.

    Args:
        returns: One return series (NaN allowed: a missing row carries the state forward).
        n_states: Hidden states (2 to 4).
        fit_rows: Rows of the EM fit window (>= 50).
        n_iter: EM iterations (>= 1).

    Returns:
        The result; probabilities are NaN (and the problem logged) when the window holds fewer than ``fit_rows``
        rows or fewer than 50 finite values. ``ConfigError`` on invalid arguments.
    """
    if not 2 <= n_states <= MAX_STATES or fit_rows < MIN_FIT_ROWS or n_iter < 1:
        raise ConfigError(
            f"need 2 <= n_states <= {MAX_STATES}, fit_rows >= {MIN_FIT_ROWS}, n_iter >= 1; "
            f"got {n_states}, {fit_rows}, {n_iter}"
        )
    x = pd.to_numeric(returns, errors="coerce").to_numpy(dtype=float)
    cols = list(range(n_states))
    in_sample = pd.Series(np.arange(len(x)) < fit_rows, index=returns.index, name="in_sample")
    window = x[:fit_rows]
    if len(window) < fit_rows or np.isfinite(window).sum() < MIN_FIT_ROWS:
        logger.warning("regime: fewer than %d usable rows in the fit window; probabilities are NaN", MIN_FIT_ROWS)
        nan = np.full(n_states, np.nan)
        return RegimeResult(
            pd.DataFrame(np.nan, index=returns.index, columns=cols),
            nan,
            nan,
            np.full((n_states, n_states), np.nan),
            in_sample,
            math.nan,
        )
    pi, trans, means, sigmas, loglik = _em(window, n_states, n_iter)
    order = np.argsort(sigmas)
    pi, means, sigmas, trans = pi[order], means[order], sigmas[order], trans[np.ix_(order, order)]
    alpha, _ = _forward(_emission(x, means, sigmas**2), trans, pi)
    return RegimeResult(pd.DataFrame(alpha, index=returns.index, columns=cols), means, sigmas, trans, in_sample, loglik)


def cusum(returns: pd.Series, k: float = 0.5, h: float = 5.0, min_rows: int = 60) -> pd.DataFrame:
    """Two-sided CUSUM of returns standardised with the mean and deviation of the rows *before* each one.

    Args:
        returns: One return series.
        k: Allowance in standard deviations (>= 0): the shift to ignore.
        h: Decision threshold in standard deviations (> 0).
        min_rows: Rows of history before a statistic is formed (>= 2).

    Returns:
        Frame ``z`` (standardised return), ``s_pos`` / ``s_neg`` (the sums), ``signal`` (+1 / -1 on the row where a
        shift is flagged, then the sum restarts; 0 otherwise). Row ``t`` uses data up to ``t`` only.
    """
    if k < 0 or not h > 0 or min_rows < 2:
        raise ConfigError(f"need k >= 0, h > 0, min_rows >= 2; got {k}, {h}, {min_rows}")
    x = pd.to_numeric(returns, errors="coerce")
    mean = x.expanding(min_periods=min_rows).mean().shift(1)
    std = x.expanding(min_periods=min_rows).std().shift(1)
    z = ((x - mean) / std.where(std > 0)).to_numpy(dtype=float)
    s_pos, s_neg, sig = np.zeros(len(z)), np.zeros(len(z)), np.zeros(len(z), dtype=int)
    up = dn = 0.0
    for t, v in enumerate(z):
        if np.isfinite(v):
            up, dn = max(0.0, up + v - k), min(0.0, dn + v + k)
            if up > h:
                sig[t], up, dn = 1, 0.0, 0.0
            elif dn < -h:
                sig[t], up, dn = -1, 0.0, 0.0
        s_pos[t], s_neg[t] = up, dn
    return pd.DataFrame({"z": z, "s_pos": s_pos, "s_neg": s_neg, "signal": sig}, index=returns.index)

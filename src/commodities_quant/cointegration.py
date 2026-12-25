"""Cointegration: efficient hedge ratios, Phillips-Ouliaris, a Kalman hedge, Johansen (``stats`` extra).

Hedge ratios of ``y`` on ``x`` (one or more regressors) by OLS (Newey-West standard errors), dynamic OLS (Stock
and Watson; leads and lags by BIC up to ``n^(1/3)`` each, kernel covariance), fully modified OLS (Phillips and
Hansen) or canonical cointegrating regression (Park), the last three from ``arch``. The spread is
``y - alpha - x @ beta``; its half-life and standard deviation measure how fast and how far it reverts.

``kalman_hedge`` tracks a time-varying ``(alpha, beta)`` without look-ahead: the series are demeaned by their warm-up
means (so a constant shift of either series, as appending stored data gives, changes nothing), the observation
variance comes from an OLS fit on the warm-up rows, and each row uses only earlier rows.

Use levels here (roots: log ratio-adjusted prices; spreads: difference-adjusted values) and keep an intercept: stored
levels are anchored at their last row, so appended data shifts every earlier level by a constant, which an intercept
absorbs.
"""

from __future__ import annotations

import importlib
import logging
import math
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.backend import array_module, resolve_device, to_numpy
from commodities_quant.errors import ConfigError, DependencyError
from commodities_quant.leadlag import var_order
from commodities_quant.stats import MIN_PAIRS, half_life

logger = logging.getLogger(__name__)

#: Hedge-ratio estimators.
HEDGE_METHODS = ("ols", "dols", "fmols", "ccr", "johansen")
#: Deterministic terms of a hedge regression.
HEDGE_TRENDS = ("n", "c", "ct")
#: Columns a Johansen system accepts (the reach of the Osterwald-Lenum critical-value tables).
JOHANSEN_MAX_SERIES = 12
#: The GPU pays for the Johansen bootstrap. 2026-12-20, idle RTX 5060 Ti, 4 x 2500, 999 replicates: CPU 0.867 s,
#: GPU 3.597 s (x0.2), so False.
JOHANSEN_GPU_PAYS = False
#: Memory budget of one chunk of bootstrap replicates (results do not depend on it).
JOHANSEN_MAX_BYTES = 2**28
#: Asymptotic critical-value columns: 90 %, 95 %, 99 %.
_LEVELS = {0.10: 0, 0.05: 1, 0.01: 2}


def _module(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise DependencyError(
            f"cointegration needs {name.split('.', maxsplit=1)[0]}: pip install 'commodities-quant[stats]'"
        ) from exc


@dataclass(frozen=True)
class HedgeResult:
    """A hedge ratio and the spread it implies.

    Attributes:
        method: Estimator.
        beta: Coefficient per regressor (the hedge ratio).
        alpha: Intercept (0 with ``trend="n"``).
        trend: Coefficient of the row index ``t = 0..n-1`` (0 unless ``trend="ct"``).
        se: Standard error per regressor.
        spread: ``y - alpha - trend * t - x @ beta`` on the common dates.
        half_life: Mean-reversion half-life of the spread (rows).
        sigma_eq: Standard deviation of the spread.
        n: Common observations.
    """

    method: str
    beta: pd.Series
    alpha: float
    trend: float
    se: pd.Series
    spread: pd.Series
    half_life: float
    sigma_eq: float
    n: int


@dataclass(frozen=True)
class CointTest:
    """A residual-based cointegration test (null: no cointegration).

    Attributes:
        test: Test statistic kind.
        stat: Statistic.
        pvalue: p-value.
        critical: Critical values at ``"1%"``, ``"5%"``, ``"10%"``.
    """

    test: str
    stat: float
    pvalue: float
    critical: dict[str, float]


def _align(y: pd.Series, x: pd.Series | pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    xf = x.to_frame(name=x.name if x.name is not None else "x") if isinstance(x, pd.Series) else x.copy()
    xf.columns = [str(c) for c in xf.columns]
    both = pd.concat([pd.Series(y, dtype=float).rename("__y__"), xf.astype(float)], axis=1, join="inner")
    both = both[np.isfinite(both.to_numpy()).all(axis=1)]
    return both.pop("__y__"), both


def _degenerate(yv: pd.Series, xf: pd.DataFrame) -> str | None:
    if len(yv) < 2 * MIN_PAIRS:
        return f"{len(yv)} common row(s)"
    if np.ptp(yv.to_numpy()) == 0 or (np.ptp(xf.to_numpy(), axis=0) == 0).any():
        return "a constant series"
    design = np.column_stack([np.ones(len(yv)), xf.to_numpy()])
    resid = yv.to_numpy() - design @ np.linalg.lstsq(design, yv.to_numpy(), rcond=None)[0]
    if float(np.var(resid)) <= 1e-12 * float(np.var(yv.to_numpy())):
        return "an exact linear relation (no spread)"
    return None


def _nan_hedge(method: str, xf: pd.DataFrame, n: int) -> HedgeResult:
    nan = pd.Series(np.nan, index=list(xf.columns), dtype=float)
    empty = pd.Series(dtype=float, name="spread")
    return HedgeResult(method, nan, math.nan, math.nan, nan.copy(), empty, math.nan, math.nan, n)


def _deterministic(index: pd.Index, trend: str) -> pd.DataFrame:
    """Columns ``const`` (unless ``n``) and ``trend`` = row index 0..n-1 (``ct``)."""
    columns = {}
    if trend != "n":
        columns["const"] = np.ones(len(index))
    if trend == "ct":
        columns["trend"] = np.arange(len(index), dtype=float)
    return pd.DataFrame(columns, index=index)


Fit = tuple[pd.Series, float, float, pd.Series]  # beta, alpha, trend, se


def _ols(yv: pd.Series, xf: pd.DataFrame, trend: str) -> Fit:
    lm = _module("statsmodels.regression.linear_model")
    terms = _deterministic(xf.index, trend)
    design = pd.concat([terms, xf], axis=1)
    maxlags = int(4 * (len(yv) / 100) ** (2 / 9))
    fit = lm.OLS(yv, design).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    params = fit.params
    return params[xf.columns], float(params.get("const", 0.0)), float(params.get("trend", 0.0)), fit.bse[xf.columns]


def _arch_fit(method: str, yv: pd.Series, xf: pd.DataFrame, trend: str) -> Fit:
    mod = _module("arch.unitroot.cointegration")
    if method == "dols":
        cap = max(1, int(len(yv) ** (1 / 3)))  # arch's default (12 (n/100)^0.25) overfits short samples
        fit = mod.DynamicOLS(yv, xf, trend=trend, method="bic", max_lag=cap, max_lead=cap).fit(cov_type="kernel")
    elif method == "fmols":
        fit = mod.FullyModifiedOLS(yv, xf, trend=trend).fit()
    else:
        fit = mod.CanonicalCointegratingReg(yv, xf, trend=trend).fit()
    params = fit.params
    return (
        params[xf.columns],
        float(params.get("const", 0.0)),
        float(params.get("trend", 0.0)),
        fit.std_errors[xf.columns],
    )


def _hedge_from(method: str, yv: pd.Series, xf: pd.DataFrame, fit: Fit) -> HedgeResult:
    beta, alpha, slope, se = fit
    beta, se = beta.astype(float), se.astype(float)
    spread = (yv - alpha - slope * np.arange(len(yv)) - xf @ beta).rename("spread")
    return HedgeResult(
        method, beta, alpha, slope, se, spread, float(half_life(spread, device="cpu")), float(spread.std()), len(yv)
    )


def hedge_ratio(y: pd.Series, x: pd.Series | pd.DataFrame, method: str = "dols", trend: str = "c") -> HedgeResult:
    """Hedge ratio of ``y`` on ``x`` and the spread it implies.

    Args:
        y: Levels of the series hedged.
        x: Levels of the hedge (a Series or one column per regressor); aligned on common dates.
        method: ``ols``, ``dols`` (default), ``fmols``, ``ccr`` or ``johansen`` (the first Johansen vector, VAR
            order by BIC; no standard error).
        trend: ``c`` (default), ``ct`` (intercept and a linear trend in the row index) or ``n`` (no intercept: only
            for series with a true zero). The spread removes both deterministic terms.

    Returns:
        The result; NaN with fewer than ``2 * MIN_PAIRS`` common rows, a constant series or an exact linear relation
        (logged).

    Raises:
        ConfigError: An unknown method or trend.
    """
    if method not in HEDGE_METHODS:
        raise ConfigError(f"unknown hedge method {method!r}; expected one of {', '.join(HEDGE_METHODS)}")
    if trend not in HEDGE_TRENDS:
        raise ConfigError(f"trend must be one of {', '.join(HEDGE_TRENDS)}, got {trend!r}")
    yv, xf = _align(y, x)
    problem = _degenerate(yv, xf)
    if problem:
        logger.warning("hedge ratio: %s; NaN result", problem)
        return _nan_hedge(method, xf, len(yv))
    try:
        if method == "ols":
            fit = _ols(yv, xf, trend)
        elif method == "johansen":
            fit = _johansen_hedge(yv, xf, trend)
        else:
            fit = _arch_fit(method, yv, xf, trend)
    except (ValueError, np.linalg.LinAlgError) as exc:
        logger.warning("hedge ratio: %s failed (%s); NaN result", method, exc)
        return _nan_hedge(method, xf, len(yv))
    return _hedge_from(method, yv, xf, fit)


def phillips_ouliaris(y: pd.Series, x: pd.Series | pd.DataFrame, test_type: str = "zt", trend: str = "c") -> CointTest:
    """Phillips-Ouliaris residual-based cointegration test (``arch``).

    Args:
        y: Levels of the dependent series.
        x: Levels of the regressor(s).
        test_type: ``zt`` (default), ``za``, ``pu`` or ``pz``.
        trend: ``c``, ``ct``, ``ctt`` or ``n``.

    Returns:
        The test; NaN with too few rows or a constant series (logged).
    """
    mod = _module("arch.unitroot.cointegration")
    yv, xf = _align(y, x)
    problem = _degenerate(yv, xf)
    if problem:
        logger.warning("phillips-ouliaris: %s; NaN result", problem)
        return CointTest(test_type, math.nan, math.nan, dict.fromkeys(("1%", "5%", "10%"), math.nan))
    res = mod.phillips_ouliaris(yv, xf, trend=trend, test_type=test_type)
    critical = {f"{int(k)}%": float(v) for k, v in res.critical_values.items()}
    return CointTest(test_type, float(res.stat), float(res.pvalue), critical)


def kalman_hedge(y: pd.Series, x: pd.Series, delta: float = 1e-4, warmup: int = 60) -> pd.DataFrame:
    """Time-varying hedge ratio by a Kalman filter, without look-ahead.

    The state ``(alpha, beta)`` is a random walk with covariance ``delta / (1 - delta) * I``; ``y`` and ``x`` are
    demeaned by their means over the first ``warmup`` rows, whose OLS fit also gives the initial state and the
    observation variance. Row ``t`` reports the state predicted from rows before it and the one-step prediction error.

    Args:
        y: Levels of the series hedged.
        x: Levels of the hedge (one series).
        delta: State noise (larger adapts faster).
        warmup: Rows used to start the filter (their outputs are NaN).

    Returns:
        Columns ``alpha`` (intercept of the demeaned series), ``beta``, ``spread`` (prediction error),
        ``spread_std`` and ``zscore``, on the common dates; all NaN with fewer than ``warmup + MIN_PAIRS`` rows.
    """
    yv, xf = _align(y, x)
    n = len(yv)
    out = pd.DataFrame(np.nan, index=yv.index, columns=["alpha", "beta", "spread", "spread_std", "zscore"])
    if n < warmup + MIN_PAIRS or _degenerate(yv.iloc[:warmup], xf.iloc[:warmup]):
        logger.warning("kalman hedge: %d common row(s) or a degenerate warm-up; NaN result", n)
        return out
    yd = yv.to_numpy() - yv.iloc[:warmup].mean()
    xd = xf.iloc[:, 0].to_numpy() - xf.iloc[:warmup, 0].mean()
    design = np.column_stack([np.ones(warmup), xd[:warmup]])
    state, *_ = np.linalg.lstsq(design, yd[:warmup], rcond=None)
    resid = yd[:warmup] - design @ state
    obs_var = float(resid @ resid) / (warmup - 2)
    cov = obs_var * np.linalg.inv(design.T @ design)
    noise = delta / (1.0 - delta) * np.eye(2)
    values = np.full((n, 5), np.nan)
    for t in range(warmup, n):
        cov += noise
        h = np.array([1.0, xd[t]])
        err = yd[t] - h @ state
        var = float(h @ cov @ h) + obs_var
        values[t] = (state[0], state[1], err, math.sqrt(var), err / math.sqrt(var))
        gain = cov @ h / var
        state += gain * err
        cov -= np.outer(gain, h) @ cov
    out.loc[:, :] = values
    return out


@dataclass(frozen=True)
class JohansenResult:
    """Johansen's reduced-rank test of a system of levels.

    Attributes:
        trace: Trace statistic for ranks ``0..n-1`` (null: rank <= r).
        max_eig: Maximum-eigenvalue statistic for ranks ``0..n-1`` (null: rank = r).
        crit_trace: Asymptotic trace critical values, one row per rank, columns 90 %, 95 %, 99 %.
        crit_max: Asymptotic maximum-eigenvalue critical values, same layout.
        pvalue_trace: Bootstrap p-value of each trace statistic (NaN without a bootstrap).
        rank: Rank chosen at ``level`` (by the bootstrap p-values when there are some).
        rank_asymptotic: Rank chosen by the asymptotic trace critical values.
        eigenvalues: Squared canonical correlations, largest first.
        beta: Cointegrating vectors, one column each, normalised to 1 on the first series.
        alpha: Loadings (adjustment speeds) of each vector.
        k_ar_diff: Lagged differences in the VECM.
        det_order: Deterministic terms: -1 none, 0 constant, 1 linear trend.
        nobs: Observations in the reduced-rank regression.
        bootstrap: Bootstrap replications run.
        seed: Seed of the bootstrap.
    """

    trace: np.ndarray
    max_eig: np.ndarray
    crit_trace: np.ndarray
    crit_max: np.ndarray
    pvalue_trace: np.ndarray
    rank: int | None
    rank_asymptotic: int | None
    eigenvalues: np.ndarray
    beta: pd.DataFrame
    alpha: pd.DataFrame
    k_ar_diff: int
    det_order: int
    nobs: int
    bootstrap: int
    seed: int


def _detrend(y: np.ndarray, order: int) -> np.ndarray:
    if order == -1 or y.shape[1] == 0:
        return y
    vander = np.vander(np.linspace(-1.0, 1.0, len(y)), order + 1)
    return y - vander @ np.linalg.lstsq(vander, y, rcond=None)[0]


def _resid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return y if x.size == 0 else y - x @ (np.linalg.pinv(x) @ y)


def _moments(levels: np.ndarray, det_order: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """``S00, Sk0, Skk`` and the rows of the reduced-rank regression (statsmodels' ``coint_johansen`` steps)."""
    f = 0 if det_order > -1 else det_order
    endog = _detrend(levels, det_order)
    dx = np.diff(endog, axis=0)
    z = np.hstack([dx[k - i : len(dx) - i] for i in range(1, k + 1)]) if k else np.empty((len(dx), 0))
    z = _detrend(z, f)
    r0t = _resid(_detrend(dx[k:], f), z)
    rkt = _resid(_detrend(endog[k : len(endog) - 1], f), z)  # the previous row's level
    t = rkt.shape[0]
    return r0t.T @ r0t / t, rkt.T @ r0t / t, rkt.T @ rkt / t, t


def _eigen(s00: np.ndarray, sk0: np.ndarray, skk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (descending) and Skk-orthonormal vectors of ``Skk^-1 Sk0 S00^-1 S0k``, by a symmetric problem."""
    chol = np.linalg.cholesky(skk)
    inner = np.linalg.solve(chol, sk0 @ np.linalg.solve(s00, sk0.T))
    sym = np.linalg.solve(chol, inner.T).T
    values, vectors = np.linalg.eigh((sym + sym.T) / 2)
    order = np.argsort(values)[::-1]
    return np.clip(values[order], 0.0, 1.0 - 1e-15), np.linalg.solve(chol.T, vectors[:, order])


def _statistics(eigenvalues: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray]:
    logs = np.log1p(-eigenvalues)
    return -t * np.cumsum(logs[::-1])[::-1], -t * logs


def _rank(stats: np.ndarray, critical: np.ndarray) -> int:
    """First rank whose statistic does not exceed its critical value (all ranks rejected: full rank)."""
    for r, (stat, crit) in enumerate(zip(stats, critical, strict=True)):
        if not stat > crit:
            return r
    return len(stats)


def _nan_johansen(cols: list[str], det_order: int, k: int, t: int, seed: int) -> JohansenResult:
    n = len(cols)
    nan = np.full(n, np.nan)
    names = [f"ci{i + 1}" for i in range(n)]
    frame = pd.DataFrame(np.nan, index=cols, columns=names)
    crit = np.full((n, 3), np.nan)
    return JohansenResult(nan, nan.copy(), crit, crit.copy(), nan.copy(), None, None, nan.copy(), frame, frame.copy(),
                          k, det_order, t, 0, seed)  # fmt: skip


def johansen(
    levels: pd.DataFrame,
    det_order: int = 0,
    k_ar_diff: int | None = None,
    bootstrap: int = 399,
    seed: int = 0,
    level: float = 0.05,
    device: str | None = None,
) -> JohansenResult:
    """Johansen's trace and maximum-eigenvalue tests and the cointegrating vectors of 2 to 12 level series.

    The statistics equal statsmodels' ``coint_johansen`` (same detrending on ``linspace(-1, 1)``, same lagged
    differences); the eigenproblem is solved in its symmetric form through a Cholesky factor of ``Skk``, which gives
    real eigenvalues and no complex warning. Critical values are Osterwald-Lenum's (statsmodels' tables). The level
    regressor is the previous row's level, as in Johansen (1991). statsmodels uses the level ``k_ar_diff`` rows back:
    the same statistics when ``k_ar_diff >= 1`` (the lagged differences in between are partialled out), but the
    current row when ``k_ar_diff = 0``, which is not the VECM.

    The p-values come from the wild bootstrap of Cavaliere, Rahbek and Taylor (2012), which keeps its size in small
    samples and under heteroskedasticity: for each rank r in turn, the VECM restricted to rank r is fitted,
    ``bootstrap`` samples are rebuilt recursively from its residuals times Rademacher signs (seeded by ``seed + r``),
    and the p-value is the share of bootstrap trace statistics at least as large as the observed one. The rank is the
    first r whose p-value exceeds ``level``; later p-values stay NaN. All replicates are simulated and tested at once
    on the device.

    Args:
        levels: One level series per column (log prices or spread values); rows with a missing value are dropped.
        det_order: -1 no deterministic terms, 0 a constant (default), 1 a linear trend.
        k_ar_diff: Lagged differences; None picks the VAR order in levels by BIC (up to 10) minus one.
        bootstrap: Bootstrap replications for the p-values (0: none).
        seed: Seed of the bootstrap.
        level: Test level for the rank (0.10, 0.05 or 0.01 for the asymptotic rank).
        device: Device of the bootstrap: ``"cpu"``, ``"gpu"``, ``"auto"``; None = ``"auto"`` if
            :data:`JOHANSEN_GPU_PAYS` else ``"cpu"``. The draws come from the CPU generator, so the p-values do not
            depend on the device.

    Returns:
        The result; NaN statistics with too few rows or collinear series (logged).

    Raises:
        ConfigError: Fewer than 2 or more than 12 series, an unknown ``det_order`` or ``level``, a negative
            ``bootstrap``, ``seed`` or ``k_ar_diff``.
    """
    if not 2 <= len(levels.columns) <= JOHANSEN_MAX_SERIES:
        raise ConfigError(f"johansen needs 2..{JOHANSEN_MAX_SERIES} series, got {len(levels.columns)}")
    if det_order not in {-1, 0, 1}:
        raise ConfigError(f"det_order must be -1, 0 or 1, got {det_order}")
    if bootstrap < 0:
        raise ConfigError(f"bootstrap must be >= 0, got {bootstrap}")
    if seed < 0:
        raise ConfigError(f"seed must be >= 0, got {seed}")
    if k_ar_diff is not None and k_ar_diff < 0:
        raise ConfigError(f"k_ar_diff must be >= 0, got {k_ar_diff}")
    if level not in _LEVELS:
        raise ConfigError(f"level must be one of {sorted(_LEVELS)}, got {level}")
    res = _johansen_fit(levels, det_order, k_ar_diff, bootstrap, seed, level, device)
    if res.rank is not None and not res.bootstrap:
        logger.warning(
            "johansen: rank %d from the asymptotic critical values, which reject a true rank too often (also in long "
            "samples when the levels have no drift, and far more with det_order=1); use the bootstrap p-values",
            res.rank,
        )
    return res


def _johansen_fit(
    levels: pd.DataFrame,
    det_order: int = 0,
    k_ar_diff: int | None = None,
    bootstrap: int = 399,
    seed: int = 0,
    level: float = 0.05,
    device: str | None = None,
) -> JohansenResult:
    """:func:`johansen` without the warning on an asymptotic rank (for callers that use only the vectors)."""
    cols = [str(c) for c in levels.columns]
    tables = _module("statsmodels.tsa.coint_tables")
    data = levels.astype(float)
    data = data[np.isfinite(data.to_numpy()).all(axis=1)].to_numpy()
    n, m = data.shape
    if n < 2 * MIN_PAIRS:
        logger.warning("johansen: %d complete row(s); NaN result", n)
        return _nan_johansen(cols, det_order, k_ar_diff or 0, n, seed)
    k = k_ar_diff if k_ar_diff is not None else var_order(data, max(1, min(10, n // (10 * m)))) - 1
    if n - k - 1 <= m * (k + 1) + 1:  # before any moment: too few rows for the lags is a NaN, never an error
        logger.warning("johansen: %d row(s) too few for %d series and %d lag(s); NaN result", n, m, k)
        return _nan_johansen(cols, det_order, k, max(n - k - 1, 0), seed)
    s00, sk0, skk, t = _moments(data, det_order, k)
    if np.linalg.cond(skk) > 1e12 or np.linalg.cond(s00) > 1e12:
        logger.warning("johansen: collinear series (%d row(s), %d series, %d lag(s)); NaN result", t, m, k)
        return _nan_johansen(cols, det_order, k, t, seed)
    eigenvalues, vectors = _eigen(s00, sk0, skk)
    trace, max_eig = _statistics(eigenvalues, t)
    pvalues = np.full(m, np.nan)
    rank = None
    crit_trace = np.array([tables.c_sjt(m - i, det_order) for i in range(m)], dtype=float)
    crit_max = np.array([tables.c_sja(m - i, det_order) for i in range(m)], dtype=float)
    rank_asymptotic = _rank(trace, crit_trace[:, _LEVELS[level]])
    if bootstrap:
        xp = array_module(resolve_device(device, gpu_pays=JOHANSEN_GPU_PAYS))
        pvalues, rank = _bootstrap_rank(_detrend(data, det_order), vectors, trace, det_order, k, bootstrap, seed,
                                        level, xp)  # fmt: skip
    beta = vectors / vectors[0]
    alpha = sk0.T @ beta @ np.linalg.inv(beta.T @ skk @ beta)
    names = [f"ci{i + 1}" for i in range(m)]
    return JohansenResult(
        trace, max_eig, crit_trace, crit_max, pvalues, rank_asymptotic if rank is None else rank, rank_asymptotic,
        eigenvalues, pd.DataFrame(beta, index=cols, columns=names), pd.DataFrame(alpha, index=cols, columns=names), k,
        det_order, t, bootstrap if np.isfinite(pvalues[0]) else 0, seed,
    )  # fmt: skip


def _bootstrap_rank(
    endog: np.ndarray,
    vectors: np.ndarray,
    trace: np.ndarray,
    det_order: int,
    k: int,
    draws: int,
    seed: int,
    level: float,
    xp: Any,
) -> tuple[np.ndarray, int | None]:
    """Bootstrap p-values of rank 0, 1, ... in turn and the first rank not rejected (None if the bootstrap failed)."""
    m = len(trace)
    pvalues = np.full(m, np.nan)
    for r in range(m):
        try:
            stars = _bootstrap_trace(endog, vectors[:, :r], det_order, k, r, draws, seed + r, xp)
        except np.linalg.LinAlgError as exc:
            stars, problem = np.empty(0), str(exc)
        else:
            problem = "no usable replicate"
        usable = stars[np.isfinite(stars)]
        if not len(usable):
            logger.warning("johansen: bootstrap of rank %d failed (%s); asymptotic rank kept", r, problem)
            return np.full(m, np.nan), None
        if len(usable) < len(stars):  # a non-positive-definite replicate is dropped, on any device
            logger.warning(
                "johansen: %d bootstrap replicate(s) of rank %d could not be estimated; p-value from the other %d",
                len(stars) - len(usable), r, len(usable),
            )  # fmt: skip
        pvalues[r] = (1 + int(np.sum(usable >= trace[r] - 1e-12 * abs(trace[r])))) / (len(usable) + 1)
        if pvalues[r] > level:
            return pvalues, r
    return pvalues, m


def _lagged_diffs(dx: Any, k: int, xp: Any) -> Any:
    """``(..., T, m k)``: the differences 1..k rows back, aligned with ``dx[..., k:, :]``."""
    n = dx.shape[-2]
    if not k:
        return xp.zeros((*dx.shape[:-2], n, 0))
    return xp.concatenate([dx[..., k - i : n - i, :] for i in range(1, k + 1)], axis=-1)


def _restricted_vecm(endog: np.ndarray, beta: np.ndarray, det_order: int, k: int) -> tuple[np.ndarray, ...]:
    """OLS fit of the VECM of rank ``beta.shape[1]``: drift, ``Pi = alpha beta'``, ``Gamma`` and residuals."""
    dx = np.diff(endog, axis=0)
    level = endog[k : len(endog) - 1]
    regressors = [level @ beta, _lagged_diffs(dx, k, np)]
    if det_order > -1:
        regressors.insert(0, np.ones((len(level), 1)))
    design = np.hstack(regressors)
    target = dx[k:]
    coef = np.linalg.lstsq(design, target, rcond=None)[0] if design.shape[1] else np.zeros((0, target.shape[1]))
    resid = target - design @ coef
    c = 1 if det_order > -1 else 0
    r = beta.shape[1]
    drift = coef[0] if c else np.zeros(target.shape[1])
    pi = (beta @ coef[c : c + r]).T  # (m, m): dx gets Pi @ level
    gamma = coef[c + r :]  # (m k, m)
    return drift, pi, gamma, resid


def _simulate(endog: np.ndarray, fit: tuple[np.ndarray, ...], k: int, signs: Any, xp: Any) -> Any:
    """Bootstrap samples ``(B, n, m)`` rebuilt recursively from the fitted VECM and the signed residuals."""
    drift, pi, gamma, resid = (xp.asarray(a) for a in fit)
    n, m = endog.shape
    b = signs.shape[0]
    shocks = signs[:, :, None] * resid[None, :, :]  # (B, T, m)
    out = xp.zeros((b, n, m))
    out[:, : k + 1] = xp.asarray(endog[: k + 1])
    for s in range(k + 1, n):
        step = drift + out[:, s - 1] @ pi.T + shocks[:, s - k - 1]
        if k:
            step += xp.concatenate([out[:, s - i] - out[:, s - i - 1] for i in range(1, k + 1)], axis=-1) @ gamma
        out[:, s] = out[:, s - 1] + step
    return out


def _partial(y: Any, z: Any, xp: Any) -> Any:
    if z.shape[-1] == 0:
        return y
    zt = xp.swapaxes(z, -1, -2)
    return y - z @ xp.linalg.solve(zt @ z, zt @ y)


def _replicate_bytes(n: int, m: int, k: int) -> int:
    """Upper bound of the float64 working memory of one bootstrap replicate (simulated path, lagged differences)."""
    return 8 * n * m * (12 + 3 * k)


def _chunk_trace(sample: Any, det_order: int, k: int, r: int, t: int, xp: Any) -> Any:
    """Trace statistics of rank ``r`` for a batch of simulated level paths ``(B, n, m)``."""
    n = sample.shape[1]
    paths = sample
    if det_order > -1:  # project out 1, t, ... on linspace(-1, 1) with an (n, d+1) basis, not an n x n matrix
        vander = np.vander(np.linspace(-1.0, 1.0, n), det_order + 1)
        basis, pinv = xp.asarray(vander), xp.asarray(np.linalg.pinv(vander))
        paths = sample - basis @ (pinv @ sample)  # a new array: a failed batch is retried from the raw paths
    dx = paths[:, 1:] - paths[:, :-1]
    z = _lagged_diffs(dx, k, xp)
    level = paths[:, k : n - 1]
    dx = dx[:, k:]
    if det_order > -1:
        z, level, dx = (a - a.mean(axis=1, keepdims=True) for a in (z, level, dx))
    r0, rk = _partial(dx, z, xp), _partial(level, z, xp)
    r0t, rkt = xp.swapaxes(r0, -1, -2), xp.swapaxes(rk, -1, -2)
    s00, sk0, skk = r0t @ r0 / t, rkt @ r0 / t, rkt @ rk / t
    chol = xp.linalg.cholesky(skk)
    inner = xp.linalg.solve(chol, sk0 @ xp.linalg.solve(s00, xp.swapaxes(sk0, -1, -2)))
    sym = xp.swapaxes(xp.linalg.solve(chol, xp.swapaxes(inner, -1, -2)), -1, -2)
    values = xp.linalg.eigvalsh((sym + xp.swapaxes(sym, -1, -2)) / 2)  # ascending
    values = xp.clip(values, 0.0, 1.0 - 1e-15)
    m = values.shape[-1]
    return to_numpy(-t * xp.sum(xp.log1p(-values[:, : m - r]), axis=-1))


def _bootstrap_trace(
    endog: np.ndarray, beta: np.ndarray, det_order: int, k: int, r: int, draws: int, seed: int, xp: Any
) -> np.ndarray:
    """Bootstrap trace statistics of rank ``r``; NaN for a replicate whose moment matrix is not positive definite.

    The Rademacher signs of every replicate are drawn up front (packed bits), so the replicates can be processed in
    chunks under :data:`JOHANSEN_MAX_BYTES` with results that do not depend on the chunk size or the device.
    """
    fit = _restricted_vecm(endog, beta, det_order, k)
    t = fit[3].shape[0]
    n, m = endog.shape
    bits = np.random.default_rng(seed).integers(0, 256, size=(draws, (t + 7) // 8), dtype=np.uint8)
    size = max(1, JOHANSEN_MAX_BYTES // _replicate_bytes(n, m, k))
    out = np.empty(draws)
    for a in range(0, draws, size):
        signs = np.unpackbits(bits[a : a + size], axis=1, count=t).astype(float) * 2.0 - 1.0
        sample = _simulate(endog, fit, k, xp.asarray(signs), xp)
        try:
            out[a : a + len(signs)] = _chunk_trace(sample, det_order, k, r, t, xp)
        except np.linalg.LinAlgError:  # NumPy refuses the whole batch: redo it one replicate at a time
            for i in range(len(signs)):
                try:
                    out[a + i] = _chunk_trace(sample[i : i + 1], det_order, k, r, t, xp)[0]
                except np.linalg.LinAlgError:
                    out[a + i] = np.nan
    return out


def _johansen_hedge(yv: pd.Series, xf: pd.DataFrame, trend: str) -> Fit:
    det_order = {"n": -1, "c": 0, "ct": 1}[trend]
    res = _johansen_fit(pd.concat([yv.rename("__y__"), xf], axis=1), det_order, None, 0, 0, 0.05, None)
    if not np.isfinite(res.eigenvalues).all():
        raise ValueError("the Johansen system could not be estimated")
    beta = -res.beta.iloc[1:, 0].rename(None)
    beta.index = list(xf.columns)
    rest = (yv - xf @ beta).to_numpy()
    terms = _deterministic(xf.index, trend).to_numpy()
    coef = np.linalg.lstsq(terms, rest, rcond=None)[0] if terms.shape[1] else np.zeros(0)
    alpha = float(coef[0]) if trend != "n" else 0.0
    slope = float(coef[1]) if trend == "ct" else 0.0
    return beta, alpha, slope, pd.Series(np.nan, index=list(xf.columns), dtype=float)

"""Cointegration: efficient hedge ratios, Phillips-Ouliaris, a Kalman hedge, Johansen (``stats`` extra).

Hedge ratios of ``y`` on ``x`` (one or more regressors) by OLS (Newey-West standard errors), dynamic OLS (Stock and
Watson; leads and lags by BIC, kernel covariance), fully modified OLS (Phillips and Hansen) or canonical cointegrating
regression (Park), the last three from ``arch``. The spread is ``y - alpha - x @ beta``; its half-life and standard
deviation measure how fast and how far it reverts.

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

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError, DependencyError
from commodities_quant.stats import MIN_PAIRS, half_life

logger = logging.getLogger(__name__)

#: Hedge-ratio estimators.
HEDGE_METHODS = ("ols", "dols", "fmols", "ccr")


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
        alpha: Intercept.
        se: Standard error per regressor.
        spread: ``y - alpha - x @ beta`` on the common dates.
        half_life: Mean-reversion half-life of the spread (rows).
        sigma_eq: Standard deviation of the spread.
        n: Common observations.
    """

    method: str
    beta: pd.Series
    alpha: float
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
    return HedgeResult(method, nan, math.nan, nan.copy(), pd.Series(dtype=float, name="spread"), math.nan, math.nan, n)


def _ols(yv: pd.Series, xf: pd.DataFrame) -> tuple[pd.Series, float, pd.Series]:
    lm = _module("statsmodels.regression.linear_model")
    design = pd.concat([pd.Series(1.0, index=xf.index, name="const"), xf], axis=1)
    maxlags = int(4 * (len(yv) / 100) ** (2 / 9))
    fit = lm.OLS(yv, design).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return fit.params[xf.columns], float(fit.params["const"]), fit.bse[xf.columns]


def _arch_fit(method: str, yv: pd.Series, xf: pd.DataFrame, trend: str) -> tuple[pd.Series, float, pd.Series]:
    mod = _module("arch.unitroot.cointegration")
    if method == "dols":
        fit = mod.DynamicOLS(yv, xf, trend=trend, method="bic").fit(cov_type="kernel")
    elif method == "fmols":
        fit = mod.FullyModifiedOLS(yv, xf, trend=trend).fit()
    else:
        fit = mod.CanonicalCointegratingReg(yv, xf, trend=trend).fit()
    alpha = float(fit.params["const"]) if "const" in fit.params.index else 0.0
    return fit.params[xf.columns], alpha, fit.std_errors[xf.columns]


def _hedge_from(
    method: str, yv: pd.Series, xf: pd.DataFrame, beta: pd.Series, alpha: float, se: pd.Series
) -> HedgeResult:
    beta, se = beta.astype(float), se.astype(float)
    spread = (yv - alpha - xf @ beta).rename("spread")
    return HedgeResult(
        method, beta, alpha, se, spread, float(half_life(spread, device="cpu")), float(spread.std()), len(yv)
    )


def hedge_ratio(y: pd.Series, x: pd.Series | pd.DataFrame, method: str = "dols", trend: str = "c") -> HedgeResult:
    """Hedge ratio of ``y`` on ``x`` and the spread it implies.

    Args:
        y: Levels of the series hedged.
        x: Levels of the hedge (a Series or one column per regressor); aligned on common dates.
        method: ``ols``, ``dols`` (default), ``fmols`` or ``ccr``.
        trend: ``c`` (default), ``ct`` or ``n`` (no intercept: only for series with a true zero). The spread removes
            the intercept, not a trend.

    Returns:
        The result; NaN with fewer than ``2 * MIN_PAIRS`` common rows, a constant series or an exact linear relation
        (logged).

    Raises:
        ConfigError: An unknown method.
    """
    if method not in HEDGE_METHODS:
        raise ConfigError(f"unknown hedge method {method!r}; expected one of {', '.join(HEDGE_METHODS)}")
    yv, xf = _align(y, x)
    problem = _degenerate(yv, xf)
    if problem:
        logger.warning("hedge ratio: %s; NaN result", problem)
        return _nan_hedge(method, xf, len(yv))
    try:
        if method == "ols":
            beta, alpha, se = _ols(yv, xf)
        else:
            beta, alpha, se = _arch_fit(method, yv, xf, trend)
    except (ValueError, np.linalg.LinAlgError) as exc:
        logger.warning("hedge ratio: %s failed (%s); NaN result", method, exc)
        return _nan_hedge(method, xf, len(yv))
    return _hedge_from(method, yv, xf, beta, alpha, se)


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

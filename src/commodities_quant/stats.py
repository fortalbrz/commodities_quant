"""Mean-reversion statistics: half-life (vectorised on ``xp``), ADF and Engle-Granger (``stats`` extra).

``half_life`` needs only NumPy/CuPy: an OLS of ``dx_t = a + b x_{t-1}`` per column, over the pairs of consecutive
finite values, gives ``half_life = -ln 2 / ln(1 + b)``. Many series (columns) are estimated in one pass on the device
chosen by :func:`commodities_quant.array_module`. ADF and Engle-Granger p-values need MacKinnon's tables, so they use
statsmodels, imported lazily; without it they raise :class:`DependencyError`.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.backend import array_module, to_numpy
from commodities_quant.errors import DependencyError

#: Fewer usable pairs than this give a NaN half-life.
MIN_PAIRS = 10


def _stattools() -> ModuleType:
    try:
        return importlib.import_module("statsmodels.tsa.stattools")
    except ImportError as exc:
        raise DependencyError("ADF and Engle-Granger need statsmodels: pip install 'commodities-quant[stats]'") from exc


def _half_lives(values: np.ndarray, device: str | None) -> np.ndarray:
    xp = array_module(device)
    x = xp.asarray(values, dtype=xp.float64)
    prev, cur = x[:-1], x[1:]
    mask = xp.isfinite(prev) & xp.isfinite(cur)
    z = xp.where(mask, prev, 0.0)
    y = xp.where(mask, cur - prev, 0.0)
    n = mask.sum(axis=0).astype(xp.float64)
    sz, sy = z.sum(axis=0), y.sum(axis=0)
    szz, szy = (z * z).sum(axis=0), (z * y).sum(axis=0)
    denom = n * szz - sz * sz
    scale = xp.maximum(xp.abs(n * szz), 1e-300)
    ok = (n >= MIN_PAIRS) & (xp.abs(denom) > 1e-12 * scale)
    b = xp.where(ok, (n * szy - sz * sy) / xp.where(ok, denom, 1.0), xp.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        hl = xp.where(b >= 0, xp.inf, -math.log(2) / xp.log1p(b))
        hl = xp.where((b <= -1) | xp.isnan(b), xp.nan, hl)
    return to_numpy(hl)


def half_life(x: pd.Series | pd.DataFrame | np.ndarray, device: str | None = None) -> Any:
    """Mean-reversion half-life (in rows) of each series.

    Args:
        x: A Series or 1-D array (one series) or a DataFrame / 2-D array (one series per column). NaN breaks only
            the pairs it belongs to.
        device: ``"cpu"``, ``"gpu"`` or ``"auto"`` (see :func:`commodities_quant.array_module`).

    Returns:
        ``float`` for one series, a Series indexed by column for a DataFrame, an array for a 2-D array. ``inf`` when
        the series does not revert (``b >= 0``); NaN with fewer than :data:`MIN_PAIRS` pairs, a constant series or an
        overshooting fit (``b <= -1``).
    """
    values = x.to_numpy(dtype=float) if isinstance(x, (pd.Series, pd.DataFrame)) else np.asarray(x, dtype=float)
    one = values.ndim == 1
    out = _half_lives(values.reshape(-1, 1) if one else values, device)
    if one:
        return float(out[0])
    if isinstance(x, pd.DataFrame):
        return pd.Series(out, index=x.columns, name="half_life")
    return out


@dataclass(frozen=True)
class AdfResult:
    """Augmented Dickey-Fuller test (null: unit root).

    Attributes:
        stat: Test statistic.
        pvalue: MacKinnon p-value.
        lags: Lags used.
        nobs: Observations used.
        critical: Critical values at ``"1%"``, ``"5%"``, ``"10%"``.
    """

    stat: float
    pvalue: float
    lags: int
    nobs: int
    critical: dict[str, float]


@dataclass(frozen=True)
class CointResult:
    """Engle-Granger cointegration test of ``y`` on ``x`` (null: no cointegration).

    Attributes:
        stat: Test statistic on the residual.
        pvalue: MacKinnon p-value.
        critical: Critical values at ``"1%"``, ``"5%"``, ``"10%"``.
        beta: Hedge ratio (OLS slope of ``y`` on ``x``).
        alpha: OLS intercept.
        residual: ``y - alpha - beta * x`` on the common index.
        half_life: :func:`half_life` of the residual.
    """

    stat: float
    pvalue: float
    critical: dict[str, float]
    beta: float
    alpha: float
    residual: pd.Series
    half_life: float


def adf(x: pd.Series, regression: str = "c", autolag: str | None = "AIC") -> AdfResult:
    """Augmented Dickey-Fuller test of a series (NaNs dropped).

    Args:
        x: The series.
        regression: ``"c"``, ``"ct"``, ``"ctt"`` or ``"n"`` (statsmodels).
        autolag: ``"AIC"``, ``"BIC"``, ``"t-stat"`` or None.

    Returns:
        The test result.
    """
    res = _stattools().adfuller(
        pd.Series(x).dropna().to_numpy(dtype=float), regression=regression, autolag=autolag, result_object=True
    )
    critical = {k: float(v) for k, v in res.critical_values.items()}
    return AdfResult(float(res.statistic), float(res.pvalue), int(res.lags), int(res.nobs), critical)


def engle_granger(y: pd.Series, x: pd.Series, trend: str = "c") -> CointResult:
    """Engle-Granger two-step cointegration test, hedge ratio and residual (rows with a NaN dropped).

    Args:
        y: Dependent series.
        x: Regressor series (aligned on the index).
        trend: ``"c"``, ``"ct"``, ``"ctt"`` or ``"n"`` (statsmodels ``coint``).

    Returns:
        The test result.
    """
    stattools = _stattools()
    both = pd.concat([pd.Series(y), pd.Series(x)], axis=1, keys=["y", "x"]).dropna()
    yv, xv = both["y"].to_numpy(dtype=float), both["x"].to_numpy(dtype=float)
    beta, alpha = np.polyfit(xv, yv, 1)
    stat, pvalue, crit = stattools.coint(yv, xv, trend=trend)[:3]
    critical = dict(zip(("1%", "5%", "10%"), (float(c) for c in crit), strict=True))
    residual = pd.Series(yv - alpha - beta * xv, index=both.index, name="residual")
    return CointResult(
        float(stat), float(pvalue), critical, float(beta), float(alpha), residual, half_life(residual, device="cpu")
    )

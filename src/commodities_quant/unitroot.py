"""Unit-root tests and a confirmatory verdict (``stats`` extra: the ``arch`` package, imported lazily).

``unit_root`` runs ADF and DF-GLS (Elliott, Rothenberg and Stock) with lags chosen by Ng and Perron's MAIC,
Phillips-Perron, KPSS (null: stationary) and Zivot-Andrews (one structural break, null: unit root). p-values come from
``arch``'s published response surfaces. ``verdict`` combines them as confirmatory analysis: ``stationary`` when ADF
or DF-GLS rejects a unit root and KPSS does not reject stationarity, ``unit root`` when neither rejects and KPSS does,
``inconclusive`` otherwise.
"""

from __future__ import annotations

import importlib
import logging
import math
from collections.abc import Sequence
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError, DependencyError
from commodities_quant.stats import MIN_PAIRS

logger = logging.getLogger(__name__)

#: Tests run by default, in this order.
TESTS = ("adf", "dfgls", "pp", "kpss", "za")
#: Deterministic terms accepted: a constant, or a constant and a trend.
TRENDS = ("c", "ct")
COLUMNS = ["stat", "pvalue", "lags", "nobs", "crit_1", "crit_5", "crit_10", "null", "reject_5"]


def _arch() -> ModuleType:
    try:
        return importlib.import_module("arch.unitroot")
    except ImportError as exc:
        raise DependencyError("unit-root tests need arch: pip install 'commodities-quant[stats]'") from exc


def _build(mod: ModuleType, name: str, values: np.ndarray, trend: str, method: str, max_lags: int | None) -> Any:
    if name == "adf":
        return mod.ADF(values, trend=trend, method=method, max_lags=max_lags)
    if name == "dfgls":
        return mod.DFGLS(values, trend=trend, method=method, max_lags=max_lags)
    if name == "pp":
        return mod.PhillipsPerron(values, trend=trend)
    if name == "kpss":
        return mod.KPSS(values, trend=trend)
    return mod.ZivotAndrews(values, trend=trend, method=method, max_lags=max_lags)


def _row(name: str, res: Any | None) -> dict[str, Any]:
    null = "stationary" if name == "kpss" else "unit root"
    if res is None:
        nan = math.nan
        return dict(zip(COLUMNS, [nan, nan, nan, nan, nan, nan, nan, null, False], strict=True))
    crit = {k: float(v) for k, v in res.critical_values.items()}
    pvalue = float(res.pvalue)
    return {
        "stat": float(res.stat), "pvalue": pvalue, "lags": int(res.lags), "nobs": int(res.nobs),
        "crit_1": crit["1%"], "crit_5": crit["5%"], "crit_10": crit["10%"], "null": null, "reject_5": pvalue < 0.05,
    }  # fmt: skip


def unit_root(
    x: pd.Series,
    tests: Sequence[str] = TESTS,
    trend: str = "c",
    method: str = "maic",
    max_lags: int | None = None,
) -> pd.DataFrame:
    """Run unit-root tests on a series (non-finite values dropped).

    Args:
        x: The series (levels, or returns to check them).
        tests: Any of ``adf``, ``dfgls``, ``pp``, ``kpss``, ``za``.
        trend: ``c`` (constant) or ``ct`` (constant and trend).
        method: Lag selection for ADF, DF-GLS and Zivot-Andrews: ``maic`` (Ng-Perron), ``aic``, ``bic``, ``t-stat``.
        max_lags: Largest lag tried (default: arch's Schwert rule).

    Returns:
        One row per test: ``stat, pvalue, lags, nobs, crit_1, crit_5, crit_10, null, reject_5``. A test that cannot
        run (too few values, a constant series) gives a NaN row (logged).

    Raises:
        ConfigError: An unknown test or trend.
    """
    unknown = [t for t in tests if t not in TESTS]
    if unknown:
        raise ConfigError(f"unknown unit-root test(s) {unknown}; expected some of {', '.join(TESTS)}")
    if trend not in TRENDS:
        raise ConfigError(f"trend must be one of {', '.join(TRENDS)}, got {trend!r}")
    mod = _arch()
    values = pd.Series(x, dtype=float).to_numpy()
    values = values[np.isfinite(values)]
    usable = values.size >= 2 * MIN_PAIRS and np.ptp(values) > 0
    if not usable:
        logger.warning("unit root: %d finite value(s) or a constant series; NaN results", values.size)
    rows = {}
    for name in tests:
        res = None
        if usable:
            try:
                res = _build(mod, name, values, trend, method, max_lags)
                _ = res.stat  # the tests compute lazily
            except (ValueError, RuntimeError, IndexError, ZeroDivisionError, np.linalg.LinAlgError) as exc:
                logger.warning("unit root: %s could not run (%s); NaN result", name, exc)
                res = None
        rows[name] = _row(name, res)
    return pd.DataFrame.from_dict(rows, orient="index")[COLUMNS]


def verdict(table: pd.DataFrame) -> str:
    """Confirmatory reading of :func:`unit_root`'s table.

    Args:
        table: Rows ``adf`` and/or ``dfgls`` and ``kpss`` with a ``reject_5`` column (and ``pvalue``).

    Returns:
        ``stationary`` (ADF or DF-GLS rejects, KPSS does not), ``unit root`` (neither rejects, KPSS does) or
        ``inconclusive`` (anything else, a missing KPSS or a test that could not run).
    """
    tests = [t for t in ("adf", "dfgls") if t in table.index]
    if "kpss" not in table.index or not tests:
        return "inconclusive"
    if "pvalue" in table.columns and not np.isfinite(table.loc[[*tests, "kpss"], "pvalue"].astype(float)).all():
        return "inconclusive"
    unit_rejected = any(bool(table.loc[t, "reject_5"]) for t in tests)
    stationarity_rejected = bool(table.loc["kpss", "reject_5"])
    if unit_rejected and not stationarity_rejected:
        return "stationary"
    if not unit_rejected and stationarity_rejected:
        return "unit root"
    return "inconclusive"

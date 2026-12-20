"""Lead-lag between series: prewhitened cross-correlation, the lead-lag matrix, Hayashi-Yoshida and Granger.

Sign convention everywhere: **a positive lag k means x leads y by k rows**, ``corr(x[t-k], y[t])``. Lead-lag runs on
returns, never on levels (integrated levels correlate at every lag). Lags count rows of the common dates; with gaps in
the data a row is not a calendar session.

Prewhitening follows Haugh (1976): each series gets its own AR(p) filter (OLS, p by BIC). Each lag of the residuals'
cross-correlation is then judged by the robust statistic ``t_k = Σ a b / sqrt(Σ a² b²)`` (``a = x[t-k]``, ``b = y[t]``;
Dalla, Giraitis and Phillips 2022), N(0, 1) under independence even when the two series share their volatility, as
related commodities do (``r √n`` then rejects several times too often). The best lag is the largest ``|t_k|``, judged by
its Šidák p-value ``1 - (2 Φ(|t|) - 1)^(2L+1)``, so a lag is not significant only because it is the best of many. The
lead-lag ratio (Huth and Abergel 2014) is ``Σ_{k>0} ccf² / Σ_{k<0} ccf²``: above 1, x leads. Granger's F tests use a
heteroskedasticity-robust (White, HC1) covariance for the same reason.

The cross-products of every pair at every lag are one matrix product per lag, on the device chosen by
:func:`commodities_quant.array_module` (``device=None``: the GPU only when :data:`LEADLAG_GPU_PAYS`).
"""

from __future__ import annotations

import importlib
import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.backend import array_module, to_numpy
from commodities_quant.errors import DependencyError
from commodities_quant.stats import MIN_PAIRS

logger = logging.getLogger(__name__)

#: The GPU pays for the lead-lag matrix. 2026-12-20, idle RTX 5060 Ti, 30 x 5000, lag 10: CPU 0.120 s, GPU 0.102 s
#: (x1.2), a tie, so False.
LEADLAG_GPU_PAYS = False
#: Largest AR order tried when prewhitening.
MAX_ORDER = 10


def _device(device: str | None) -> str:
    return device if device is not None else ("auto" if LEADLAG_GPU_PAYS else "cpu")


def _clean(x: Any) -> pd.Series:
    s = pd.Series(x, dtype=float)
    return s[np.isfinite(s.to_numpy())]


def _ar_design(v: np.ndarray, p: int, start: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(v)
    cols = [np.ones(n - start)] + [v[start - i : n - i] for i in range(1, p + 1)]
    return np.column_stack(cols), v[start:]


def _whiten(x: Any, max_order: int = MAX_ORDER) -> tuple[pd.Series, int]:
    s = _clean(x)
    v = s.to_numpy()
    top = min(max_order, max(0, len(v) // 4))
    if len(v) < MIN_PAIRS:
        return s - s.mean() if len(v) else s, 0
    best, order = math.inf, 0
    for p in range(top + 1):  # every order on the same rows, so the BICs compare
        design, target = _ar_design(v, p, top)
        coef = np.linalg.lstsq(design, target, rcond=None)[0]
        s2 = max(float(np.mean((target - design @ coef) ** 2)), 1e-300)
        bic = len(target) * math.log(s2) + (p + 1) * math.log(len(target))
        if bic < best - 1e-12:
            best, order = bic, p
    design, target = _ar_design(v, order, order)
    coef = np.linalg.lstsq(design, target, rcond=None)[0]
    return pd.Series(target - design @ coef, index=s.index[order:], name=s.name), order


def prewhiten(x: pd.Series, max_order: int = MAX_ORDER) -> tuple[pd.Series, int]:
    """AR residuals of a series (OLS with a constant; the order by BIC over ``0..max_order`` on common rows).

    Args:
        x: The series (non-finite values dropped).
        max_order: Largest order tried (capped at a quarter of the rows).

    Returns:
        ``(residuals, order)``; the residuals lose the first ``order`` rows. Fewer than :data:`MIN_PAIRS` values are
        only demeaned (order 0).
    """
    return _whiten(x, max_order)


def sidak_pvalue(r: float, n: int, n_lags: int) -> float:
    """Šidák p-value of the largest absolute correlation among ``n_lags`` independent N(0, 1/n) correlations.

    Args:
        r: The correlation of the best lag.
        n: Observations.
        n_lags: Lags searched (2L+1).

    Returns:
        ``1 - (2 Φ(|r| √n) - 1)^n_lags``, accurate for tiny values; NaN for a NaN ``r``.
    """
    if not math.isfinite(r) or n <= 0:
        return math.nan
    return _sidak_z(abs(r) * math.sqrt(n), n_lags)


def _sidak_z(z: float, n_lags: int) -> float:
    """``1 - (2 Φ(|z|) - 1)^n_lags``: the largest of ``n_lags`` independent N(0, 1) statistics, in absolute value."""
    if not math.isfinite(z):
        return math.nan
    tail2 = math.erfc(abs(z) / math.sqrt(2.0))  # 2 * (1 - Φ(z))
    if tail2 >= 1.0:
        return 1.0
    return -math.expm1(n_lags * math.log1p(-tail2))


@dataclass(frozen=True)
class CcfResult:
    """Cross-correlation of two return series.

    Attributes:
        lags: ``-L..L``.
        ccf: Correlation at each lag (positive lag: x leads).
        band: ``1.96 / sqrt(n)``, the pointwise 95 % band under the null.
        best_lag: Lag of the largest absolute correlation.
        best_corr: That correlation.
        pvalue: Its Šidák p-value over the 2L+1 lags.
        llr: Lead-lag ratio (above 1: x leads).
        n: Common observations used.
    """

    lags: np.ndarray
    ccf: np.ndarray
    band: float
    best_lag: int
    best_corr: float
    pvalue: float
    llr: float
    n: int


@dataclass(frozen=True)
class LeadLagMatrix:
    """Pairwise lead-lag of many series; entry ``[i, j]`` reads "i leads j by ``best_lag`` rows".

    Attributes:
        best_lag: Best lag per pair (NaN on the diagonal and without data).
        best_corr: Its correlation.
        pvalue: Its Šidák p-value.
        llr: Lead-lag ratio of i over j.
        n: Common observations used.
    """

    best_lag: pd.DataFrame
    best_corr: pd.DataFrame
    pvalue: pd.DataFrame
    llr: pd.DataFrame
    n: int


def _cross(
    frame: pd.DataFrame, max_lag: int, device: str | None
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, int]:
    """Cross-correlations and robust t statistics of every pair at every lag.

    ``C[l, i, j] = corr(col_i[t - lag_l], col_j[t])`` and ``Z[l, i, j] = Σ a b / sqrt(Σ a² b²)`` with
    ``a = col_i[t - lag_l]``, ``b = col_j[t]`` (demeaned): N(0, 1) under independence even when the two series share
    their volatility (Dalla, Giraitis and Phillips 2022), where ``r √n`` is not.
    """
    n = len(frame)
    limit = max(n // 4, 1)
    lag = max_lag
    if max_lag > limit and n >= MIN_PAIRS:
        logger.warning("lead-lag: max_lag %d clipped to %d (a quarter of %d rows)", max_lag, limit, n)
        lag = limit
    lags = np.arange(-lag, lag + 1)
    z = frame.to_numpy(dtype=float)
    std = z.std(axis=0) if n else np.zeros(z.shape[1])
    if n < MIN_PAIRS or max_lag < 1 or not np.all(std > 0):
        logger.warning(
            "lead-lag: %d common row(s)%s; NaN result", n, "" if np.all(std > 0) else " or a constant series"
        )
        return lags, None, None, n
    xp = array_module(_device(device))
    zd = xp.asarray((z - z.mean(axis=0)) / std)
    sq = zd * zd

    def both_signs(pos: Any) -> Any:  # lag -k of (i, j) is lag k of (j, i)
        return xp.concatenate([xp.transpose(pos[1:][::-1], (0, 2, 1)), pos])

    prod = both_signs(xp.stack([zd[: n - k].T @ zd[k:] for k in range(lag + 1)]))  # lags -L..L
    squares = both_signs(xp.stack([sq[: n - k].T @ sq[k:] for k in range(lag + 1)]))
    tstat = xp.where(squares > 0, prod / xp.sqrt(xp.where(squares > 0, squares, 1.0)), 0.0)
    return lags, to_numpy(prod / n), to_numpy(tstat), n


def _summary(lags: np.ndarray, ccf: np.ndarray, tstat: np.ndarray) -> tuple[int, float, float, float]:
    """Best lag (largest robust |t|), its correlation, its Šidák p-value and the lead-lag ratio."""
    i = int(np.argmax(np.abs(tstat)))
    lead, lagged = float(np.sum(ccf[lags > 0] ** 2)), float(np.sum(ccf[lags < 0] ** 2))
    llr = lead / lagged if lagged > 0 else (math.inf if lead > 0 else math.nan)
    return int(lags[i]), float(ccf[i]), _sidak_z(float(tstat[i]), len(lags)), llr


def cross_correlation(
    x: pd.Series, y: pd.Series, max_lag: int = 10, prewhiten: bool = True, device: str | None = None
) -> CcfResult:
    """Cross-correlation of two return series on their common dates, with the best lag and its Šidák p-value.

    Args:
        x: Returns of the candidate leader.
        y: Returns of the other series.
        max_lag: Lags ``-max_lag..max_lag`` (capped at a quarter of the common rows, logged).
        prewhiten: Filter each series by its own AR model first (Haugh); needed for the p-value to hold.
        device: ``"cpu"``, ``"gpu"``, ``"auto"``; None = ``"auto"`` if :data:`LEADLAG_GPU_PAYS` else ``"cpu"``.

    Returns:
        The result; NaN correlations with fewer than :data:`MIN_PAIRS` common rows or a constant series (logged).
    """
    xs, ys = (_whiten(x)[0], _whiten(y)[0]) if prewhiten else (_clean(x), _clean(y))
    frame = pd.concat([xs.rename("x"), ys.rename("y")], axis=1, join="inner").dropna()
    lags, cube, tcube, n = _cross(frame, max_lag, device)
    band = 1.96 / math.sqrt(n) if n else math.nan
    if cube is None or tcube is None:
        return CcfResult(lags, np.full(len(lags), np.nan), band, 0, math.nan, math.nan, math.nan, n)
    ccf = cube[:, 0, 1]
    best_lag, best_corr, pvalue, llr = _summary(lags, ccf, tcube[:, 0, 1])
    return CcfResult(lags, ccf, band, best_lag, best_corr, pvalue, llr, n)


def lead_lag_matrix(
    returns: pd.DataFrame, max_lag: int = 10, prewhiten: bool = True, device: str | None = None
) -> LeadLagMatrix:
    """Lead-lag of every pair of columns, from one matrix product per lag (batched on the GPU when it pays).

    Each column is prewhitened by its own AR filter (as :func:`cross_correlation`), then all columns are aligned on
    their common dates; for two columns the result equals :func:`cross_correlation`. A constant column, or one with
    fewer than :data:`MIN_PAIRS` rows, is left out (logged) and gets NaN rows and columns.

    Args:
        returns: One return series per column.
        max_lag: Lags ``-max_lag..max_lag`` (capped at a quarter of the common rows, logged).
        prewhiten: Filter each column by its own AR model first.
        device: As :func:`cross_correlation`.

    Returns:
        The pairwise matrices (NaN without enough common data).
    """
    cols = list(returns.columns)
    parts = [(_whiten(returns[c])[0] if prewhiten else _clean(returns[c])).rename(c) for c in cols]
    usable = [p for p in parts if len(p) >= MIN_PAIRS and np.ptp(p.to_numpy()) > 0]
    dropped = [str(p.name) for p in parts if not any(p is u for u in usable)]
    if dropped:  # one bad column must not empty every pair (non-stop batch)
        logger.warning("lead-lag: column(s) %s constant or shorter than %d rows; NaN rows", dropped, MIN_PAIRS)
    frame = pd.concat(usable, axis=1, join="inner").dropna() if usable else pd.DataFrame()
    lags, cube, tcube, n = _cross(frame, max_lag, device)
    shape = (len(cols), len(cols))
    best_lag, best_corr, pvalue, llr = (np.full(shape, np.nan) for _ in range(4))
    if cube is not None and tcube is not None:
        where = [cols.index(c) for c in frame.columns]
        for a, i in enumerate(where):
            for b, j in enumerate(where):
                if a != b:
                    best_lag[i, j], best_corr[i, j], pvalue[i, j], llr[i, j] = _summary(
                        lags, cube[:, a, b], tcube[:, a, b]
                    )

    def frame_of(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=cols, columns=cols)

    return LeadLagMatrix(frame_of(best_lag), frame_of(best_corr), frame_of(pvalue), frame_of(llr), n)


@dataclass(frozen=True)
class HyResult:
    """Hayashi-Yoshida lead-lag of two series observed on their own dates.

    Attributes:
        lags: ``-L..L``, in positions of the union of both calendars (positive: x leads).
        corr: Hayashi-Yoshida correlation at each lag (not demeaned).
        best_lag: Lag of the largest absolute correlation.
        best_corr: That correlation.
        n_x: Returns of x used (its observations minus one; nothing is filled).
        n_y: Returns of y used.
    """

    lags: np.ndarray
    corr: np.ndarray
    best_lag: int
    best_corr: float
    n_x: int
    n_y: int


def hayashi_yoshida(x: pd.Series, y: pd.Series, max_lag: int = 10, device: str | None = None) -> HyResult:
    """Lead-lag of two **level** series on different calendars (Hoffmann, Rosenbaum and Yoshida 2013).

    Each series keeps its own observation dates; nothing is forward-filled. Time is the position on the union of both
    calendars, and each return covers its own interval ``(s[i-1], s[i]]``. For a lag k the Hayashi-Yoshida covariance
    sums ``r_x(I) r_y(J)`` over every x interval ``I`` and y interval ``J`` shifted back by k that overlap; it is
    normalised by ``sqrt(Σ r_x² Σ r_y²)``. Every lag is computed at once with sorted searches and cumulative sums.
    Daily settlements taken at different clock times (CBOT vs B3) can show as a one-day lead that is only the closing
    time.

    Args:
        x: Levels of the candidate leader (log prices or spread values), on its own dates.
        y: Levels of the other series.
        max_lag: Lags ``-max_lag..max_lag`` (capped at a quarter of the union calendar, logged).
        device: As :func:`cross_correlation`.

    Returns:
        The result; NaN correlations with fewer than :data:`MIN_PAIRS` returns in either series (logged).
    """
    xs, ys = _clean(x).sort_index(), _clean(y).sort_index()
    union = xs.index.union(ys.index)
    n_x, n_y = max(len(xs) - 1, 0), max(len(ys) - 1, 0)
    limit = max(len(union) // 4, 1)
    lag = max_lag
    if max_lag > limit and min(n_x, n_y) >= MIN_PAIRS:
        logger.warning("lead-lag: max_lag %d clipped to %d (a quarter of %d dates)", max_lag, limit, len(union))
        lag = limit
    lags = np.arange(-lag, lag + 1)
    rx, ry = np.diff(xs.to_numpy()), np.diff(ys.to_numpy())
    norm = math.sqrt(float(np.sum(rx**2) * np.sum(ry**2))) if n_x and n_y else 0.0
    if min(n_x, n_y) < MIN_PAIRS or max_lag < 1 or norm == 0:
        logger.warning("lead-lag: %d and %d return(s) or a constant series; NaN result", n_x, n_y)
        return HyResult(lags, np.full(len(lags), np.nan), 0, math.nan, n_x, n_y)
    xp = array_module(_device(device))
    sx = xp.asarray(union.get_indexer(xs.index))  # positions on the union calendar
    sy = xp.asarray(union.get_indexer(ys.index))
    start_x, end_x = sx[:-1], sx[1:]
    start_y, end_y = sy[:-1], sy[1:]
    shift = xp.asarray(lags)[:, None]
    # y interval j shifted back by k overlaps x interval i iff end_y[j] - k > start_x[i] and start_y[j] - k < end_x[i]
    lo = xp.searchsorted(end_y, (start_x[None, :] + shift).ravel(), side="right").reshape(len(lags), -1)
    hi = xp.searchsorted(start_y, (end_x[None, :] + shift).ravel(), side="left").reshape(len(lags), -1)
    csum = xp.concatenate([xp.zeros(1), xp.cumsum(xp.asarray(ry))])
    covered = xp.where(hi > lo, csum[hi] - csum[lo], 0.0)
    corr = to_numpy(covered @ xp.asarray(rx)) / norm
    i = int(np.argmax(np.abs(corr)))
    return HyResult(lags, corr, int(lags[i]), float(corr[i]), n_x, n_y)


@dataclass(frozen=True)
class GrangerResult:
    """Granger causality both ways in a bivariate VAR.

    Attributes:
        lag: VAR order chosen by BIC.
        f_xy: F statistic of "x does not Granger-cause y".
        p_xy: Its p-value.
        f_yx: F statistic of "y does not Granger-cause x".
        p_yx: Its p-value.
        n: Observations in the F regressions.
    """

    lag: int
    f_xy: float
    p_xy: float
    f_yx: float
    p_yx: float
    n: int


def _f_sf() -> Any:
    try:
        return importlib.import_module("scipy.stats").f.sf
    except ImportError as exc:
        raise DependencyError("Granger tests need scipy: pip install 'commodities-quant[stats]'") from exc


def _lagged(v: np.ndarray, p: int, start: int) -> np.ndarray:
    return np.column_stack([v[start - i : len(v) - i] for i in range(1, p + 1)])


def _ssr(design: np.ndarray, target: np.ndarray) -> float:
    coef = np.linalg.lstsq(design, target, rcond=None)[0]
    return float(np.sum((target - design @ coef) ** 2))


def _f_test(own: np.ndarray, other: np.ndarray, p: int) -> tuple[float, int]:
    """Robust (HC1) Wald F of the ``p`` lags of ``other`` in the regression of ``own``, and its denominator df.

    The regression has a constant and ``p`` lags of both series.
    """
    target = own[p:]
    design = np.hstack([np.ones((len(target), 1)), _lagged(own, p, p), _lagged(other, p, p)])
    rows, cols = design.shape
    bread = np.linalg.pinv(design.T @ design)
    coef = bread @ (design.T @ target)
    resid = target - design @ coef
    cov = bread @ ((design * (resid**2)[:, None]).T @ design) @ bread * rows / (rows - cols)
    b, v = coef[cols - p :], cov[cols - p :, cols - p :]
    return float(b @ np.linalg.lstsq(v, b, rcond=None)[0]) / p, rows - cols


def var_order(z: np.ndarray, max_lag: int) -> int:
    """VAR order (in the columns of ``z``, with a constant) by BIC over ``1..max_lag``, every order on the same rows.

    Args:
        z: One series per column, no missing values.
        max_lag: Largest order tried.

    Returns:
        The order with the lowest BIC (1 if none can be fitted).
    """
    best, order = math.inf, 1
    t, k = len(z) - max_lag, z.shape[1]
    for p in range(1, max_lag + 1):
        design = np.hstack([np.ones((t, 1))] + [_lagged(z[:, j], p, max_lag) for j in range(k)])
        resid = z[max_lag:] - design @ np.linalg.lstsq(design, z[max_lag:], rcond=None)[0]
        det = np.linalg.det(resid.T @ resid / t)
        if det <= 0:
            continue
        bic = math.log(det) + k * (k * p + 1) * math.log(t) / t
        if bic < best - 1e-12:
            best, order = bic, p
    return order


def granger(x: pd.Series, y: pd.Series, max_lag: int = 10) -> GrangerResult:
    """Granger causality between two return series, both ways (``stats`` extra: scipy for the F distribution).

    The VAR order is chosen by BIC over ``1..max_lag`` on the common dates; each direction is the Wald F test of the
    other series' lags with a heteroskedasticity-robust (HC1) covariance, so shared volatility clustering does not
    make it reject too often.

    Args:
        x: Returns of the candidate cause.
        y: Returns of the other series.
        max_lag: Largest VAR order tried (capped at a tenth of the common rows).

    Returns:
        The result; NaN statistics with too few common rows or a constant series (logged).
    """
    f_sf = _f_sf()
    frame = pd.concat([_clean(x).rename("x"), _clean(y).rename("y")], axis=1, join="inner").dropna()
    z = frame.to_numpy(dtype=float)
    top = min(max_lag, len(z) // 10)
    if len(z) < MIN_PAIRS or top < 1 or not np.all(z.std(axis=0) > 0):
        logger.warning("granger: %d common row(s) or a constant series; NaN result", len(z))
        return GrangerResult(0, math.nan, math.nan, math.nan, math.nan, len(z))
    p = var_order(z, top)
    f_xy, dof = _f_test(z[:, 1], z[:, 0], p)
    f_yx, _ = _f_test(z[:, 0], z[:, 1], p)
    return GrangerResult(p, f_xy, float(f_sf(f_xy, p, dof)), f_yx, float(f_sf(f_yx, p, dof)), len(z) - p)

"""Deseasonalization of series: harmonic seasonal in calendar time, MSTL, unobserved components, seasonality tests.

The harmonic seasonal is a function of the calendar date, never of the row number: trading sessions skip weekends and
holidays, and a year has 365.25 days. With ``u = (date - 2000-01-01) / 365.25 days``, harmonic k contributes
``a_k cos(2πku) + b_k sin(2πku)``; the seasonal has zero mean over a year.

For integrated series (log prices, spread levels) the default is to fit on **differences**: the change between two
observed rows is regressed on the change of each harmonic between their dates and on the gap in years (the drift).
This identifies the same coefficients as a levels regression with a random-walk trend, with stationary errors, and it
is invariant to a constant added to the levels (appended stored data shifts earlier levels by a constant). Fitting
harmonics to the levels of a random walk finds seasonals that are not there; ``on="levels"`` is for stationary series.

The normal equations of every column are built on the shared date grid and solved in one batched call on the device
chosen by :func:`commodities_quant.array_module` (``device=None``: the GPU only when :data:`DESEASON_GPU_PAYS`),
columns in chunks under :data:`DESEASON_MAX_BYTES`.
"""

from __future__ import annotations

import importlib
import logging
import warnings
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.backend import array_module, to_numpy
from commodities_quant.errors import ConfigError, DependencyError

logger = logging.getLogger(__name__)

#: The GPU pays for the batched solves. 2026-12-20, idle RTX 5060 Ti, best of 3 (scripts/bench_stats.py, 30 x 5000):
#: expanding_harmonic CPU 0.105 s, GPU 0.021 s (x5.1); harmonic_seasonal 0.041 s, 0.027 s (x1.5); equal within 1e-9.
DESEASON_GPU_PAYS = True
#: Memory budget of one chunk of columns (results do not depend on it).
DESEASON_MAX_BYTES = 2**28
#: Largest number of harmonics.
MAX_HARMONICS = 12
#: Optimizers tried in order for the unobserved-components likelihood, with their iteration limits.
UC_OPTIMIZERS = (("lbfgs", 500), ("powell", 2000))
#: Fitting modes.
ON = ("differences", "levels")
#: Origin of calendar time.
ORIGIN = pd.Timestamp("2000-01-01")
_DAYS_PER_YEAR = 365.25
_ONE_YEAR = pd.date_range("2001-01-01", "2001-12-31")


@dataclass(frozen=True)
class HarmonicFit:
    """A harmonic seasonal per column.

    Attributes:
        coef: Rows ``a1, b1, ..., aK, bK`` (K = the largest tried), one column per series; zero beyond a column's
            chosen number of harmonics, NaN for a column that could not be fitted.
        harmonics: Harmonics used per column (0 when not fitted).
        seasonal: The seasonal component on the input dates.
        adjusted: Input minus seasonal.
        amplitude: Peak-to-trough of the seasonal over one year.
        r2: Share of the variance (of the differences, or of the levels) explained by the seasonal.
        nobs: Regression rows per column.
    """

    coef: pd.DataFrame
    harmonics: pd.Series
    seasonal: pd.DataFrame
    adjusted: pd.DataFrame
    amplitude: pd.Series
    r2: pd.Series
    nobs: pd.Series


def calendar_years(index: pd.DatetimeIndex) -> np.ndarray:
    """Calendar time in years since 2000-01-01 (365.25-day years).

    Args:
        index: Dates.

    Returns:
        ``(date - 2000-01-01).days / 365.25`` as floats.
    """
    return np.asarray((index - ORIGIN) / pd.Timedelta(days=1), dtype=float) / _DAYS_PER_YEAR


def _harmonics(u: np.ndarray, k: int) -> np.ndarray:
    """``[cos 2πu, sin 2πu, ..., cos 2πku, sin 2πku]`` per row."""
    angles = 2 * np.pi * np.outer(u, np.arange(1, k + 1))
    out = np.empty((len(u), 2 * k))
    out[:, 0::2], out[:, 1::2] = np.cos(angles), np.sin(angles)
    return out


def _names(k: int) -> list[str]:
    return [f"{p}{i}" for i in range(1, k + 1) for p in ("a", "b")]


def _as_frame(data: pd.DataFrame | pd.Series) -> pd.DataFrame:
    frame = data.to_frame(name=data.name if data.name is not None else "value") if isinstance(data, pd.Series) else data
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ConfigError(f"deseasonalization needs a datetime index (DatetimeIndex), got {type(frame.index).__name__}")
    return frame.sort_index().astype(float)


def _check(on: str, harmonics: int | None, max_harmonics: int) -> int:
    if on not in ON:
        raise ConfigError(f"on must be one of {', '.join(ON)}, got {on!r}")
    for name, value in (("harmonics", harmonics), ("max_harmonics", max_harmonics)):
        if value is not None and not 1 <= value <= MAX_HARMONICS:
            raise ConfigError(f"{name} must be in 1..{MAX_HARMONICS}, got {value}")
    return harmonics if harmonics is not None else max_harmonics


def _device(device: str | None) -> str:
    return device if device is not None else ("auto" if DESEASON_GPU_PAYS else "cpu")


def _design(
    values: np.ndarray, years: np.ndarray, waves: np.ndarray, on: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regressors ``(c, n, p)``, targets ``(c, n)`` and row masks ``(c, n)`` of a chunk of columns on the date grid.

    Differences pair each observed row with the column's previous observed row; levels use the observed rows.
    """
    observed = np.isfinite(values.T)  # (c, n)
    n = values.shape[0]
    if on == "levels":
        x = np.concatenate([np.ones((1, n, 1)), waves[None]], axis=2).repeat(len(observed), axis=0)
        return x * observed[..., None], np.where(observed, values.T, 0.0), observed
    position = np.where(observed, np.arange(n), -1)
    last = np.maximum.accumulate(position, axis=1)  # last observed row up to t
    prev = np.concatenate([np.full((len(observed), 1), -1), last[:, :-1]], axis=1)
    rows = observed & (prev >= 0)
    back = np.where(rows, prev, 0)
    gap = years[None, :] - years[back]  # (c, n)
    change = waves[None] - waves[back]  # (c, n, 2K)
    x = np.concatenate([gap[..., None], change], axis=2) * rows[..., None]
    y = np.where(rows, values.T - np.take_along_axis(np.nan_to_num(values.T), back, axis=1), 0.0)
    return x, y, rows


def _normal_equations(
    values: np.ndarray, years: np.ndarray, waves: np.ndarray, on: str, xp: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``X'X (c, p, p)``, ``X'y (c, p)``, ``y'y (c,)`` and rows ``(c,)`` of every column, in chunks."""
    n, c = values.shape
    p = waves.shape[1] + 1
    size = max(1, DESEASON_MAX_BYTES // (8 * n * (2 * p + 4)))
    parts = []
    for a in range(0, c, size):
        x, y, rows = _design(values[:, a : a + size], years, waves, on)
        xd, yd = xp.asarray(x), xp.asarray(y)
        parts.append((
            to_numpy(xp.einsum("cnp,cnq->cpq", xd, xd)), to_numpy(xp.einsum("cnp,cn->cp", xd, yd)),
            to_numpy(xp.einsum("cn,cn->c", yd, yd)), rows.sum(axis=1),
        ))  # fmt: skip
    return tuple(np.concatenate(group) for group in zip(*parts, strict=True))  # type: ignore[return-value]


def _solve(xtx: np.ndarray, xty: np.ndarray, size: int, xp: Any) -> np.ndarray:
    a, b = xp.asarray(xtx[:, :size, :size]), xp.asarray(xty[:, :size, None])
    return to_numpy(xp.linalg.solve(a, b))[..., 0]


def harmonic_seasonal(
    frame: pd.DataFrame | pd.Series,
    harmonics: int | None = None,
    max_harmonics: int = 6,
    on: str = "differences",
    min_years: float = 2.0,
    device: str | None = None,
) -> HarmonicFit:
    """Harmonic (Fourier) seasonal of each column in calendar time, number of harmonics by BIC.

    Args:
        frame: Levels on a DatetimeIndex, one column per series (a Series is one column); NaN allowed.
        harmonics: Fixed number of harmonics; None chooses per column by BIC over ``0..max_harmonics`` (0: no
            seasonal; zero coefficients, amplitude and r2).
        max_harmonics: Largest number tried by BIC.
        on: ``differences`` (default; integrated series) or ``levels`` (stationary series).
        min_years: Shortest calendar span of a column's observed rows.
        device: ``"cpu"``, ``"gpu"``, ``"auto"``; None = ``"auto"`` if :data:`DESEASON_GPU_PAYS` else ``"cpu"``.

    Returns:
        The fit; NaN for a column that spans less than ``min_years``, is constant or has too few rows (logged).

    Raises:
        ConfigError: An unknown ``on``, ``harmonics`` or ``max_harmonics`` outside 1..12, or a non-datetime index.
    """
    if on not in ON:
        raise ConfigError(f"on must be one of {', '.join(ON)}, got {on!r}")
    k_max = _check(on, harmonics, max_harmonics)
    data = _as_frame(frame)
    cols = list(data.columns)
    values = data.to_numpy()
    years = calendar_years(pd.DatetimeIndex(data.index))
    waves = _harmonics(years, k_max)
    xp = array_module(_device(device))
    xtx, xty, yty, rows = _normal_equations(values, years, waves, on, xp)
    span = np.array([np.ptp(years[np.isfinite(values[:, j])]) if np.isfinite(values[:, j]).any() else 0.0
                     for j in range(len(cols))])  # fmt: skip
    flat = np.array([np.nanmax(values[:, j]) == np.nanmin(values[:, j]) if np.isfinite(values[:, j]).any() else True
                     for j in range(len(cols))])  # fmt: skip
    bad = (span < min_years) | flat | (rows <= 2 * (2 * k_max + 1))
    if bad.any():
        logger.warning(
            "harmonic seasonal: column(s) %s shorter than %.1f years, constant or with too few rows; NaN",
            [cols[j] for j in np.flatnonzero(bad)], min_years,
        )  # fmt: skip
    good = np.flatnonzero(~bad)
    coef = np.full((2 * k_max, len(cols)), np.nan)
    chosen = np.zeros(len(cols), dtype=int)
    r2 = np.full(len(cols), np.nan)
    if len(good):
        g_xtx, g_xty, g_yty, g_rows = xtx[good], xty[good], yty[good], rows[good].astype(float)
        base = _solve(g_xtx, g_xty, 1, xp)
        rss0 = np.maximum(g_yty - np.sum(base * g_xty[:, :1], axis=1), 1e-300)
        fits, bics = {}, []
        if harmonics is None:  # no seasonal at all is a candidate: a random walk must not get one by construction
            fits[0] = (base, rss0)
            bics.append(g_rows * np.log(rss0 / g_rows) + np.log(g_rows))
        for k in range(1, k_max + 1) if harmonics is None else [k_max]:
            b = _solve(g_xtx, g_xty, 2 * k + 1, xp)
            rss = np.maximum(g_yty - np.sum(b * g_xty[:, : 2 * k + 1], axis=1), 1e-300)
            fits[k] = (b, rss)
            bics.append(g_rows * np.log(rss / g_rows) + (2 * k + 1) * np.log(g_rows))
        tried = list(fits)
        best = np.array(tried)[np.argmin(np.vstack(bics), axis=0)]
        for i, j in enumerate(good):
            b, rss = fits[int(best[i])][0][i], fits[int(best[i])][1][i]
            coef[:, j] = 0.0
            coef[: len(b) - 1, j] = b[1:]
            chosen[j] = int(best[i])
            r2[j] = 1.0 - rss / rss0[i]
    coef_frame = pd.DataFrame(coef, index=_names(k_max), columns=cols)
    seasonal = pd.DataFrame(waves @ coef, index=data.index, columns=cols)
    one_year = _harmonics(calendar_years(_ONE_YEAR), k_max) @ coef
    return HarmonicFit(
        coef_frame, pd.Series(chosen, index=cols), seasonal, data - seasonal,
        pd.Series(np.ptp(one_year, axis=0), index=cols), pd.Series(r2, index=cols), pd.Series(rows, index=cols),
    )  # fmt: skip


def seasonal_at(fit: HarmonicFit, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Evaluate a fitted harmonic seasonal on any dates.

    Args:
        fit: A :func:`harmonic_seasonal` result.
        dates: Dates.

    Returns:
        The seasonal per column on ``dates``.
    """
    k = len(fit.coef) // 2
    return pd.DataFrame(_harmonics(calendar_years(dates), k) @ fit.coef.to_numpy(), index=dates,
                        columns=fit.coef.columns)  # fmt: skip


def by_month(source: HarmonicFit | pd.DataFrame) -> pd.DataFrame:
    """Mean seasonal per calendar month (rows 1..12).

    Args:
        source: A harmonic fit (evaluated on every day of one year, so the table does not depend on the sample's
            dates) or a seasonal component on its own dates (averaged over the rows of each month).

    Returns:
        One row per month, one column per series.
    """
    if isinstance(source, HarmonicFit):
        source = seasonal_at(source, _ONE_YEAR)
    table = source.groupby(pd.DatetimeIndex(source.index).month).mean()
    return table.reindex(range(1, 13)).rename_axis("month")


def expanding_harmonic(
    frame: pd.DataFrame | pd.Series,
    harmonics: int = 2,
    min_years: float = 3.0,
    on: str = "differences",
    device: str | None = None,
) -> pd.DataFrame:
    """Harmonic seasonal on each date from the rows strictly before it (no look-ahead; for signals).

    The per-row cross-products of the regression are summed cumulatively and shifted by one row, so the coefficients
    used on a date never see that date or anything later. The number of harmonics is fixed (a BIC choice per date
    would make the series jump).

    Args:
        frame: Levels on a DatetimeIndex, one column per series; NaN allowed.
        harmonics: Number of harmonics.
        min_years: NaN until the rows used span this many years.
        on: ``differences`` (default) or ``levels``.
        device: As :func:`harmonic_seasonal`.

    Returns:
        The seasonal per column on every input date; NaN before enough history.

    Raises:
        ConfigError: An unknown ``on``, ``harmonics`` outside 1..12, or a non-datetime index.
    """
    if on not in ON:
        raise ConfigError(f"on must be one of {', '.join(ON)}, got {on!r}")
    k = _check(on, harmonics, harmonics)
    data = _as_frame(frame)
    values = data.to_numpy()
    years = calendar_years(pd.DatetimeIndex(data.index))
    waves = _harmonics(years, k)
    n, c = values.shape
    p = 2 * k + 1
    xp = array_module(_device(device))
    size = max(1, DESEASON_MAX_BYTES // (8 * n * (3 * p * p + 3 * p + 4)))
    out = np.full((n, c), np.nan)
    for a in range(0, c, size):
        x, y, rows = _design(values[:, a : a + size], years, waves, on)
        xd, yd = xp.asarray(x), xp.asarray(y)
        xtx = xp.cumsum(xd[..., :, None] * xd[..., None, :], axis=1)  # (c, n, p, p): rows up to t
        xty = xp.cumsum(xd * yd[..., None], axis=1)
        count = np.cumsum(rows, axis=1)
        position = np.where(rows, np.arange(n), -1)
        last = np.maximum.accumulate(position, axis=1)
        first_obs = np.argmax(np.isfinite(values[:, a : a + size]).T, axis=1)
        # on date t use rows up to t - 1
        used_last = np.concatenate([np.full((len(rows), 1), -1), last[:, :-1]], axis=1)
        used_count = np.concatenate([np.zeros((len(rows), 1), dtype=int), count[:, :-1]], axis=1)
        span = np.where(used_last >= 0, years[np.maximum(used_last, 0)] - years[first_obs][:, None], 0.0)
        ok = (span >= min_years) & (used_count > 2 * p)
        a_mat = xp.concatenate([xp.broadcast_to(xp.eye(p), (len(rows), 1, p, p)), xtx[:, :-1]], axis=1)
        b_vec = xp.concatenate([xp.zeros((len(rows), 1, p)), xty[:, :-1]], axis=1)
        okd = xp.asarray(ok)
        a_mat = xp.where(okd[..., None, None], a_mat, xp.eye(p))
        coef = to_numpy(xp.linalg.solve(a_mat, b_vec[..., None]))[..., 0]  # (c, n, p)
        seasonal = np.einsum("cnk,nk->cn", coef[..., 1:], waves)
        out[:, a : a + size] = np.where(ok, seasonal, np.nan).T
    return pd.DataFrame(out, index=data.index, columns=data.columns)


def _module(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise DependencyError(
            f"deseasonalization needs {name.split('.', maxsplit=1)[0]}: pip install 'commodities-quant[stats]'"
        ) from exc


def _series(series: pd.Series) -> pd.Series:
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ConfigError(
            f"deseasonalization needs a datetime index (DatetimeIndex), got {type(series.index).__name__}"
        )
    return series.sort_index().astype(float).dropna()


def mstl(series: pd.Series, periods: tuple[int, ...] = (5, 252), robust: bool = True) -> pd.DataFrame:
    """MSTL decomposition (Bandara, Hyndman and Bergmeir) on the session index (``stats`` extra).

    The periods count **rows** (sessions), not days, so the annual phase is approximate where sessions are missing;
    :func:`harmonic_seasonal` works in calendar time.

    Args:
        series: Levels on a DatetimeIndex; NaN rows are dropped.
        periods: Seasonal periods in rows (default a week of 5 and a year of 252 sessions).
        robust: Robust LOESS.

    Returns:
        Columns ``trend``, ``seasonal_<period>`` per period and ``resid`` on the observed rows; NaN with fewer than
        two of the longest period (logged).
    """
    sm = _module("statsmodels.tsa.seasonal")
    data = _series(series)
    columns = ["trend", *[f"seasonal_{p}" for p in periods], "resid"]
    if len(data) <= 2 * max(periods):  # statsmodels drops a period of n / 2 or more
        logger.warning("mstl: %d row(s), not more than two periods of %d; NaN result", len(data), max(periods))
        return pd.DataFrame(np.nan, index=data.index, columns=columns)
    res = sm.MSTL(data.to_numpy(), periods=periods, stl_kwargs={"robust": robust}).fit()
    seasonal = np.asarray(res.seasonal).reshape(len(data), -1)
    return pd.DataFrame(np.column_stack([res.trend, seasonal, res.resid]), index=data.index, columns=columns)


def unobserved_seasonal(
    series: pd.Series, harmonics: int = 2, period: int = 252, params: np.ndarray | None = None
) -> pd.DataFrame:
    """Stochastic trigonometric seasonal of an unobserved-components model (``stats`` extra).

    Local linear trend plus ``freq_seasonal`` of ``harmonics`` at ``period`` sessions, estimated by maximum
    likelihood. The filtered seasonal on a row uses only rows up to it *given the parameters*; the parameters are
    estimated on the whole sample unless ``params`` is given (e.g. from an earlier window).

    Args:
        series: Levels on a DatetimeIndex; NaN rows are dropped.
        harmonics: Harmonics of the seasonal.
        period: Period in rows (sessions).
        params: Fixed parameters (skip the estimation).

    Returns:
        Columns ``filtered`` and ``smoothed`` (the seasonal) on the observed rows, the parameters in
        ``attrs["params"]``; NaN with fewer than two periods or when the estimation fails (logged).
    """
    st = _module("statsmodels.tsa.statespace.structural")
    data = _series(series)
    empty = pd.DataFrame(np.nan, index=data.index, columns=["filtered", "smoothed"])
    if len(data) < 2 * period:
        logger.warning("unobserved seasonal: %d row(s), fewer than two periods of %d; NaN result", len(data), period)
        return empty
    model = st.UnobservedComponents(data.to_numpy(), level="local linear trend",
                                    freq_seasonal=[{"period": period, "harmonics": harmonics}])  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # optimizer chatter; convergence is checked below
        if params is not None:
            res = model.smooth(params)
        else:
            # L-BFGS can stop in its line search when a variance sits at zero (seen on Linux BLAS); Powell needs no
            # gradient and reaches the same optimum there
            for method, maxiter in UC_OPTIMIZERS:
                res = model.fit(disp=False, method=method, maxiter=maxiter)
                if res.mle_retvals.get("converged", False):
                    break
            else:
                logger.warning("unobserved seasonal: maximum likelihood did not converge; NaN result")
                return empty
    part = res.freq_seasonal[0]
    out = pd.DataFrame({"filtered": part["filtered"], "smoothed": part["smoothed"]}, index=data.index)
    out.attrs["params"] = np.asarray(res.params)
    return out


def seasonality_tests(series: pd.Series, harmonics: int = 2) -> pd.DataFrame:
    """Is there a seasonal? Three tests on the differences of the levels (``stats`` extra).

    ``kruskal_month``: Kruskal-Wallis across calendar months (robust). ``harmonic_wald``: joint Wald test of the
    harmonic coefficients of :func:`harmonic_seasonal` (``on="differences"``) with a HAC covariance. ``month_f``:
    F test of month dummies (X-13's stable seasonality test) with an HC1 covariance.

    Args:
        series: Levels on a DatetimeIndex.
        harmonics: Harmonics of the Wald test.

    Returns:
        Rows ``kruskal_month, harmonic_wald, month_f``; columns ``stat, pvalue, df, reject_5``; NaN rows when the
        series spans less than two years (logged).
    """
    stats = _module("scipy.stats")
    lm = _module("statsmodels.regression.linear_model")
    data = _series(series)
    index = ["kruskal_month", "harmonic_wald", "month_f"]
    table = pd.DataFrame(np.nan, index=index, columns=["stat", "pvalue", "df"])
    years = calendar_years(pd.DatetimeIndex(data.index))
    if len(data) < 2 or np.ptp(years) < 2.0 or len(data) <= 2 * (2 * harmonics + 1) + 12:
        logger.warning("seasonality tests: %d row(s) spanning less than two years; NaN result", len(data))
        table["reject_5"] = False
        return table
    change = np.diff(data.to_numpy())
    months = pd.DatetimeIndex(data.index[1:]).month.to_numpy()
    groups = [change[months == m] for m in np.unique(months)]
    kw = stats.kruskal(*groups)
    table.loc["kruskal_month"] = [kw.statistic, kw.pvalue, len(groups) - 1]
    waves = _harmonics(years, harmonics)
    design = np.column_stack([np.diff(years), np.diff(waves, axis=0)])
    maxlags = int(4 * (len(change) / 100) ** (2 / 9))
    fit = lm.OLS(change, design).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    restriction = np.eye(design.shape[1])[1:]
    wald = fit.wald_test(restriction, use_f=False, scalar=True)
    table.loc["harmonic_wald"] = [float(wald.statistic), float(wald.pvalue), restriction.shape[0]]
    dummies = (months[:, None] == np.unique(months)[None, :]).astype(float)
    mfit = lm.OLS(change, dummies).fit(cov_type="HC1")
    contrast = np.eye(dummies.shape[1])[1:] - np.eye(dummies.shape[1])[0]
    ftest = mfit.f_test(contrast)
    table.loc["month_f"] = [float(np.squeeze(ftest.fvalue)), float(ftest.pvalue), contrast.shape[0]]
    table["reject_5"] = table["pvalue"] < 0.05
    return table


def season_verdict(table: pd.DataFrame) -> str:
    """Read :func:`seasonality_tests` together.

    Args:
        table: Its result.

    Returns:
        ``"seasonal"`` when the harmonic Wald test and one other reject at 5 %, ``"not seasonal"`` when none does,
        else ``"inconclusive"`` (also when the tests could not run).
    """
    if "pvalue" in table and table["pvalue"].isna().all():
        return "inconclusive"
    reject = table["reject_5"].astype(bool)
    if reject["harmonic_wald"] and (reject["kruskal_month"] or reject["month_f"]):
        return "seasonal"
    return "not seasonal" if not reject.any() else "inconclusive"

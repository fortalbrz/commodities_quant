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

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.backend import array_module, to_numpy
from commodities_quant.errors import ConfigError

logger = logging.getLogger(__name__)

#: The GPU pays for the batched solves (False until benchmarked on an idle GPU).
DESEASON_GPU_PAYS = False
#: Memory budget of one chunk of columns (results do not depend on it).
DESEASON_MAX_BYTES = 2**28
#: Largest number of harmonics.
MAX_HARMONICS = 12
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
        harmonics: Fixed number of harmonics; None chooses per column by BIC over ``1..max_harmonics``.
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

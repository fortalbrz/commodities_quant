"""Seasonality of futures curves: a premium by delivery month estimated from every contract of the curve.

In a futures curve the seasonal is a function of the **delivery month** T, shared by every contract (Borovkova and
Geman 2006; Hevia, Petrella and Sola 2018): deseasonalizing each contract on its own gives factors that disagree
across maturities. The model here is

    ln F(t, T_i) = L_t + S_t tau_i + s(m_i) + e_ti

with a level ``L_t`` and a slope ``S_t`` per date (the term structure: contango or backwardation), ``tau_i`` the
time to maturity in years and ``s(m)`` the premium of delivery month ``m``. Per date, ``[1, tau]`` is projected out of
the log prices and of the seasonal basis (Frisch-Waugh); one pooled least squares then gives ``s``. One dummy per
listed month enters through orthonormal sum-to-zero contrasts, so the premium sums to zero over the listed months; a
Fourier basis in the month is mean-zero by construction.

Standard errors are Driscoll-Kraay: scores summed within a date, Newey-West across dates (a contract's residual
persists from day to day). The default bandwidth is a tenth of the dates (fixed-b, Kiefer and Vogelsang): the usual
rule of thumb (5 lags on 500 dates) covered a 95 % interval in 62 % of simulations with AR(0.9) contract deviations, a
tenth of the dates in 89 %. With deviations that persist for a contract's whole life the errors remain somewhat
optimistic.

The delivery month comes from the contract code (CLF27 delivers in January and matures in December). Per-date
projections run batched on the device chosen by :func:`commodities_quant.array_module` (``device=None``: the GPU only
when :data:`CURVE_SEASON_GPU_PAYS`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.backend import array_module, to_numpy
from commodities_quant.contracts import ContractSpec, parse_code
from commodities_quant.errors import ConfigError

logger = logging.getLogger(__name__)

#: The GPU pays for the per-date projections (False until benchmarked on an idle GPU).
CURVE_SEASON_GPU_PAYS = False
#: Memory budget of one chunk of dates (results do not depend on it).
CURVE_SEASON_MAX_BYTES = 2**28
#: Seasonal bases.
BASES = ("months", "fourier")
_MONTHS = np.arange(1, 13)


@dataclass(frozen=True)
class PremiumFit:
    """A seasonal premium by delivery month.

    Attributes:
        premium: Log premium per delivery month (index 1..12; NaN for months not listed).
        se: Driscoll-Kraay standard errors (same index).
        basis: ``months`` or ``fourier``.
        dates_used: Curve dates that entered the estimate.
        dates_skipped: Dates with too few contracts or a single delivery month.
        r2: Share of the within-date variance (after level and slope) explained by the premium.
        nobs: Contract rows used.
    """

    premium: pd.Series
    se: pd.Series
    basis: str
    dates_used: int
    dates_skipped: int
    r2: float
    nobs: int


def _device(device: str | None) -> str:
    return device if device is not None else ("auto" if CURVE_SEASON_GPU_PAYS else "cpu")


def curve_points(history: pd.DataFrame, spec: ContractSpec, max_tau: float = 2.0) -> pd.DataFrame:
    """Contracts of a stored curve history as model points.

    Args:
        history: Stored long format (``base_date, contract, maturity, last_price``).
        spec: The product (delivery months and the expiry rule for missing maturities).
        max_tau: Longest time to maturity kept (years).

    Returns:
        Columns ``base_date, contract, month, tau, log_price`` for prices above 0 and ``0 < tau <= max_tau``,
        sorted by date and maturity; non-positive prices are dropped (logged).
    """
    frame = history[["base_date", "contract", "maturity", "last_price"]].copy()
    frame = frame[frame["last_price"].notna()]
    bad = frame["last_price"] <= 0
    if bad.any():
        logger.warning("curve points: %d row(s) with a non-positive price dropped", bad.sum())
        frame = frame[~bad]
    codes = frame["contract"].astype(str)
    months = {code: parse_code(code).month for code in codes.unique()}
    missing = frame["maturity"].isna()
    if missing.any():
        expiry = {code: pd.Timestamp(spec.maturity(code)) for code in codes[missing].unique()}
        frame.loc[missing, "maturity"] = codes[missing].map(expiry)
    base = pd.to_datetime(frame["base_date"])
    tau = (pd.to_datetime(frame["maturity"]) - base).dt.days.to_numpy(float) / 365.25
    out = pd.DataFrame({
        "base_date": base.to_numpy(), "contract": codes.to_numpy(), "month": codes.map(months).to_numpy(dtype=int),
        "tau": tau, "log_price": np.log(frame["last_price"].to_numpy(float)),
    })  # fmt: skip
    out = out[(out["tau"] > 0) & (out["tau"] <= max_tau)]
    return out.sort_values(["base_date", "tau"], kind="stable").reset_index(drop=True)


def _basis(spec: ContractSpec, basis: str, harmonics: int) -> tuple[np.ndarray, np.ndarray]:
    """Basis per month (12 x q) and the months listed by ``spec``."""
    listed = np.array(sorted(spec.months))
    if basis == "months":
        dummies = (_MONTHS[:, None] == listed[None, :]).astype(float)
        # orthonormal contrasts orthogonal to the ones vector: full rank, and the premium sums to zero by construction
        # (the per-date level absorbs the ones direction; a pseudo-inverse would invert its rounding noise)
        q, _ = np.linalg.qr(np.column_stack([np.ones(len(listed)), np.eye(len(listed))[:, :-1]]))
        return dummies @ q[:, 1:], listed
    columns = []
    for k in range(1, harmonics + 1):
        columns.append(np.cos(2 * np.pi * k * _MONTHS / 12))
        if k < 6:  # sin(pi m) is zero at every month
            columns.append(np.sin(2 * np.pi * k * _MONTHS / 12))
    return np.column_stack(columns), listed


def _problem(basis: str, harmonics: int, min_contracts: int, max_tau: float, se_lags: int | None) -> str | None:
    if basis not in BASES:
        return f"basis must be one of {', '.join(BASES)}, got {basis!r}"
    if not 1 <= harmonics <= 6:
        return f"harmonics must be in 1..6, got {harmonics}"
    if min_contracts < 3:
        return f"min_contracts must be >= 3 (level, slope and a seasonal), got {min_contracts}"
    if not max_tau > 0:
        return f"max_tau must be > 0, got {max_tau}"
    if se_lags is not None and se_lags < 0:
        return f"se_lags must be >= 0, got {se_lags}"
    return None


def _panel(
    points: pd.DataFrame, month_basis: np.ndarray, min_contracts: int
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Padded per-date arrays of the usable dates: log prices, tau, basis rows, masks; and the skipped count."""
    days, date_code = np.unique(points["base_date"].to_numpy(), return_inverse=True)
    count = np.bincount(date_code, minlength=len(days))
    distinct = points.groupby("base_date")["month"].nunique().to_numpy()
    spread = points.groupby("base_date")["tau"].agg(np.ptp).to_numpy()
    usable = (count >= min_contracts) & (distinct >= 2) & (spread > 0)
    keep = usable[date_code]
    pts = points[keep]
    used_days = days[usable]
    code = np.searchsorted(used_days, pts["base_date"].to_numpy())
    slot = pts.groupby("base_date").cumcount().to_numpy()
    width = int(count[usable].max()) if usable.any() else 0
    shape = (len(used_days), width)
    y, tau, mask = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    z = np.zeros((*shape, month_basis.shape[1]))
    y[code, slot] = pts["log_price"].to_numpy()
    tau[code, slot] = pts["tau"].to_numpy()
    mask[code, slot] = 1.0
    z[code, slot] = month_basis[pts["month"].to_numpy() - 1]
    return pd.DatetimeIndex(used_days), y, tau, z, mask, int((~usable).sum())


def _project(y: Any, tau: Any, z: Any, mask: Any) -> tuple[Any, Any]:
    """Residuals of ``y`` and of each basis column on ``[1, tau]`` within each date (masked rows stay zero)."""
    n = mask.sum(axis=1, keepdims=True)
    mean_tau = (mask * tau).sum(axis=1, keepdims=True) / n
    centred = mask * (tau - mean_tau)
    var = (centred * centred).sum(axis=1, keepdims=True)

    def resid(v: Any) -> Any:
        if v.ndim == 3:
            mean = (mask[..., None] * v).sum(axis=1, keepdims=True) / n[..., None]
            beta = (centred[..., None] * v).sum(axis=1, keepdims=True) / var[..., None]
            return mask[..., None] * (v - mean - beta * centred[..., None])
        mean = (mask * v).sum(axis=1, keepdims=True) / n
        beta = (centred * v).sum(axis=1, keepdims=True) / var
        return mask * (v - mean - beta * centred)

    return resid(y), resid(z)


def _driscoll_kraay(scores: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West (Bartlett) long-run covariance of per-date scores ``(D, q)``."""
    meat = scores.T @ scores
    for lag in range(1, min(lags, len(scores) - 1) + 1):
        gamma = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / (lags + 1)) * (gamma + gamma.T)
    return meat


def _nan_fit(basis: str, used: int, skipped: int) -> PremiumFit:
    nan = pd.Series(np.nan, index=pd.Index(_MONTHS, name="month"), name="premium")
    return PremiumFit(nan, nan.rename("se"), basis, used, skipped, np.nan, 0)


def seasonal_premium(
    history: pd.DataFrame,
    spec: ContractSpec,
    basis: str = "months",
    harmonics: int = 2,
    min_contracts: int = 3,
    max_tau: float = 2.0,
    se_lags: int | None = None,
    device: str | None = None,
) -> PremiumFit:
    """Seasonal premium by delivery month from the whole curve history.

    Args:
        history: Stored long format (``base_date, contract, maturity, last_price``).
        spec: The product.
        basis: ``months`` (one dummy per listed month; default) or ``fourier`` (``harmonics`` pairs in the month).
        harmonics: Fourier pairs (1..6).
        min_contracts: Fewest contracts on a date for it to enter.
        max_tau: Longest time to maturity (years).
        se_lags: Newey-West lags across dates (None: a tenth of the D dates used; 0: clusters by date).
        device: ``"cpu"``, ``"gpu"``, ``"auto"``; None = ``"auto"`` if :data:`CURVE_SEASON_GPU_PAYS` else ``"cpu"``.

    Returns:
        The fit; NaN premium when no date is usable (logged).

    Raises:
        ConfigError: An unknown basis, harmonics outside 1..6, ``min_contracts < 3``, ``max_tau <= 0`` or negative
            ``se_lags``.
    """
    problem = _problem(basis, harmonics, min_contracts, max_tau, se_lags)
    if problem:
        raise ConfigError(problem)
    month_basis, listed = _basis(spec, basis, harmonics)
    points = curve_points(history, spec, max_tau)
    days, y, tau, z, mask, skipped = _panel(points, month_basis, min_contracts)
    if skipped:
        logger.warning(
            "seasonal premium: %d date(s) with fewer than %d contracts or a single delivery month skipped",
            skipped, min_contracts,
        )  # fmt: skip
    if not len(days):
        logger.warning("seasonal premium: no usable curve date; NaN result")
        return _nan_fit(basis, 0, skipped)
    xp = array_module(_device(device))
    ry, rz = _project(*(xp.asarray(a) for a in (y, tau, z, mask)))
    ztz = to_numpy(xp.einsum("dcq,dcr->qr", rz, rz))
    zty = to_numpy(xp.einsum("dcq,dc->q", rz, ry))
    bread = np.linalg.pinv(ztz, rcond=1e-10)
    coef = bread @ zty
    resid = ry - rz @ xp.asarray(coef)
    scores = to_numpy(xp.einsum("dcq,dc->dq", rz, resid))
    lags = max(1, round(len(days) / 10)) if se_lags is None else se_lags
    cov = bread @ _driscoll_kraay(scores, lags) @ bread
    listed_rows = np.isin(_MONTHS, listed)
    premium = np.where(listed_rows, month_basis @ coef, np.nan)
    se = np.where(listed_rows, np.sqrt(np.maximum(np.einsum("mq,qr,mr->m", month_basis, cov, month_basis), 0)), np.nan)
    sse, sst = float(to_numpy((resid * resid).sum())), float(to_numpy((ry * ry).sum()))
    index = pd.Index(_MONTHS, name="month")
    return PremiumFit(
        pd.Series(premium, index=index, name="premium"), pd.Series(se, index=index, name="se"), basis, len(days),
        skipped, 1.0 - sse / sst if sst > 0 else np.nan, int(mask.sum()),
    )  # fmt: skip


def deseasonalize_curve(history: pd.DataFrame, spec: ContractSpec, premium: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Remove the seasonal premium from every contract of a curve history.

    Args:
        history: Stored long format.
        spec: The product (unused beyond validation of the codes; kept for a uniform signature).
        premium: A premium by month (index 1..12), or one per date (index dates, columns 1..12; e.g.
            :func:`expanding_premium`).

    Returns:
        The history with ``seasonal`` (the premium of the contract's delivery month) and
        ``deseasonalized_price = last_price * exp(-seasonal)``.
    """
    out = history.copy()
    months = out["contract"].astype(str).map({c: parse_code(c).month for c in out["contract"].astype(str).unique()})
    if isinstance(premium, pd.DataFrame):
        table = premium.rename(columns=int).stack(future_stack=True)
        keys = pd.MultiIndex.from_arrays([pd.to_datetime(out["base_date"]), months.to_numpy()])
        seasonal = table.reindex(keys).to_numpy()
    else:
        seasonal = months.map(premium).to_numpy(dtype=float)
    out["seasonal"] = seasonal
    out["deseasonalized_price"] = out["last_price"] * np.exp(-out["seasonal"])
    del spec
    return out


def expanding_premium(
    history: pd.DataFrame,
    spec: ContractSpec,
    basis: str = "months",
    harmonics: int = 2,
    min_contracts: int = 3,
    max_tau: float = 2.0,
    min_dates: int = 250,
    device: str | None = None,
) -> pd.DataFrame:
    """Seasonal premium on each date from the curve dates strictly before it (no look-ahead; for signals).

    Each usable date contributes its projected cross-products once; their cumulative sums, shifted by one date, give
    the premium a date may use. Dates are projected in chunks under :data:`CURVE_SEASON_MAX_BYTES`.

    Args:
        history: Stored long format.
        spec: The product.
        basis: As :func:`seasonal_premium`.
        harmonics: As :func:`seasonal_premium`.
        min_contracts: As :func:`seasonal_premium`.
        max_tau: As :func:`seasonal_premium`.
        min_dates: NaN until this many usable dates came before.
        device: As :func:`seasonal_premium`.

    Returns:
        Index: every curve date of the history; columns: delivery months 1..12 (NaN for months not listed).

    Raises:
        ConfigError: As :func:`seasonal_premium`, or ``min_dates < 1``.
    """
    problem = _problem(basis, harmonics, min_contracts, max_tau, None)
    if problem:
        raise ConfigError(problem)
    if min_dates < 1:
        raise ConfigError(f"min_dates must be >= 1, got {min_dates}")
    month_basis, listed = _basis(spec, basis, harmonics)
    points = curve_points(history, spec, max_tau)
    all_days = pd.DatetimeIndex(np.unique(points["base_date"].to_numpy()))
    days, y, tau, z, mask, _ = _panel(points, month_basis, min_contracts)
    q = month_basis.shape[1]
    ztz, zty = np.zeros((len(days), q, q)), np.zeros((len(days), q))
    xp = array_module(_device(device))
    size = max(1, CURVE_SEASON_MAX_BYTES // (8 * max(y.shape[1], 1) * (3 * q + 6)))
    for a in range(0, len(days), size):
        part = slice(a, a + size)
        ry, rz = _project(*(xp.asarray(arr[part]) for arr in (y, tau, z, mask)))
        ztz[part] = to_numpy(xp.einsum("dcq,dcr->dqr", rz, rz))
        zty[part] = to_numpy(xp.einsum("dcq,dc->dq", rz, ry))
    before = np.searchsorted(days.to_numpy(), all_days.to_numpy(), side="left")  # usable dates strictly before
    cum_ztz = np.concatenate([np.zeros((1, q, q)), np.cumsum(ztz, axis=0)])[before]
    cum_zty = np.concatenate([np.zeros((1, q)), np.cumsum(zty, axis=0)])[before]
    coef = np.einsum("dqr,dr->dq", np.linalg.pinv(cum_ztz, rcond=1e-10), cum_zty)
    premium = coef @ month_basis.T
    premium[:, ~np.isin(_MONTHS, listed)] = np.nan
    premium[before < min_dates] = np.nan
    return pd.DataFrame(premium, index=all_days.rename("base_date"), columns=pd.Index(_MONTHS, name="month"))

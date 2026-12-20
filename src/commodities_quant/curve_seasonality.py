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

import importlib
import logging
import warnings
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.backend import array_module, to_numpy
from commodities_quant.contracts import ContractSpec, listed_contracts, parse_code
from commodities_quant.errors import ConfigError, DependencyError

logger = logging.getLogger(__name__)

#: The GPU pays for the per-date projections. 2026-12-20, idle RTX 5060 Ti, 10 years of CL: seasonal_premium x1.1,
#: expanding_premium x1.2, ties, so False.
CURVE_SEASON_GPU_PAYS = False
#: Memory budget of one chunk of dates (results do not depend on it).
CURVE_SEASON_MAX_BYTES = 2**28
#: Seasonal bases.
BASES = ("months", "fourier")
_MONTHS = np.arange(1, 13)
#: Fewest curve dates for the Sørensen model.
SORENSEN_MIN_DATES = 100
_FACTOR_PARAMS = ("kappa", "sigma_chi", "sigma_xi", "rho", "mu", "lam", "mu_star")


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


def _basis(
    spec: ContractSpec, basis: str, harmonics: int, observed: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Basis per month (12 x q) and the months it reports: listed by ``spec`` (and, for dummies, ``observed``)."""
    listed = np.array(sorted(spec.months))
    if basis == "months":
        if observed is not None:  # a month never seen on a usable date is not identified: no dummy, NaN premium
            listed = listed[np.isin(listed, observed)]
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


def _centred(month_basis: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """The basis minus its mean over ``rows``: the premium then sums to zero over those months.

    The per-date level absorbs any constant, so only differences between months are identified; a Fourier basis has
    mean zero over all 12 months, not over the listed ones, and when it spans a constant (2K >= listed months) the
    pseudo-inverse would pick the level. Month contrasts already have mean zero over the observed months.
    """
    return month_basis - month_basis[rows].mean(axis=0, keepdims=True)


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
    points = curve_points(history, spec, max_tau)
    days, y, tau, onehot, mask, skipped = _panel(points, np.eye(12), min_contracts)
    if skipped:
        logger.warning(
            "seasonal premium: %d date(s) with fewer than %d contracts or a single delivery month skipped",
            skipped, min_contracts,
        )  # fmt: skip
    if not len(days):
        logger.warning("seasonal premium: no usable curve date; NaN result")
        return _nan_fit(basis, 0, skipped)
    month_basis, listed = _basis(spec, basis, harmonics, _MONTHS[onehot.sum(axis=(0, 1)) > 0])
    z = onehot @ month_basis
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
    seen = np.isin(_MONTHS, _MONTHS[onehot.sum(axis=(0, 1)) > 0]) & listed_rows
    centred = _centred(month_basis, seen)
    premium = np.where(listed_rows, centred @ coef, np.nan)
    se = np.where(listed_rows, np.sqrt(np.maximum(np.einsum("mq,qr,mr->m", centred, cov, centred), 0)), np.nan)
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
    days, y, tau, onehot, mask, _ = _panel(points, np.eye(12), min_contracts)
    z = onehot @ month_basis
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
    premium = coef @ _centred(month_basis, np.isin(_MONTHS, listed)).T
    premium[:, ~np.isin(_MONTHS, listed)] = np.nan
    premium[before < min_dates] = np.nan
    if basis == "months":  # a month not yet seen on a usable date is not identified
        seen = np.concatenate([np.zeros((1, 12)), np.cumsum(onehot.sum(axis=1), axis=0)])[before]
        premium[seen == 0] = np.nan
    return pd.DataFrame(premium, index=all_days.rename("base_date"), columns=pd.Index(_MONTHS, name="month"))


@dataclass(frozen=True)
class SorensenFit:
    """The Sørensen (2002) two-factor model with a deterministic seasonal.

    Attributes:
        params: ``kappa, sigma_chi, sigma_xi, rho, mu, lam, mu_star``, seasonal ``a1, b1, ...`` and the measurement
            standard deviation ``s1..sJ`` of each position.
        se: Standard errors (same index).
        premium: Seasonal premium per delivery month (index 1..12; NaN for months not listed).
        factors: Filtered short-term ``chi`` and long-term ``xi`` factors per date.
        loglike: Log-likelihood.
        converged: Whether the optimizer converged.
        nobs: Curve dates.
    """

    params: pd.Series
    se: pd.Series
    premium: pd.Series
    factors: pd.DataFrame
    loglike: float
    converged: bool
    nobs: int


def _module(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise DependencyError(
            f"curve seasonality needs {name.split('.', maxsplit=1)[0]}: pip install 'commodities-quant[stats]'"
        ) from exc


def _seasonal_waves(months: np.ndarray, harmonics: int) -> np.ndarray:
    """``[cos 2πm/12, sin 2πm/12, ...]`` per month (last axis 2 x harmonics)."""
    k = np.arange(1, harmonics + 1)
    angle = 2 * np.pi * months[..., None] * k / 12
    out = np.empty((*months.shape, 2 * harmonics))
    out[..., 0::2], out[..., 1::2] = np.cos(angle), np.sin(angle)
    return out


def _a_tau(tau: np.ndarray, kappa: float, sc: float, sx: float, rho: float, lam: float, mu_star: float) -> np.ndarray:
    """Schwartz-Smith deterministic term of the log futures price."""
    decay = 1 - np.exp(-kappa * tau)
    variance = (1 - np.exp(-2 * kappa * tau)) * sc**2 / (2 * kappa) + sx**2 * tau + 2 * decay * rho * sc * sx / kappa
    return mu_star * tau - decay * lam / kappa + 0.5 * variance


def _sorensen_model(mlemodel: ModuleType, endog: np.ndarray, tau: np.ndarray, waves: np.ndarray, dt: np.ndarray) -> Any:
    """A statsmodels ``MLEModel`` of the Sørensen model on positions ``endog (T, J)``."""
    n_seasonal, n_pos = waves.shape[-1], endog.shape[1]
    names = [*_FACTOR_PARAMS, *[f"{p}{k}" for k in range(1, n_seasonal // 2 + 1) for p in ("a", "b")],
             *[f"s{j}" for j in range(1, n_pos + 1)]]  # fmt: skip
    tau0 = np.nan_to_num(tau)

    class Sorensen(mlemodel.MLEModel):  # type: ignore[misc, name-defined]
        def __init__(self) -> None:
            super().__init__(endog, k_states=2, k_posdef=2, initialization="diffuse")
            self["selection"] = np.eye(2)

        @property
        def param_names(self) -> list[str]:
            return names

        @property
        def start_params(self) -> np.ndarray:
            return np.array([1.0, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0, *np.zeros(n_seasonal), *np.full(n_pos, 0.01)])

        # every array keeps the parameters' dtype: statsmodels differentiates the likelihood by complex step, and a
        # cast to float would drop the imaginary part (wrong standard errors)
        def transform_params(self, unconstrained: np.ndarray) -> np.ndarray:
            out = np.array(unconstrained)
            out[[0, 1, 2]] = np.exp(unconstrained[[0, 1, 2]])
            out[3] = np.tanh(unconstrained[3])
            out[-n_pos:] = np.exp(unconstrained[-n_pos:])
            return out

        def untransform_params(self, constrained: np.ndarray) -> np.ndarray:
            out = np.array(constrained)
            out[[0, 1, 2]] = np.log(constrained[[0, 1, 2]])
            out[3] = np.arctanh(constrained[3])
            out[-n_pos:] = np.log(constrained[-n_pos:])
            return out

        def update(self, params: np.ndarray, **kwargs: Any) -> None:
            params = super().update(params, **kwargs)
            kappa, sc, sx, rho, mu, lam, mu_star = params[:7]
            seasonal = waves @ params[7 : 7 + n_seasonal]  # (T, J)
            dtype = np.result_type(params, float)
            design = np.empty((n_pos, 2, len(dt)), dtype=dtype)
            design[:, 0, :], design[:, 1, :] = np.exp(-kappa * tau0).T, 1.0
            self["design"] = design
            self["obs_intercept"] = (_a_tau(tau0, kappa, sc, sx, rho, lam, mu_star) + seasonal).T
            self["obs_cov"] = np.diag(params[-n_pos:] ** 2)
            decay = np.exp(-kappa * dt)
            transition = np.zeros((2, 2, len(dt)), dtype=dtype)
            transition[0, 0], transition[1, 1] = decay, 1.0
            self["transition"] = transition
            self["state_intercept"] = np.vstack([np.zeros(len(dt), dtype=dtype), mu * dt])
            cov = np.empty((2, 2, len(dt)), dtype=dtype)
            cov[0, 0] = sc**2 * (1 - decay**2) / (2 * kappa)
            cov[1, 1] = sx**2 * dt
            cov[0, 1] = cov[1, 0] = rho * sc * sx * (1 - decay) / kappa
            self["state_cov"] = cov

    return Sorensen()


def _positions(history: pd.DataFrame, spec: ContractSpec, max_contracts: int, max_tau: float) -> tuple[Any, ...]:
    """Dates, log prices ``(T, J)``, tau and delivery months of the first ``max_contracts`` listed contracts."""
    points = history[history["last_price"] > 0]
    days = pd.DatetimeIndex(np.unique(pd.to_datetime(points["base_date"]).to_numpy()))
    keys = pd.MultiIndex.from_arrays([pd.to_datetime(points["base_date"]), points["contract"].astype(str)])
    price = pd.Series(points["last_price"].to_numpy(float), index=keys)
    price = price[~price.index.duplicated()]
    maturity = points.drop_duplicates("contract").set_index("contract")["maturity"]
    y = np.full((len(days), max_contracts), np.nan)
    tau = np.full_like(y, np.nan)
    month = np.ones_like(y)
    for t, day in enumerate(days):
        for j, code in enumerate(listed_contracts(day.date(), max_contracts, spec)):
            mat = maturity.get(code)
            mat = pd.Timestamp(spec.maturity(code)) if mat is None or pd.isna(mat) else pd.Timestamp(mat)
            tau[t, j] = (mat - day).days / 365.25
            month[t, j] = parse_code(code).month
            value = price.get((day, code))
            if value is not None and 0 < tau[t, j] <= max_tau:
                y[t, j] = np.log(value)
    return days, y, tau, month


def _nan_sorensen(names: list[str], days: pd.DatetimeIndex) -> SorensenFit:
    nan = pd.Series(np.nan, index=names)
    premium = pd.Series(np.nan, index=pd.Index(_MONTHS, name="month"), name="premium")
    factors = pd.DataFrame(np.nan, index=days, columns=["chi", "xi"])
    return SorensenFit(nan, nan.copy(), premium, factors, np.nan, False, len(days))


def sorensen(
    history: pd.DataFrame,
    spec: ContractSpec,
    harmonics: int = 2,
    max_contracts: int = 8,
    max_tau: float = 2.0,
    maxiter: int = 500,
) -> SorensenFit:
    """Sørensen (2002) / Schwartz-Smith (2000) two-factor model with a seasonal, by maximum likelihood (``stats``).

    ``ln F(t,T) = e^{-kappa tau} chi_t + xi_t + A(tau) + s(m) + e``: ``chi`` an Ornstein-Uhlenbeck short-term factor,
    ``xi`` a Brownian long-term factor with drift ``mu``, ``A`` the closed form (risk premium ``lam``, risk-neutral
    drift ``mu_star``), ``s`` Fourier in the delivery month. Position j is the j-th listed live contract on each date
    (NaN when not priced or beyond ``max_tau``), with its own measurement variance. The Kalman filter steps by the
    calendar gap between dates. CPU only (a sequential filter).

    Args:
        history: Stored long format.
        spec: The product.
        harmonics: Fourier pairs of the seasonal (1..6).
        max_contracts: Positions (1..12).
        max_tau: Longest time to maturity (years).
        maxiter: Optimizer iterations.

    Returns:
        The fit; NaN parameters and ``converged`` False with fewer than :data:`SORENSEN_MIN_DATES` dates, a flat
        curve or a failed optimization (logged).

    Raises:
        ConfigError: ``harmonics`` outside 1..6, ``2 * harmonics`` not below the number of listed months (the seasonal
            would not be identified: the long-term factor absorbs a constant) or ``max_contracts`` outside 1..12.
    """
    if not 1 <= harmonics <= 6 or 2 * harmonics >= len(spec.months):
        raise ConfigError(
            f"harmonics must be in 1..6 with 2 * harmonics below the {len(spec.months)} listed months, got {harmonics}"
        )
    if not 1 <= max_contracts <= 12:
        raise ConfigError(f"max_contracts must be in 1..12, got {max_contracts}")
    mlemodel = _module("statsmodels.tsa.statespace.mlemodel")
    names = [*_FACTOR_PARAMS, *[f"{p}{k}" for k in range(1, harmonics + 1) for p in ("a", "b")],
             *[f"s{j}" for j in range(1, max_contracts + 1)]]  # fmt: skip
    days, y, tau, month = _positions(history, spec, max_contracts, max_tau)
    finite = y[np.isfinite(y)]
    if len(days) < SORENSEN_MIN_DATES or not finite.size or np.ptp(finite) <= 1e-12:
        logger.warning(
            "sorensen: %d curve date(s) (need %d) or a flat curve; NaN result", len(days), SORENSEN_MIN_DATES
        )
        return _nan_sorensen(names, days)
    gaps = np.diff(days.to_numpy()).astype("timedelta64[D]").astype(float) / 365.25
    # statsmodels: alpha[t+1] = T[t] alpha[t] + c[t] + eta[t], so slot t holds the step from date t to date t+1
    dt = np.concatenate([gaps, [1 / 252]])  # the last slot is never used
    model = _sorensen_model(mlemodel, y, tau, _seasonal_waves(month, harmonics), dt)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # optimizer and covariance chatter; convergence is checked below
            res = model.fit(disp=False, maxiter=maxiter)
            se = np.asarray(res.bse, dtype=float)
    except (ValueError, np.linalg.LinAlgError) as exc:
        logger.warning("sorensen: estimation failed (%s); NaN result", exc)
        return _nan_sorensen(names, days)
    if not bool(res.mle_retvals.get("converged", False)):
        logger.warning("sorensen: maximum likelihood did not converge in %d iterations; NaN result", maxiter)
        return _nan_sorensen(names, days)
    converged = True
    params = np.asarray(res.params, dtype=float)
    seasonal = _seasonal_waves(_MONTHS.astype(float), harmonics) @ params[7 : 7 + 2 * harmonics]
    premium = np.where(np.isin(_MONTHS, spec.months), seasonal, np.nan)
    return SorensenFit(
        pd.Series(params, index=names), pd.Series(se, index=names),
        pd.Series(premium, index=pd.Index(_MONTHS, name="month"), name="premium"),
        pd.DataFrame(np.asarray(res.filtered_state).T, index=days, columns=["chi", "xi"]),
        float(res.llf), converged, len(days),
    )  # fmt: skip


@dataclass(frozen=True)
class PcaResult:
    """PCA of daily changes on a constant-maturity grid, before and after removing the seasonal premium.

    Attributes:
        tenors: Grid of times to maturity (years).
        loadings_raw: Loadings per tenor (rows) and component (``pc1..``), from ``ln F``.
        explained_raw: Share of variance per component.
        loadings_adjusted: The same from ``ln F - s(m)``.
        explained_adjusted: The same.
        n: Complete rows of daily changes used.
    """

    tenors: np.ndarray
    loadings_raw: pd.DataFrame
    explained_raw: pd.Series
    loadings_adjusted: pd.DataFrame
    explained_adjusted: pd.Series
    n: int


def constant_maturity(
    history: pd.DataFrame, spec: ContractSpec, premium: pd.Series | None, tenors: int = 6, max_tau: float = 2.0
) -> pd.DataFrame:
    """Log prices on a constant-maturity grid, interpolated linearly in tau within each date.

    Args:
        history: Stored long format.
        spec: The product.
        premium: Premium per delivery month to remove first (``ln F - s(m)``); None keeps ``ln F``.
        tenors: Grid points ``max_tau * g / tenors``, g = 1..tenors.
        max_tau: Longest grid point (years).

    Returns:
        Index: curve dates; columns: the grid. NaN where a date's contracts do not bracket a grid point (no
        extrapolation; nothing is borrowed from other dates).
    """
    grid = max_tau * np.arange(1, tenors + 1) / tenors
    points = curve_points(history, spec, max_tau + 1.0)  # contracts beyond max_tau bracket the last grid point
    seasonal = points["month"].map(premium).to_numpy(dtype=float) if premium is not None else 0.0
    points = points.assign(value=points["log_price"].to_numpy() - seasonal)
    rows = {}
    for day, group in points.groupby("base_date", sort=True):
        tau, val = group["tau"].to_numpy(), group["value"].to_numpy()
        inside = (grid >= tau[0]) & (grid <= tau[-1])
        rows[day] = np.where(inside, np.interp(grid, tau, val), np.nan) if len(tau) >= 2 else np.full(tenors, np.nan)
    return pd.DataFrame.from_dict(rows, orient="index", columns=grid).rename_axis("base_date")


def _pca(changes: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    values, vectors = np.linalg.eigh(np.corrcoef(changes.T))
    order = np.argsort(values)[::-1][:k]
    vectors = vectors[:, order]
    vectors *= np.sign(vectors[np.argmax(np.abs(vectors), axis=0), np.arange(k)])
    return vectors, values[order] / values.sum()


def seasonal_pca(
    history: pd.DataFrame,
    spec: ContractSpec,
    premium: pd.Series,
    tenors: int = 6,
    max_tau: float = 1.5,
    n_components: int = 3,
) -> PcaResult:
    """PCA of daily log changes on a constant-maturity grid, raw and with the seasonal premium removed.

    A fixed-maturity point moves through delivery months over time, so the seasonal premium contaminates its changes;
    removing ``s(m)`` before interpolating takes that out. Changes are between consecutive curve dates on the same
    grid point; only complete rows enter (correlation matrix).

    Args:
        history: Stored long format.
        spec: The product.
        premium: Premium per delivery month (e.g. :func:`seasonal_premium`'s).
        tenors: Grid points ``max_tau * g / tenors``.
        max_tau: Longest grid point (years; 1.5 by default so that a curve listed out to about two years brackets
            every grid point on every date).
        n_components: Components kept.

    Returns:
        The result; NaN with fewer complete rows than ``max(30, 5 * tenors)`` (logged).

    Raises:
        ConfigError: ``n_components`` outside 1..tenors, or ``tenors < 2``.
    """
    if tenors < 2 or not 1 <= n_components <= tenors:
        raise ConfigError(f"need tenors >= 2 and n_components in 1..tenors, got {tenors} and {n_components}")
    grid = max_tau * np.arange(1, tenors + 1) / tenors
    names = [f"pc{i}" for i in range(1, n_components + 1)]
    changes = {}
    for label, removed in (("raw", None), ("adjusted", premium)):
        levels = constant_maturity(history, spec, removed, tenors, max_tau)
        changes[label] = levels.diff().iloc[1:].dropna().to_numpy()
    n = min(len(c) for c in changes.values())
    flat = any(len(c) and (np.ptp(c, axis=0) <= 1e-12).any() for c in changes.values())
    if n < max(30, 5 * tenors) or flat:
        logger.warning("seasonal pca: %d complete row(s) of daily changes or a tenor that never moves; NaN result", n)
        nan_frame = pd.DataFrame(np.nan, index=grid, columns=names)
        nan_share = pd.Series(np.nan, index=names)
        return PcaResult(grid, nan_frame, nan_share, nan_frame.copy(), nan_share.copy(), n)
    out = {}
    for label, data in changes.items():
        vectors, share = _pca(data, n_components)
        out[label] = (pd.DataFrame(vectors, index=grid, columns=names), pd.Series(share, index=names))
    return PcaResult(grid, *out["raw"], *out["adjusted"], n)

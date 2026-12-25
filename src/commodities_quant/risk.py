"""Value at risk and expected shortfall of a book of futures and options on roots.

A :class:`Book` is a validated portfolio on a valuation date ``as_of``: futures and European options (Black-76),
quantities in the price unit's quantity (bushels, barrels, ...) scaled to the unit's major currency (``USc`` → 0.01
``US$``); all positions share one currency (no FX). Risk factors are the daily log returns of each root's front
continuous series (:func:`risk_returns`), so one factor per root. Scenarios move every forward of a root by the same
log return; options are revalued in full at ``t - horizon / 365`` with their vol unchanged (sticky strike).

Three methods return a :class:`RiskResult`: :func:`historical_var` (the last ``window`` dates, overlapping
``horizon``-day sums), :func:`parametric_var` (delta-normal) and :func:`monte_carlo_var` (Gaussian, full
revaluation). Losses are positive numbers. Too little data gives a NaN result with a note, never an exception.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.backend import array_module, resolve_device, to_numpy
from commodities_quant.backtest import BacktestResult
from commodities_quant.errors import ConfigError
from commodities_quant.options import DAYS_PER_YEAR, _black76, black76_greeks
from commodities_quant.special import norm_pdf, norm_ppf
from commodities_quant.surface import VolSurface
from commodities_quant.units import parse_price_unit

logger = logging.getLogger(__name__)

#: Required portfolio columns (``vol`` and ``rate`` optional).
PORTFOLIO_COLUMNS = ("underlying", "kind", "strike", "expiry", "quantity", "forward")
KINDS = ("F", "C", "P")
#: Fewest return dates for the parametric and Monte Carlo methods.
MIN_DATES = 30

#: Whether the recorded benchmark (``scripts/bench_options.py``) found the GPU faster for :func:`monte_carlo_var`.
#: 2026-12-20, idle RTX 5060 Ti: 100 000 paths x 210 positions CPU 50.97 s, GPU 1.97 s (x25.9, equal within 1e-9);
#: 10 000 paths x 30 positions CPU 0.49 s, GPU 0.05 s; futures-only books tie (about 1 ms).
MC_GPU_PAYS = True
#: Paths per random block; block ``b`` always uses the stream ``SeedSequence(seed, spawn_key=(b,))``.
MC_BLOCK = 65_536
#: Peak bytes of :func:`revalue` per scenario row and position (about 33 x 8 measured; margin included).
MC_BYTES_PER_POSITION = 8 * 40


@dataclass(frozen=True)
class Book:
    """A validated portfolio on its valuation date (arrays per position).

    Attributes:
        as_of: Valuation date.
        roots: Risk factors (roots), in first-seen order.
        root_idx: Index into ``roots`` of each position.
        is_future: Futures positions.
        is_call: Calls (options only).
        strike: Strikes (NaN for futures).
        t: Years to expiry at ``as_of`` (ACT/365, >= 0; 0 for futures).
        forward: Price today of the position's contract.
        quantity: Signed quantity times the currency scale of the root's price unit.
        sigma: Volatility (options; NaN for futures).
        rate: Continuously compounded rate.
        currency: The book's currency (ISO).
    """

    as_of: pd.Timestamp
    roots: tuple[str, ...]
    root_idx: np.ndarray
    is_future: np.ndarray
    is_call: np.ndarray
    strike: np.ndarray
    t: np.ndarray
    forward: np.ndarray
    quantity: np.ndarray
    sigma: np.ndarray
    rate: np.ndarray
    currency: str


@dataclass(frozen=True)
class RiskResult:
    """VaR and ES of a book (positive = loss), in the book's currency.

    Attributes:
        method: ``historical``, ``parametric`` or ``monte_carlo``.
        level: Confidence level.
        horizon: Days.
        var: Value at risk (NaN with too little data).
        es: Expected shortfall.
        n_scenarios: Scenarios (historical, Monte Carlo) or return dates (parametric).
        currency: ISO currency.
        as_of: Valuation date.
        note: Why the result is NaN, else empty.
    """

    method: str
    level: float
    horizon: int
    var: float
    es: float
    n_scenarios: int
    currency: str
    as_of: pd.Timestamp
    note: str = ""


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise ConfigError(f"level must be in (0, 1), got {level}")


def var_es(pnl: Any, level: float = 0.99) -> tuple[float, float]:
    """VaR and ES of a P&L sample: losses ``-pnl`` sorted, ``n_tail = ceil(n (1 - level))``.

    VaR is the ``n_tail``-th largest loss, ES the mean of the ``n_tail`` largest losses.

    Args:
        pnl: Array, Series, or a :class:`~commodities_quant.backtest.BacktestResult` (its ``net``); NaNs ignored.
        level: Confidence level in (0, 1); anything else is a ``ConfigError``.

    Returns:
        ``(var, es)``; NaN for an empty sample.
    """
    _check_level(level)
    values = pnl.frame["net"] if isinstance(pnl, BacktestResult) else pnl
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return math.nan, math.nan
    losses = np.sort(-arr)[::-1]
    n_tail = max(1, math.ceil(arr.size * (1.0 - level) - 1e-9))
    return float(losses[n_tail - 1]), float(losses[:n_tail].mean())


def validate_portfolio(frame: pd.DataFrame, source: str = "frame") -> pd.DataFrame:
    """Parse and check a portfolio (any bad row is a ``ConfigError``: a portfolio is configuration).

    Args:
        frame: Columns :data:`PORTFOLIO_COLUMNS`, optional ``vol``, ``rate``.
        source: Where the portfolio came from (for messages).

    Returns:
        The portfolio with parsed types.

    Raises:
        ConfigError: On a missing column, a bad kind, a non-numeric quantity, a forward <= 0, or an option without
            strike > 0 and expiry.
    """
    missing = [c for c in PORTFOLIO_COLUMNS if c not in frame.columns]
    if missing:
        raise ConfigError(f"portfolio {source} lacks column(s) {', '.join(missing)}")
    out = frame.copy()
    out["underlying"] = out["underlying"].astype(str).str.strip().str.upper()
    out["kind"] = out["kind"].astype(str).str.strip().str.upper()
    out["expiry"] = pd.to_datetime(out["expiry"], errors="coerce")
    for col in ("strike", "quantity", "forward", *(c for c in ("vol", "rate") if c in out.columns)):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    bad_kind = ~out["kind"].isin(KINDS)
    if bad_kind.any():
        raise ConfigError(
            f"portfolio {source}: kind must be one of {', '.join(KINDS)} (rows {list(out.index[bad_kind])})"
        )
    if not np.isfinite(out["quantity"]).all():
        raise ConfigError(f"portfolio {source}: every quantity must be a number")
    if not (out["forward"] > 0).all():
        raise ConfigError(f"portfolio {source}: every forward must be > 0")
    option = out["kind"] != "F"
    bad = option & (~(out["strike"] > 0) | out["expiry"].isna())
    if bad.any():
        raise ConfigError(f"portfolio {source}: options need a strike > 0 and an expiry (rows {list(out.index[bad])})")
    return out


def load_portfolio(path: Path) -> pd.DataFrame:
    """Read and validate a portfolio file (CSV or Parquet).

    Args:
        path: Columns :data:`PORTFOLIO_COLUMNS`, optional ``vol`` and ``rate``. A missing file, a missing column or a
            bad row is a ``ConfigError`` (a portfolio is configuration, not batch data).

    Returns:
        The portfolio with parsed types.

    Raises:
        ConfigError: If the file is missing or unreadable.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"portfolio file not found: {path}")
    try:
        frame = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read portfolio {path}: {exc}") from exc
    return validate_portfolio(frame, str(path))


def book(
    portfolio: pd.DataFrame,
    as_of: Any,
    units: Mapping[str, str],
    surfaces: Mapping[str, VolSurface] | None = None,
) -> Book:
    """Validate a portfolio and fix it on its valuation date.

    Args:
        portfolio: Columns :data:`PORTFOLIO_COLUMNS` (``vol``, ``rate`` optional).
        as_of: Valuation date.
        units: Root -> price unit (``USc/bu``); a root without one is a ``ConfigError``.
        surfaces: Root -> surface, for option rows without a finite ``vol`` (sticky strike); an option without
            either is a ``ConfigError``. Positions in several currencies are a ``ConfigError`` too.

    Returns:
        The book.

    Raises:
        ConfigError: On missing units, vols or mixed currencies.
    """
    frame = validate_portfolio(portfolio, "frame")
    as_of = pd.Timestamp(as_of)
    roots = tuple(dict.fromkeys(frame["underlying"]))
    missing = [r for r in roots if r not in units]
    if missing:
        raise ConfigError(f"no price unit for root(s) {', '.join(missing)}")
    parsed = {r: parse_price_unit(units[r]) for r in roots}
    currencies = sorted({u.currency for u in parsed.values()})
    if len(currencies) != 1:
        raise ConfigError(f"a book must be in one currency (no FX); got {', '.join(currencies)}")
    is_future = (frame["kind"] == "F").to_numpy()
    days = (frame["expiry"] - as_of).dt.days.to_numpy(dtype=float)
    t = np.where(is_future, 0.0, np.maximum(np.nan_to_num(days, nan=0.0), 0.0) / DAYS_PER_YEAR)
    sigma = frame["vol"].to_numpy(dtype=float) if "vol" in frame.columns else np.full(len(frame), np.nan)
    sigma = sigma.copy()
    for i in np.flatnonzero(~is_future & ~(np.isfinite(sigma) & (sigma > 0))):
        root = str(frame["underlying"].iloc[i])
        if surfaces is None or root not in surfaces:
            raise ConfigError(f"option row {i} on {root} has no vol and no surface")
        sigma[i] = float(surfaces[root].vol_at_strike(frame["strike"].iloc[i], t[i], frame["forward"].iloc[i]))
    rate = frame["rate"].fillna(0.0).to_numpy(dtype=float) if "rate" in frame.columns else np.zeros(len(frame))
    scale = np.array([parsed[r].scale for r in frame["underlying"]])
    return Book(
        as_of=as_of,
        roots=roots,
        root_idx=np.array([roots.index(r) for r in frame["underlying"]], dtype=np.int64),
        is_future=is_future,
        is_call=(frame["kind"] == "C").to_numpy(),
        strike=np.where(is_future, np.nan, frame["strike"].to_numpy(dtype=float)),
        t=t,
        forward=frame["forward"].to_numpy(dtype=float),
        quantity=frame["quantity"].to_numpy(dtype=float) * scale,
        sigma=np.where(is_future, np.nan, sigma),
        rate=rate,
        currency=currencies[0],
    )


def risk_returns(frames: Mapping[str, pd.DataFrame], as_of: Any, window: int = 500) -> pd.DataFrame:
    """Daily log returns ``log1p(ret)`` of each root on the dates where every root has one, up to ``as_of``.

    Args:
        frames: Root -> continuous series (``base_date``, ``ret``), e.g. :func:`continuous_series` output.
        as_of: Last date used.
        window: Keep the last ``window`` common dates (fewer available: all, logged).

    Returns:
        Date x root frame; dates dropped because a root had no finite return are counted and logged.
    """
    as_of = pd.Timestamp(as_of)
    cols: dict[str, pd.Series] = {}
    for root, frame in frames.items():
        series = pd.Series(frame["ret"].to_numpy(dtype=float), index=pd.DatetimeIndex(frame["base_date"]))
        last = series[series.index <= as_of].groupby(level=0).last()
        with np.errstate(divide="ignore", invalid="ignore"):  # ret <= -1 -> -inf / NaN, dropped below
            cols[root] = pd.Series(np.log1p(last.to_numpy()), index=last.index)
    table = pd.concat(cols, axis=1).sort_index()
    keep = pd.Series(np.isfinite(table.to_numpy(dtype=float)).all(axis=1), index=table.index)
    if (~keep).any():
        logger.warning("risk_returns: %d date(s) dropped (a root without a finite return)", int((~keep).sum()))
    table = table[keep]
    if len(table) < window:
        logger.warning("risk_returns: %d common date(s), fewer than the window %d", len(table), window)
    return table.tail(window)


def _scenario_returns(book_: Book, returns: pd.DataFrame, window: int) -> np.ndarray:
    missing = [r for r in book_.roots if r not in returns.columns]
    if missing:
        raise ConfigError(f"no returns for root(s) {', '.join(missing)}")
    table = returns.loc[returns.index <= book_.as_of, list(book_.roots)]
    finite = np.isfinite(table.to_numpy(dtype=float)).all(axis=1)
    if not finite.all():
        logger.warning("risk: %d date(s) without a finite return for every root dropped", int((~finite).sum()))
    return table[finite].tail(window).to_numpy(dtype=float)


def revalue(book_: Book, x: Any, horizon: int, xp: ModuleType) -> Any:
    """P&L of the book under log-return scenarios of its roots.

    Args:
        book_: The book.
        x: Scenarios ``(S, R)`` of log returns over the horizon (columns in ``book_.roots`` order).
        horizon: Days; options are revalued at ``max(t - horizon / 365, 0)``.
        xp: Array module (``x`` is moved to it).

    Returns:
        P&L per scenario, shape ``(S,)``, on ``xp``.
    """
    x = xp.asarray(x, dtype=xp.float64)
    f0 = xp.asarray(book_.forward)
    f1 = f0 * xp.exp(x[:, xp.asarray(book_.root_idx)])
    v0 = f0
    v1 = f1
    opt = np.flatnonzero(~book_.is_future)
    if opt.size:  # only option columns go through Black-76; a futures position is worth its forward
        k, t0, s, r, call = (
            xp.asarray(a[opt]) for a in (book_.strike, book_.t, book_.sigma, book_.rate, book_.is_call)
        )
        t1 = xp.maximum(t0 - horizon / DAYS_PER_YEAR, 0.0)
        fut = xp.asarray(book_.is_future)
        idx = xp.asarray(opt)
        v0 = xp.where(fut, f0, 0.0)
        v0[idx] = _black76(f0[idx], k, t0, s, r, call, xp, greeks=False)["price"]
        v1 = xp.where(fut, f1, 0.0)
        v1[:, idx] = _black76(f1[:, idx], k, t1, s, r, call, xp, greeks=False)["price"]
    return ((v1 - v0) * xp.asarray(book_.quantity)).sum(axis=1)


def _nan_result(method: str, book_: Book, level: float, horizon: int, n: int, note: str) -> RiskResult:
    logger.warning("%s VaR: %s", method, note)
    return RiskResult(method, level, horizon, math.nan, math.nan, n, book_.currency, book_.as_of, note)


def _result(method: str, book_: Book, level: float, horizon: int, n: int, var: float, es: float) -> RiskResult:
    """The result, or a NaN result with a note when the estimate is not finite (overflowing scenarios)."""
    if not (math.isfinite(var) and math.isfinite(es)):
        return _nan_result(method, book_, level, horizon, n, "non-finite P&L in the scenarios (returns too large?)")
    return RiskResult(method, level, horizon, var, es, n, book_.currency, book_.as_of)


def historical_var(
    book_: Book, returns: pd.DataFrame, level: float = 0.99, horizon: int = 1, window: int = 500
) -> RiskResult:
    """Historical VaR/ES: full revaluation on overlapping ``horizon``-day sums of the last ``window`` dates.

    Args:
        book_: The book.
        returns: Date x root log returns (:func:`risk_returns`); dates after ``as_of`` are ignored.
        level: Confidence level in (0, 1).
        horizon: Days (>= 1).
        window: Daily dates used (``window - horizon + 1`` scenarios).

    Returns:
        The result; NaN with a note below ``ceil(1 / (1 - level))`` scenarios.
    """
    _check_level(level)
    x = _scenario_returns(book_, returns, window)
    n = x.shape[0] - horizon + 1
    need = math.ceil(1.0 / (1.0 - level) - 1e-9)
    if n < need:
        return _nan_result(
            "historical", book_, level, horizon, max(n, 0), f"needs at least {need} scenarios, has {max(n, 0)}"
        )
    csum = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    scen = csum[horizon:] - csum[:-horizon]
    with np.errstate(over="ignore", invalid="ignore"):
        var, es = var_es(revalue(book_, scen, horizon, np), level)
    return _result("historical", book_, level, horizon, n, var, es)


def _dollar_deltas(book_: Book) -> np.ndarray:
    delta = black76_greeks(book_.forward, book_.strike, book_.t, book_.sigma, book_.rate, is_call=book_.is_call,
                           device="cpu")["delta"]  # fmt: skip
    delta = np.where(book_.is_future, 1.0, delta)
    return np.bincount(book_.root_idx, weights=book_.quantity * delta * book_.forward, minlength=len(book_.roots))


def parametric_var(
    book_: Book, returns: pd.DataFrame, level: float = 0.99, horizon: int = 1, window: int = 500
) -> RiskResult:
    """Delta-normal VaR/ES: dollar deltas against the sample covariance (ddof 1) of the last ``window`` dates.

    ``sigma = sqrt(horizon d' S d)``; VaR = ``z sigma``, ES = ``sigma phi(z) / (1 - level)`` (mean 0).

    Args:
        book_: The book.
        returns: Date x root log returns; dates after ``as_of`` are ignored.
        level: Confidence level in (0, 1).
        horizon: Days.
        window: Dates used.

    Returns:
        The result (``n_scenarios`` = dates); NaN with a note below :data:`MIN_DATES` dates.
    """
    _check_level(level)
    x = _scenario_returns(book_, returns, window)
    n = x.shape[0]
    if n < MIN_DATES:
        return _nan_result("parametric", book_, level, horizon, n, f"needs at least {MIN_DATES} dates, has {n}")
    cov = np.atleast_2d(np.cov(x.T, ddof=1))
    d = _dollar_deltas(book_)
    sigma = math.sqrt(max(float(d @ cov @ d) * horizon, 0.0))
    z = float(norm_ppf(np.array(level), np))
    var = z * sigma
    es = sigma * float(norm_pdf(np.array(z), np)) / (1.0 - level)
    return _result("parametric", book_, level, horizon, n, var, es)


def _sqrt_cov(cov: np.ndarray) -> np.ndarray:
    """``A`` with ``A A' = cov``: Cholesky, or an eigen square root (negative eigenvalues clipped) when that fails."""
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        logger.warning("monte carlo: covariance not positive definite; eigen square root (negative eigenvalues -> 0)")
        w, v = np.linalg.eigh(cov)
        return v * np.sqrt(np.maximum(w, 0.0))


def _scenario_block(a: np.ndarray, seed: int, block: int, size: int) -> np.ndarray:
    """Gaussian scenarios ``z A'`` of one block: host PCG64 stream of ``SeedSequence(seed, spawn_key=(block,))``.

    The stream depends only on ``(seed, block)``, so results do not depend on chunking, memory or device.
    """
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(block,))))
    return rng.standard_normal((size, a.shape[0])) @ a.T


def monte_carlo_var(
    book_: Book,
    returns: pd.DataFrame,
    level: float = 0.99,
    horizon: int = 1,
    window: int = 500,
    n_paths: int = 100_000,
    seed: int = 0,
    device: str | None = None,
    max_bytes: int = 2**28,
) -> RiskResult:
    """Monte Carlo VaR/ES: Gaussian log returns with the sample covariance x ``horizon``, full revaluation.

    Paths come in blocks of :data:`MC_BLOCK` drawn on the host (see :func:`_scenario_block`), are revalued on
    ``xp`` and reduced on the host: the result is identical for any ``max_bytes`` and equal on CPU and GPU to
    rounding (1e-9 relative).

    Args:
        book_: The book.
        returns: Date x root log returns; dates after ``as_of`` are ignored.
        level: Confidence level in (0, 1).
        horizon: Days.
        window: Dates of the covariance.
        n_paths: Paths (>= 1; anything else is a ``ConfigError``).
        seed: Seed of the random streams.
        device: ``"cpu"``, ``"gpu"``, ``"auto"``; None = ``"auto"`` if :data:`MC_GPU_PAYS` else ``"cpu"``.
        max_bytes: Memory budget of one revaluation call (rows of a block are revalued in slices that fit).

    Returns:
        The result; NaN with a note below :data:`MIN_DATES` dates.

    Raises:
        ConfigError: If ``n_paths < 1`` or ``seed < 0``.
    """
    _check_level(level)
    if n_paths < 1:
        raise ConfigError(f"n_paths must be >= 1, got {n_paths}")
    if seed < 0:
        raise ConfigError(f"seed must be >= 0, got {seed}")
    x = _scenario_returns(book_, returns, window)
    if x.shape[0] < MIN_DATES:
        n = x.shape[0]
        return _nan_result("monte_carlo", book_, level, horizon, n, f"needs at least {MIN_DATES} dates, has {n}")
    a = _sqrt_cov(np.atleast_2d(np.cov(x.T, ddof=1)) * horizon)
    xp = array_module(resolve_device(device, gpu_pays=MC_GPU_PAYS))
    # revalue keeps about MC_BYTES_PER_POSITION bytes per path and position alive (measured with tracemalloc)
    rows = max(1, max_bytes // (8 * a.shape[0] + MC_BYTES_PER_POSITION * len(book_.forward)))
    parts = []
    for b in range(math.ceil(n_paths / MC_BLOCK)):
        scen = _scenario_block(a, seed, b, min(MC_BLOCK, n_paths - b * MC_BLOCK))
        for i in range(0, scen.shape[0], rows):  # rows are independent: chunking never changes a result
            with np.errstate(over="ignore", invalid="ignore"):
                parts.append(to_numpy(revalue(book_, scen[i : i + rows], horizon, xp)))
    var, es = var_es(np.concatenate(parts), level)
    return _result("monte_carlo", book_, level, horizon, n_paths, var, es)

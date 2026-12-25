"""Orchestration shared by the command line and the HTTP API.

Each function takes :class:`~commodities_quant.config.Settings` and plain arguments, loads the stored data it needs
and calls the library; it never prints and never touches HTTP. Absent stored data that a call names raises
:class:`~commodities_quant.errors.DataNotFoundError` (messages name the root, spread or date, never a path). A
computation that has data but yields nothing returns an empty frame or a NaN result: the shells decide how to report
it. ``start`` / ``end`` slice a result after it is computed on the full history.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from commodities_quant.backtest import BacktestResult, backtest
from commodities_quant.carry import roll_yield
from commodities_quant.cointegration import (
    HEDGE_METHODS,
    JOHANSEN_MAX_SERIES,
    CointTest,
    HedgeResult,
    JohansenResult,
    hedge_ratio,
    johansen,
    phillips_ouliaris,
)
from commodities_quant.config import Settings
from commodities_quant.continuous import continuous_series
from commodities_quant.contracts import MONTH_CODES
from commodities_quant.curve_seasonality import BASES, seasonal_premium, sorensen
from commodities_quant.deseasonalize import (
    MAX_HARMONICS,
    by_month,
    harmonic_seasonal,
    mstl,
    season_verdict,
    seasonality_tests,
    unobserved_seasonal,
)
from commodities_quant.errors import ConfigError, DataNotFoundError, DependencyError
from commodities_quant.execution import executable_positions, execution_costs, limit_locked, lock_positions
from commodities_quant.leadlag import CcfResult, GrangerResult, HyResult, cross_correlation, granger, hayashi_yoshida
from commodities_quant.model_services import MLRun, RegimeRun, WindowRule, ml_report, regime_report
from commodities_quant.option_models import TREE_STEPS
from commodities_quant.options import attach_forwards, implied_vols, validate_quotes
from commodities_quant.panel import AssetPanel, asset_panel
from commodities_quant.paper_services import (  # ruff: ignore[unused-import] - part of this module's API
    PaperAccount,
    PaperRun,
    PaperStatus,
    paper_account,
    paper_init,
    paper_resume,
    paper_run,
    paper_status,
)
from commodities_quant.parameters import configured
from commodities_quant.performance import PerformanceStats, performance
from commodities_quant.portfolio import WEIGHTS, apply_limits, buffer as no_trade_band, portfolio_positions
from commodities_quant.public_services import (  # ruff: ignore[unused-import] - part of this module's API
    COT_SIGNALS,
    INVENTORY_SIGNAL,
    PUBLIC_SOURCES,
    InventoryRun,
    PublicRun,
    WeatherRun,
    cot_frame,
    cot_score,
    enso_frame,
    fetch_public,
    inventory_run,
    inventory_score,
    key_status,
    public_store,
    weather_run,
)
from commodities_quant.risk import (
    Book,
    RiskResult,
    book,
    historical_var,
    monte_carlo_var,
    parametric_var,
    risk_returns,
    validate_portfolio,
)
from commodities_quant.risk_models import (
    GARCH_DISTS,
    TailRisk,
    christoffersen_cc,
    christoffersen_independence,
    evt_var,
    fhs_var,
    garch_t_var,
    historical_tail,
    kupiec_pof,
    normal_tail,
    rolling_var,
    var_exceptions,
)
from commodities_quant.seasonality import seasonal_profile
from commodities_quant.signals import (
    carry_signal,
    cs_rank,
    idio_vol,
    momentum,
    seasonal_signal,
    skewness,
    trend_ensemble,
    ts_sign,
    value,
    vol_target,
)
from commodities_quant.spreads import SpreadSpec, spread_series
from commodities_quant.stats import CointResult, engle_granger
from commodities_quant.storage import load_frame, load_history
from commodities_quant.surface import VolSurface, vol_surface
from commodities_quant.sweep import momentum_sweep, sweep_returns
from commodities_quant.unitroot import unit_root, verdict
from commodities_quant.universe import SurvivorshipBias, load_universe, members, survivors, survivorship_bias
from commodities_quant.validation import ValidationReport, validate_trials
from commodities_quant.vendor_services import PAID_SOURCE, PaidFetch, fetch_paid, paid_provider  # ruff: ignore[unused-import] - part of this module's API
from commodities_quant.vintages import RevisionStats, as_of, load_vintages, revision_stats


@dataclass(frozen=True)
class CurveView:
    """The curve of one date.

    Attributes:
        root: Product root.
        base_date: Curve date.
        unit: Price unit.
        currency: ISO currency.
        rows: ``contract, maturity, last_price`` (stored history) or ``position, contract, maturity, price, source``
            (backfill), sorted along the curve.
    """

    root: str
    base_date: pd.Timestamp
    unit: str
    currency: str
    rows: pd.DataFrame


@dataclass(frozen=True)
class SeasonalView:
    """A seasonal profile and what it profiles.

    Attributes:
        label: ``"spread <name> pnl"`` or ``"<ROOT> log returns"``.
        unit: The series' unit (``"log"`` for a root).
        profile: :func:`~commodities_quant.seasonality.seasonal_profile` output.
    """

    label: str
    unit: str
    profile: pd.DataFrame


def instruments_table(settings: Settings) -> pd.DataFrame:
    """The configured instruments, one row per root, sorted.

    Args:
        settings: Configuration.

    Returns:
        Columns ``root, name, exchange, months, unit, currency, providers, backfill``.
    """
    return pd.DataFrame(
        [
            {
                "root": s.root,
                "name": s.name,
                "exchange": s.exchange,
                "months": "".join(MONTH_CODES[m] for m in s.months),
                "unit": s.unit,
                "currency": s.currency,
                "providers": ", ".join(s.providers),
                "backfill": s.backfill,
            }
            for s in sorted(settings.instruments.values(), key=lambda s: s.root)
        ]
    )


def spreads_table(settings: Settings) -> pd.DataFrame:
    """The configured spreads, one row per name, sorted.

    Args:
        settings: Configuration.

    Returns:
        Columns ``name, title, unit, legs, driver cycle``.
    """

    def legs(s: SpreadSpec) -> str:
        return ", ".join(
            f"{leg.qty:+g} {leg.unit} {leg.root}" + (f" (+{leg.offset})" if leg.offset else "") for leg in s.legs
        )

    return pd.DataFrame(
        [
            {
                "name": s.name,
                "title": s.title,
                "unit": s.unit,
                "legs": legs(s),
                "driver cycle": "".join(MONTH_CODES[m] for m in s.driver.roll_cycle),
            }
            for s in sorted(settings.spreads.values(), key=lambda s: s.name)
        ]
    )


def _window(frame: pd.DataFrame, start: Any = None, end: Any = None) -> pd.DataFrame:
    """Rows with ``start <= base_date <= end`` (either bound optional), index reset."""
    if start is None and end is None:
        return frame
    keep = pd.Series(True, index=frame.index)
    if start is not None:
        keep &= frame["base_date"] >= pd.Timestamp(start)
    if end is not None:
        keep &= frame["base_date"] <= pd.Timestamp(end)
    return frame[keep].reset_index(drop=True)


def stored_history(settings: Settings, root: str, frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """The stored history of ``root`` (or ``frame`` when given, e.g. a file the CLI read).

    Args:
        settings: Configuration.
        root: Product root (any case; unknown -> ``ContractError``).
        frame: Use this history instead of the stored one.

    Returns:
        The history.

    Raises:
        DataNotFoundError: If the history is missing, unreadable or empty.
    """
    spec = settings.spec(root)
    history = frame if frame is not None else load_history(settings.history_path(spec.root))
    if history is None or history.empty:
        raise DataNotFoundError(f"no stored history for {spec.root} (fetch it first)")
    return history


def history(settings: Settings, root: str, start: Any = None, end: Any = None) -> pd.DataFrame:
    """The stored history of ``root`` sliced to ``[start, end]``.

    Args:
        settings: Configuration.
        root: Product root.
        start: First date kept.
        end: Last date kept.

    Returns:
        The history rows (raises ``DataNotFoundError`` when nothing is stored).
    """
    return _window(stored_history(settings, root), start, end)


def curve(
    settings: Settings, root: str, date: Any = None, backfilled: bool = False, frame: pd.DataFrame | None = None
) -> CurveView:
    """The curve of one date from the stored history (or backfill) of a root.

    Args:
        settings: Configuration.
        root: Product root.
        date: Curve date, matched exactly; None = the latest.
        backfilled: Read the constant-position backfill instead of the history.
        frame: Use this frame instead of the stored file.

    Returns:
        The curve.

    Raises:
        DataNotFoundError: If the file is missing or has no rows on ``date``.
    """
    spec = settings.spec(root)
    if frame is None:
        frame = load_frame(settings.backfill_path(spec.root) if backfilled else settings.history_path(spec.root))
    if frame.empty or "base_date" not in frame.columns:
        kind = "backfill" if backfilled else "history"
        raise DataNotFoundError(f"no stored {kind} for {spec.root}")
    stamp = pd.Timestamp(date) if date is not None else pd.Timestamp(frame["base_date"].max())
    rows = frame.loc[frame["base_date"] == stamp]
    if rows.empty:
        raise DataNotFoundError(f"no {spec.root} curve on {stamp.date()}")
    if "position" in rows.columns:
        rows = rows.sort_values("position").loc[:, ["position", "contract", "maturity", "price", "source"]]
    else:
        rows = rows.sort_values(["maturity", "contract"]).loc[:, ["contract", "maturity", "last_price"]]
    return CurveView(spec.root, stamp, spec.unit, spec.currency, rows.reset_index(drop=True))


@configured("continuous")
def continuous(
    settings: Settings,
    root: str,
    depth: int = 1,
    start: Any = None,
    end: Any = None,
    frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """:func:`~commodities_quant.continuous.continuous_series` of the stored history, sliced to ``[start, end]``.

    Args:
        settings: Configuration.
        root: Product root.
        depth: Roll-cycle depth.
        start: First date kept.
        end: Last date kept.
        frame: Use this history instead of the stored one.

    Returns:
        The continuous series.
    """
    spec = settings.spec(root)
    return _window(continuous_series(stored_history(settings, root, frame), spec, depth=depth), start, end)


@configured("carry")
def carry(
    settings: Settings,
    root: str,
    near: int = 1,
    far: int = 2,
    start: Any = None,
    end: Any = None,
    frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """:func:`~commodities_quant.carry.roll_yield` of the stored history, sliced to ``[start, end]``.

    Args:
        settings: Configuration.
        root: Product root.
        near: Near contract's roll-cycle depth.
        far: Far contract's roll-cycle depth.
        start: First date kept.
        end: Last date kept.
        frame: Use this history instead of the stored one.

    Returns:
        The roll yields.
    """
    spec = settings.spec(root)
    return _window(roll_yield(stored_history(settings, root, frame), spec, near=near, far=far), start, end)


def spread_histories(settings: Settings, spec: SpreadSpec) -> dict[str, pd.DataFrame]:
    """Stored histories of a spread's legs.

    Args:
        settings: Configuration.
        spec: The spread.

    Returns:
        Root -> history.

    Raises:
        DataNotFoundError: If a leg has no stored history.
    """
    histories = {}
    for root in dict.fromkeys(leg.root for leg in spec.legs):
        history = load_history(settings.history_path(root))
        if history.empty:
            raise DataNotFoundError(f"no stored history for {root}, a leg of {spec.name} (fetch it first)")
        histories[root] = history
    return histories


@configured("spread")
def spread(settings: Settings, name: str, depth: int = 1, start: Any = None, end: Any = None) -> pd.DataFrame:
    """:func:`~commodities_quant.spreads.spread_series` of a configured spread, sliced to ``[start, end]``.

    Args:
        settings: Configuration.
        name: Spread name (unknown -> ``ConfigError``).
        depth: Driver roll-cycle depth.
        start: First date kept.
        end: Last date kept.

    Returns:
        The spread series.
    """
    spec = settings.spread(name)
    return _window(spread_series(spread_histories(settings, spec), spec, depth=depth), start, end)


@configured("seasonal")
def seasonal(
    settings: Settings, target: str, by: str = "month", depth: int = 1, frame: pd.DataFrame | None = None
) -> SeasonalView:
    """Seasonal profile of a spread's pnl or of a root's front continuous log returns.

    Args:
        settings: Configuration.
        target: A spread name or a root.
        by: ``month``, ``week`` or ``dayofyear``.
        depth: Roll-cycle depth of the series.
        frame: For a root, use this history instead of the stored one.

    Returns:
        The profile (empty when the series has no finite value).
    """
    if target.strip().lower() in settings.spreads:
        spec = settings.spread(target)
        series = spread(settings, target, depth=depth).set_index("base_date")["pnl"]
        label, unit = f"spread {spec.name} pnl", spec.unit
    else:
        root = settings.spec(target).root
        rets = continuous(settings, root, depth=depth, frame=frame).set_index("base_date")["ret"]
        series = pd.Series(np.log1p(rets.to_numpy(dtype=float)), index=rets.index)
        label, unit = f"{root} log returns", "log"
    if series.isna().all():
        return SeasonalView(label, unit, pd.DataFrame())
    return SeasonalView(label, unit, seasonal_profile(series, by=by))


# --- backtests and sweeps --------------------------------------------------------------------------------------------

SIGNALS = (
    "momentum",
    "carry",
    "value",
    "seasonal",
    "skewness",
    "idio_vol",
    "trend",
    *COT_SIGNALS,
    INVENTORY_SIGNAL,
    "ml",
)
#: Panel-only factors, positioned by :func:`factor_positions` instead of a sign.
FACTORS = ("skewness", "idio_vol", "trend")
#: Features of :func:`ml_run` read from the stores, besides the trailing returns.
ML_FEATURES = ("carry", *COT_SIGNALS, INVENTORY_SIGNAL)


@dataclass(frozen=True)
class AssetFrames:
    """Series of the requested assets.

    Attributes:
        frames: Asset -> continuous series (roots) or spread series (spreads).
        yields: Root -> roll yields (for the carry signal).
        spread_names: Which assets are spreads (cost 0).
        skipped: Asset -> why it was left out (no stored data).
    """

    frames: dict[str, pd.DataFrame]
    yields: dict[str, pd.DataFrame]
    spread_names: frozenset[str]
    skipped: dict[str, str]


@dataclass(frozen=True)
class BacktestRun:
    """A backtest over stored data.

    Attributes:
        result: The backtest (None when no asset has data).
        stats: Its performance statistics (None likewise).
        assets: Assets in the panel, in request order.
        skipped: Asset -> why it was left out.
    """

    result: BacktestResult | None
    stats: PerformanceStats | None
    assets: list[str]
    skipped: dict[str, str]


@dataclass(frozen=True)
class SweepRun:
    """A momentum sweep over stored data.

    Attributes:
        table: :func:`~commodities_quant.sweep.momentum_sweep` output (empty when no asset has data).
        assets: Assets in the panel.
        skipped: Asset -> why it was left out.
    """

    table: pd.DataFrame
    assets: list[str]
    skipped: dict[str, str]


def _check_depth(depth: int) -> None:
    if depth < 1:
        raise ConfigError(f"depth must be >= 1, got {depth}")


def asset_frames(settings: Settings, assets: list[str], depth: int = 1) -> AssetFrames:
    """Continuous series of roots and spread series of spreads, from the stored histories.

    Args:
        settings: Configuration.
        assets: Roots and/or spread names (an unknown name is a ``ContractError``).
        depth: Roll-cycle depth of every series.

    Returns:
        The series; an asset without stored data is skipped (with its reason), never an error.
    """
    _check_depth(depth)
    frames: dict[str, pd.DataFrame] = {}
    yields: dict[str, pd.DataFrame] = {}
    spread_names: set[str] = set()
    skipped: dict[str, str] = {}
    for asset in assets:
        if asset.strip().lower() in settings.spreads:
            spec = settings.spread(asset)
            try:
                frames[spec.name] = spread_series(spread_histories(settings, spec), spec, depth=depth)
            except DataNotFoundError as exc:
                skipped[spec.name] = str(exc)
                continue
            spread_names.add(spec.name)
            continue
        root = settings.spec(asset).root
        try:
            history = stored_history(settings, root)
        except DataNotFoundError as exc:
            skipped[root] = str(exc)
            continue
        frames[root] = continuous_series(history, settings.spec(root), depth=depth)
        yields[root] = roll_yield(history, settings.spec(root))
    return AssetFrames(frames, yields, frozenset(spread_names), skipped)


def _score(
    name: str, panel: AssetPanel, yields: dict[str, pd.DataFrame], lookback: int, skip: int, by: str, min_years: int
) -> pd.DataFrame:
    scores = {
        "momentum": lambda: momentum(panel, lookback, skip),
        "value": lambda: value(panel, lookback),
        "carry": lambda: carry_signal(yields, panel, window=lookback),
        "seasonal": lambda: seasonal_signal(panel, by=by, min_years=min_years),
    }
    return scores[name]()


def _window_rule(settings: Settings) -> WindowRule:
    return WindowRule(**settings.parameters["model_window"])


def _trend_options(settings: Settings) -> dict[str, Any]:
    """Arguments of :func:`trend_ensemble` from ``[parameters.trend]``."""
    given = dict(settings.parameters["trend"])
    fast, slow = given.pop("fast"), given.pop("slow")
    if len(fast) != len(slow):
        raise ConfigError(f"parameters.trend: fast and slow need the same length, got {len(fast)} and {len(slow)}")
    return {"speeds": tuple(zip(fast, slow, strict=True)), **given}


def factor_signal(name: str, panel: AssetPanel, window: int, trend: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """The sizing-neutral signal of a panel-only factor: ``trend`` the forecast over 10, the others ranked.

    ``skewness`` and ``idio_vol`` are ranked across assets (their scores are never signed: ``idio_vol`` is always
    ``<= 0``, so a sign rule would be "short everything"); ``trend`` keeps the forecast size (``forecast / 10``).

    Args:
        name: ``skewness``, ``idio_vol`` or ``trend``.
        panel: The assets.
        window: Score window (rows); ignored by ``trend``.
        trend: Other arguments of :func:`trend_ensemble`.

    Returns:
        Signal frame on the panel.
    """
    if name == "trend":
        return trend_ensemble(panel, **(trend or {})).forecast / 10.0
    return cs_rank(skewness(panel, window) if name == "skewness" else idio_vol(panel, window), panel)


def factor_positions(
    name: str,
    panel: AssetPanel,
    window: int,
    target: float,
    vol_window: int,
    trend: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Vol-targeted positions of a panel-only factor (see :func:`factor_signal`).

    Args:
        name: ``skewness``, ``idio_vol`` or ``trend``.
        panel: The assets.
        window: Score window (rows); ignored by ``trend``.
        target: Annual volatility per asset.
        vol_window: Volatility window (rows).
        trend: Other arguments of :func:`trend_ensemble`.

    Returns:
        Position frame on the panel.
    """
    return vol_target(factor_signal(name, panel, window, trend), panel, target=target, window=vol_window)


def _costs(panel: AssetPanel, spread_names: frozenset[str], cost_bps: float) -> dict[str, float]:
    """Roots pay ``cost_bps`` of notional per unit traded; spreads 0."""
    return {a: 0.0 if a in spread_names else cost_bps * 1e-4 for a in panel.pnl.columns}


def _check_book_options(sizing: str, buffer: float, max_gross: float | None, limit_pct: float | None) -> None:
    if sizing != "per_asset" and sizing not in WEIGHTS:
        raise ConfigError(f"unknown sizing {sizing!r}; expected one of per_asset, {', '.join(WEIGHTS)}")
    if not 0.0 <= buffer < 1.0 or (max_gross is not None and not max_gross > 0):
        raise ConfigError(f"need 0 <= buffer < 1 (the band) and max_gross > 0; got {buffer}, {max_gross}")
    if limit_pct is not None and not limit_pct > 0:
        raise ConfigError(f"limit_pct must be > 0, got {limit_pct}")


def _signal_score(
    settings: Settings, data: AssetFrames, panel: AssetPanel, name: str, window: int, skip: int, by: str, min_years: int
) -> pd.DataFrame | None:
    """The score of any signal; None for the panel factors, which are turned into positions directly."""
    if name in FACTORS:
        return None
    if name in COT_SIGNALS:
        return cot_score(settings, panel, name, window)
    if name == INVENTORY_SIGNAL:
        return inventory_score(settings, panel, window)
    if name == "ml":
        own = settings.parameters["ml"]
        extra = _ml_features(settings, panel, data.yields, own["features"])
        rule = _window_rule(settings)
        return ml_report(panel, extra, own["horizon"], window or None, own["step"], own["alpha"], rule=rule).pred
    return _score(name, panel, data.yields, window, skip, by, min_years)


def _tradable(
    positions: pd.DataFrame,
    panel: AssetPanel,
    spread_names: frozenset[str],
    max_gross: float | None,
    limit_pct: float | None,
) -> pd.DataFrame:
    """Targets inside the gross limit and, with ``limit_pct``, unchanged on the roots' limit days."""
    if limit_pct is None:
        return positions if max_gross is None else apply_limits(positions, panel, max_gross=max_gross)
    locked = limit_locked(panel, {a: limit_pct for a in panel.pnl.columns if a not in spread_names})
    if max_gross is None:
        return lock_positions(positions, locked, panel.traded)
    return executable_positions(positions, panel, locked, max_gross)


@configured("backtest")
def signal_positions(
    settings: Settings,
    signal: str,
    assets: list[str],
    lookback: int | None = None,
    skip: int = 21,
    target: float = 0.10,
    vol_window: int = 60,
    by: str = "month",
    min_years: int = 3,
    depth: int = 1,
    sizing: str = "per_asset",
    cov_window: int = 252,
    buffer: float = 0.0,
    flip: bool = False,
) -> tuple[pd.DataFrame | None, AssetPanel | None, AssetFrames]:
    """Target positions of a signal decided at each close, before limits and costs.

    Args:
        settings: Configuration.
        signal: One of :data:`SIGNALS`.
        assets: Roots and/or spread names.
        lookback: See :func:`backtest_run`, as the arguments below.
        skip: Momentum: most recent rows left out.
        target: Annual volatility per asset or of the book.
        vol_window: Volatility window (rows).
        by: Seasonal bucket.
        min_years: Seasonal: earlier years required.
        depth: Roll-cycle depth of every series.
        sizing: ``per_asset`` or a :func:`portfolio_positions` method.
        cov_window: Covariance window (rows).
        buffer: No-trade band.
        flip: Opposite sign.

    Returns:
        ``(positions, panel, data)``; the first two are None when no asset has a price.

    Raises:
        ConfigError: If the signal or ``sizing`` is unknown or a parameter is invalid.
    """
    name = signal.strip().lower()
    if name not in SIGNALS:
        raise ConfigError(f"unknown signal {signal!r}; expected one of {', '.join(SIGNALS)}")
    _check_book_options(sizing, buffer, None, None)
    data = asset_frames(settings, assets, depth)
    if not data.frames:
        return None, None, data
    panel = asset_panel(data.frames)
    if panel.pnl.empty:  # series exist but no row has a price (e.g. a depth beyond the stored contracts)
        return None, None, data
    window = lookback if lookback is not None else settings.parameters["lookback"][name]
    score = _signal_score(settings, data, panel, name, window, skip, by, min_years)
    if sizing != "per_asset":
        sig = factor_signal(name, panel, window, _trend_options(settings)) if score is None else ts_sign(score)
        positions = portfolio_positions(sig, panel, sizing, target, cov_window)
    elif score is None:
        positions = factor_positions(name, panel, window, target, vol_window, _trend_options(settings))
    else:
        positions = vol_target(ts_sign(score), panel, target=target, window=vol_window)
    if flip:
        positions = -positions
    if buffer > 0:
        positions = no_trade_band(positions, buffer)
    return positions, panel, data


@configured("backtest")
def backtest_run(
    settings: Settings,
    signal: str,
    assets: list[str],
    lookback: int | None = None,
    skip: int = 21,
    target: float = 0.10,
    vol_window: int = 60,
    cost_bps: float = 2.0,
    by: str = "month",
    min_years: int = 3,
    depth: int = 1,
    sizing: str = "per_asset",
    cov_window: int = 252,
    buffer: float = 0.0,
    max_gross: float | None = None,
    roll_days: int = 1,
    roll_cost: float = 1.0,
    limit_pct: float | None = None,
    slip_sigma: float = 0.0,
    flip: bool = False,
) -> BacktestRun:
    """Backtest vol-targeted sign positions of a signal over roots and spreads.

    Args:
        settings: Configuration.
        signal: One of :data:`SIGNALS` (``trend`` is the Carver EWMAC ensemble forecast; ``idio_vol`` needs two roots;
            ``hedging`` and ``speculative`` are the COT pressures and need ``fetch-data cot``; ``inventory`` is long
            when US stocks are low for the season and needs ``fetch-data eia``; ``ml`` is the ridge
            prediction of :func:`ml_run`, flat before its first out-of-sample row).
        assets: Roots and/or spread names.
        lookback: Signal window (default: ``[parameters.lookback]`` of the configuration, by signal): rows, but weeks
            for the COT signals, years for ``inventory`` and training rows for ``ml`` (0 = automatic).
        skip: Momentum: most recent rows left out.
        target: Annual volatility per asset (``per_asset``) or of the whole book (any other ``sizing``).
        vol_window: Volatility window (rows).
        cost_bps: Cost per unit of notional traded, roots (bp); spreads cost 0.
        by: Seasonal bucket.
        min_years: Seasonal: earlier years required.
        depth: Roll-cycle depth of every series.
        sizing: ``per_asset`` (each asset to ``target``, split by count) or a :func:`portfolio_positions` method
            (``equal``, ``inverse_vol``, ``risk_parity``, ``hrp``) that sizes the book to ``target`` using the
            Ledoit-Wolf covariance of the trailing ``cov_window`` rows.
        cov_window: Covariance window (rows), for the portfolio sizings.
        buffer: No-trade band, relative to the target position (0 = off).
        max_gross: Largest ``sum |position|`` as a multiple of capital (None = no limit).
        roll_days: Rows over which each roll trade is spread (1 = on the roll row).
        roll_cost: Factor on the cost of the roll leg (a calendar spread costs less than two outrights).
        limit_pct: Daily limit of the roots as a return (e.g. 0.07): on a limit-move day the position cannot change.
        slip_sigma: Slippage per unit traded, as a share of the trailing daily volatility (settlement vs close).
        flip: Trade the opposite sign of the signal. The literature disagrees on the sign of the COT signals.

    Returns:
        The run (``result`` None when no asset has data). An unknown signal or ``sizing`` or an invalid parameter is a
        ``ConfigError``.
    """
    _check_book_options(sizing, buffer, max_gross, limit_pct)
    positions, panel, data = signal_positions(
        settings,
        signal,
        assets,
        lookback,
        skip,
        target,
        vol_window,
        by,
        min_years,
        depth,
        sizing,
        cov_window,
        buffer,
        flip,
    )
    if panel is None or positions is None:
        return BacktestRun(None, None, [], data.skipped)
    positions = _tradable(positions, panel, data.spread_names, max_gross, limit_pct)
    costs: Any = _costs(panel, data.spread_names, cost_bps)
    if slip_sigma:
        costs = execution_costs(panel, costs, slip_sigma=slip_sigma)
    result = backtest(positions, panel, costs, roll_days=roll_days, roll_cost=roll_cost)
    return BacktestRun(result, performance(result), list(map(str, panel.pnl.columns)), data.skipped)


@configured("regime")
def regime_run(
    settings: Settings,
    asset: str,
    n_states: int = 2,
    fit_rows: int | None = None,
    k: float = 0.5,
    h: float = 5.0,
    depth: int = 1,
) -> RegimeRun:
    """Volatility regimes (HMM) and mean shifts (CUSUM) of a stored root or spread.

    Args:
        settings: Configuration.
        asset: Root or spread name.
        n_states: Hidden states (2 to 4).
        fit_rows: Rows the HMM is fitted on, from the first (default: 756, or half of a short history).
        k: CUSUM allowance in standard deviations.
        h: CUSUM threshold in standard deviations.
        depth: Roll-cycle depth of the series.

    Returns:
        The run. Its probabilities use data up to each row; the rows of the fit window are flagged in-sample.

    Raises:
        DataNotFoundError: When the asset has no stored data.
    """
    data = asset_frames(settings, [asset], depth)
    if not data.frames:
        raise DataNotFoundError(next(iter(data.skipped.values())))
    name = next(iter(data.frames))
    return regime_report(asset_panel(data.frames).pnl[name], name, n_states, fit_rows, k, h, _window_rule(settings))


def _ml_features(settings: Settings, panel: AssetPanel, yields: dict[str, pd.DataFrame], names: list[str]) -> Any:
    out = {}
    windows = settings.parameters["lookback"]
    for raw in names:
        name = raw.strip().lower()
        if name == "carry":
            out[name] = carry_signal(yields, panel, window=windows["carry"])
        elif name in COT_SIGNALS:
            out[name] = cot_score(settings, panel, name, windows[name])
        elif name == INVENTORY_SIGNAL:
            out[name] = inventory_score(settings, panel, windows[name])
        else:
            raise ConfigError(f"unknown feature {raw!r}; expected one of {', '.join(ML_FEATURES)}")
    return out


@configured("ml")
def ml_run(
    settings: Settings,
    assets: list[str],
    features: list[str] | None = None,
    horizon: int = 5,
    train_rows: int | None = None,
    step: int = 63,
    alpha: float = 10.0,
    depth: int = 1,
) -> MLRun:
    """Walk-forward ridge predictions of stored roots and spreads.

    Args:
        settings: Configuration.
        assets: Roots and/or spread names, modelled together.
        features: Names of :data:`ML_FEATURES` added to the trailing returns; an asset without one of them gets no
            prediction.
        horizon: Rows predicted ahead.
        train_rows: Rows of each training window (default: 756, or half of a short history).
        step: Rows between refits.
        alpha: Ridge penalty per training sample.
        depth: Roll-cycle depth of every series.

    Returns:
        The run; its scores use out-of-sample rows only (``result`` None when no asset has data).
    """
    data = asset_frames(settings, assets, depth)
    if not data.frames:
        return MLRun(None, 0, (), None, pd.Series(dtype=float), "", [], data.skipped)
    panel = asset_panel(data.frames)
    extra = _ml_features(settings, panel, data.yields, features or [])
    return ml_report(panel, extra, horizon, train_rows, step, alpha, data.skipped, _window_rule(settings))


@configured("sweep")
def sweep_run(
    settings: Settings,
    assets: list[str],
    lookbacks: Sequence[int] = (63, 126, 252),
    skips: Sequence[int] = (21,),
    vol_windows: Sequence[int] = (60,),
    target: float = 0.10,
    cost_bps: float = 2.0,
    device: str | None = None,
    depth: int = 1,
) -> SweepRun:
    """Momentum parameter sweep over roots and spreads.

    Args:
        settings: Configuration.
        assets: Roots and/or spread names.
        lookbacks: Lookbacks.
        skips: Skips.
        vol_windows: Volatility windows.
        target: Annual volatility per asset.
        cost_bps: Cost per unit of notional traded, roots (bp).
        device: As in :func:`~commodities_quant.sweep.momentum_sweep`.
        depth: Roll-cycle depth of every series.

    Returns:
        The run (empty table when no asset has data).
    """
    data = asset_frames(settings, assets, depth)
    if not data.frames:
        return SweepRun(pd.DataFrame(), [], data.skipped)
    panel = asset_panel(data.frames)
    costs = _costs(panel, data.spread_names, cost_bps)
    table = momentum_sweep(
        panel, lookbacks, skips, vol_windows, target=target, costs=costs, device=settings.device_for(device)
    )
    return SweepRun(table, list(map(str, panel.pnl.columns)), data.skipped)


@dataclass(frozen=True)
class ValidationRun:
    """The validation of a momentum grid over stored data.

    Attributes:
        report: :func:`~commodities_quant.validation.validate_trials` of the grid's net returns (None when no asset has
            data).
        assets: Assets in the panel.
        skipped: Asset -> why it was left out.
    """

    report: ValidationReport | None
    assets: list[str]
    skipped: dict[str, str]


@configured("validate")
def validate_run(
    settings: Settings,
    assets: list[str],
    lookbacks: Sequence[int] = (63, 126, 252),
    skips: Sequence[int] = (21,),
    vol_windows: Sequence[int] = (60,),
    target: float = 0.10,
    cost_bps: float = 2.0,
    depth: int = 1,
    n_boot: int = 1000,
    mean_block: float | None = None,
    n_blocks: int = 16,
    seed: int = 0,
    device: str | None = None,
) -> ValidationRun:
    """Is the best momentum combination of the grid more than luck? The sweep's trials, validated.

    Args:
        settings: Configuration.
        assets: Roots and/or spread names.
        lookbacks: Lookbacks.
        skips: Skips.
        vol_windows: Volatility windows.
        target: Annual volatility per asset.
        cost_bps: Cost per unit of notional traded, roots (bp).
        depth: Roll-cycle depth of every series.
        n_boot: Bootstrap replicates.
        mean_block: Mean block length of the stationary bootstrap (default from the sample size).
        n_blocks: Blocks of the PBO cross-validation.
        seed: Seed of the bootstrap.
        device: As in :func:`~commodities_quant.validation.validate_trials`.

    Returns:
        The run (``report`` None when no asset has data).
    """
    data = asset_frames(settings, assets, depth)
    if not data.frames:
        return ValidationRun(None, [], data.skipped)
    panel = asset_panel(data.frames)
    costs = _costs(panel, data.spread_names, cost_bps)
    rets = sweep_returns(
        panel, lookbacks, skips, vol_windows, target=target, costs=costs, device=settings.device_for(device)
    )
    given = settings.parameters["validate"]
    limits = (given["dsr_min"], given["pbo_max"], given["spa_max"])
    report = validate_trials(
        rets, None, n_boot, mean_block, n_blocks, seed, device=settings.device_for(device), limits=limits
    )
    return ValidationRun(report, list(map(str, panel.pnl.columns)), data.skipped)


# --- options and risk ------------------------------------------------------------------------------------------------


@configured("iv")
def quotes_with_vols(
    settings: Settings,
    quotes: pd.DataFrame,
    rate: float = 0.0,
    device: str | None = None,
    model: str = "black76",
    steps: int = TREE_STEPS,
) -> pd.DataFrame:
    """Implied vols of option quotes; forwards missing from the quotes come from the stored histories.

    Args:
        settings: Configuration.
        quotes: Quote rows (:data:`~commodities_quant.options.QUOTE_COLUMNS`, optional ``forward``, ``rate``).
        rate: Rate where the quotes have none.
        device: As in :func:`~commodities_quant.options.implied_vol`.
        model: ``black76``, or ``baw``, ``bjs``, ``tree`` for American quotes.
        steps: Steps of the ``tree`` model.

    Returns:
        :func:`~commodities_quant.options.implied_vols` output; empty when no row is usable. A root without a stored
        history keeps NaN forwards (NaN vols), never an error.
    """
    frame = validate_quotes(quotes, "request")
    if frame.empty:
        return frame
    if frame["forward"].isna().any():
        wanted = set(frame.loc[frame["forward"].isna(), "underlying"])
        roots = sorted(r for r in wanted if r.strip().upper() in settings.instruments)  # never a path from a request
        frame = attach_forwards(frame, {r: load_history(settings.history_path(r)) for r in roots})
    return implied_vols(frame, rate=rate, device=settings.device_for(device), model=model, steps=steps)


@configured("iv")
def surface_from_quotes(
    settings: Settings, quotes: pd.DataFrame, rate: float = 0.0, model: str = "black76", steps: int = TREE_STEPS
) -> VolSurface:
    """The implied vol surface of one date and root from option quotes.

    Args:
        settings: Configuration.
        quotes: Quote rows of one ``(base_date, underlying)``.
        rate: Rate where the quotes have none.
        model: ``black76``, or ``baw``, ``bjs``, ``tree`` for American quotes.
        steps: Steps of the ``tree`` model.

    Returns:
        :func:`~commodities_quant.surface.vol_surface` of :func:`quotes_with_vols`.
    """
    return vol_surface(quotes_with_vols(settings, quotes, rate=rate, model=model, steps=steps))


logger = logging.getLogger(__name__)

TAIL_METHODS: dict[str, tuple[str, ...]] = {
    "all": ("historical", "normal", "fhs", "evt"),
    "historical": ("historical",),
    "normal": ("normal",),
    "fhs": ("fhs",),
    "evt": ("evt",),
    "garch_t": ("garch_t",),
}
#: Largest absolute weight of :func:`tail_risk_run` (a fraction of capital; leverage beyond this is a typo).
MAX_TAIL_WEIGHT = 1e6
RISK_METHODS: dict[str, tuple[str, ...]] = {
    "all": ("historical", "parametric", "mc"),
    "historical": ("historical",),
    "parametric": ("parametric",),
    "mc": ("mc",),
}
_METHOD_NAMES = {"historical": "historical", "parametric": "parametric", "mc": "monte_carlo"}


@dataclass(frozen=True)
class RiskRun:
    """VaR and ES of a portfolio over stored data.

    Attributes:
        book: The book (None when no date has a return for every root).
        results: One result per method.
        as_of: Valuation date (None likewise).
    """

    book: Book | None
    results: list[RiskResult]
    as_of: pd.Timestamp | None


@configured("risk")
def risk_run(
    settings: Settings,
    portfolio: pd.DataFrame,
    methods: str = "all",
    level: float = 0.99,
    horizon: int = 1,
    window: int = 500,
    paths: int = 100_000,
    seed: int = 0,
    as_of: Any = None,
    device: str | None = None,
) -> RiskRun:
    """VaR and ES of a portfolio on the front continuous returns of its roots' stored histories.

    A root of the portfolio without a stored history raises ``DataNotFoundError``.

    Args:
        settings: Configuration.
        portfolio: Portfolio rows (:data:`~commodities_quant.risk.PORTFOLIO_COLUMNS`; options need ``vol``).
        methods: ``all``, ``historical``, ``parametric`` or ``mc``.
        level: Confidence level in (0, 1).
        horizon: Days (>= 1).
        window: Return dates used (>= 2).
        paths: Monte Carlo paths.
        seed: Monte Carlo seed.
        as_of: Valuation date; None = the last date on which every root has a return.
        device: Monte Carlo device.

    Returns:
        The run; when no date has a return for every root, NaN results with a note and no book.

    Raises:
        ConfigError: On an unknown method or a bad level, horizon, window or portfolio.
    """
    choice = methods.strip().lower()
    if choice not in RISK_METHODS:
        raise ConfigError(f"unknown method {methods!r}; expected one of {', '.join(RISK_METHODS)}")
    if not 0.0 < level < 1.0:
        raise ConfigError(f"level must be in (0, 1), got {level}")
    if horizon < 1 or window < 2:
        raise ConfigError(f"horizon must be >= 1 and window >= 2, got {horizon}, {window}")
    frame = validate_portfolio(portfolio, "request")
    frames, units = {}, {}
    for root in dict.fromkeys(frame["underlying"]):
        spec = settings.spec(root)
        frames[root] = continuous_series(stored_history(settings, spec.root), spec)
        units[root] = spec.unit
    if as_of is None:
        common = risk_returns(frames, pd.Timestamp.max.normalize(), window=10**9)
        if common.empty:
            note = "no date on which every root has a return"
            nan = [
                RiskResult(
                    _METHOD_NAMES[m], level, horizon, math.nan, math.nan, 0, "", cast("pd.Timestamp", pd.NaT), note
                )
                for m in RISK_METHODS[choice]
            ]
            return RiskRun(None, nan, None)
        when = pd.Timestamp(common.index.max())
    else:
        when = pd.Timestamp(as_of)
    returns = risk_returns(frames, when, window=window)
    the_book = book(frame, when, units)
    run = {
        "historical": lambda: historical_var(the_book, returns, level, horizon, window),
        "parametric": lambda: parametric_var(the_book, returns, level, horizon, window),
        "mc": lambda: monte_carlo_var(the_book, returns, level, horizon, window, n_paths=paths, seed=seed,
                                      device=settings.device_for(device)),
    }  # fmt: skip
    return RiskRun(the_book, [run[m]() for m in RISK_METHODS[choice]], when)


@dataclass(frozen=True)
class TailRiskRun:
    """Tail-risk VaR and ES of a weighted portfolio of roots, with the coverage tests of its rolling VaR.

    Attributes:
        results: One :class:`~commodities_quant.risk_models.TailRisk` per method (NaN with a note when not computable).
        backtests: Method -> ``n``, ``exceptions``, ``expected``, ``kupiec_p``, ``independence_p``, ``cc_p`` of the
            one-day rolling VaR (methods with a rolling form only; empty when the history is too short).
        weights: Weight of each root (fraction of capital).
        as_of: Last return date (None when no date has a return for every root).
        n_returns: Common return dates used.
    """

    results: list[TailRisk]
    backtests: dict[str, dict[str, float]]
    weights: dict[str, float]
    as_of: pd.Timestamp | None
    n_returns: int


def _evt_threshold(level: float) -> float:
    return 0.95 if level > 0.96 else max(level * 0.9, 0.01)


def _evt(port: pd.Series, level: float, horizon: int) -> TailRisk:
    if level <= 0.5:  # a peaks-over-threshold tail needs the level above the median
        note = "evt needs a level above 0.5"
        logger.warning("evt: %s", note)
        return TailRisk("evt", level, horizon, math.nan, math.nan, 0, math.nan, note)
    return evt_var(port, level, _evt_threshold(level), horizon)


def _tail_backtest(port: pd.Series, method: str, level: float, w: int, refit: int, dist: str) -> dict[str, float]:
    """Coverage and independence tests of the one-day rolling VaR of ``method`` (empty when too short)."""
    if len(port) < w + 30:
        logger.warning("tail_risk_run: %d returns, need %d to backtest %s", len(port), w + 30, method)
        return {}
    var = rolling_var(port, method, level, window=w, refit=refit, dist=dist)
    ex = var_exceptions(port, var).to_numpy()[w:][np.isfinite(var.to_numpy(dtype=float)[w:])]  # days with a VaR only
    if ex.size == 0:
        logger.warning("tail_risk_run: %s gave no VaR to backtest", method)
        return {}
    pof, ind, cc = kupiec_pof(ex, level), christoffersen_independence(ex), christoffersen_cc(ex, level)
    return {"n": float(pof.n), "exceptions": float(pof.exceptions), "expected": pof.n * (1.0 - level),
            "kupiec_p": pof.pvalue, "independence_p": ind.pvalue, "cc_p": cc.pvalue}  # fmt: skip


@configured("tail_risk")
def tail_risk_run(
    settings: Settings,
    roots: list[str],
    weights: Mapping[str, float] | None = None,
    methods: str = "all",
    level: float = 0.99,
    horizon: int = 1,
    window: int = 1000,
    sims: int = 10_000,
    seed: int = 0,
    backtest: bool = True,
    dist: str = "normal",
    backtest_window: int = 250,
    refit: int = 63,
) -> TailRiskRun:
    """Tail-risk VaR and ES of a weighted portfolio of roots on their stored front continuous returns.

    The portfolio return is the weighted sum of the roots' daily log returns on the dates where every root has one.
    Each method gives the ``horizon``-day figure; the backtest is always the one-day rolling VaR
    tested for coverage (Kupiec) and independence (Christoffersen).

    Args:
        settings: Configuration.
        roots: Roots (at least one; each needs a stored history, else ``DataNotFoundError``).
        weights: Root -> fraction of capital; None = equal weights.
        methods: ``all``, ``historical``, ``normal``, ``fhs``, ``evt`` or ``garch_t`` (a parametric Student-t tail).
        level: Confidence level in (0, 1).
        horizon: Days (>= 1).
        window: Latest common return dates used (>= 2).
        sims: Simulated paths of ``fhs``, and of ``garch_t`` beyond one day (>= 1).
        seed: Seed of the simulations.
        backtest: Also test the rolling VaR of the methods that have one.
        dist: Shocks of the GARCH behind ``fhs``: ``normal`` or ``t``. With ``t``, ``all`` also gives ``garch_t``.
        backtest_window: Returns of each rolling VaR.
        refit: Returns between refits of the rolling VaR.

    Returns:
        The run; a method that cannot be computed is NaN with a note, never an exception.

    Raises:
        ConfigError: On no roots, an unknown method, dist or weight root, non-finite, huge or all-zero weights, or a bad
            level, horizon, window or sims.
    """
    choice = methods.strip().lower()
    if choice not in TAIL_METHODS:
        raise ConfigError(f"unknown method {methods!r}; expected one of {', '.join(TAIL_METHODS)}")
    if dist not in GARCH_DISTS:
        raise ConfigError(f"unknown dist {dist!r}; expected one of {', '.join(GARCH_DISTS)}")
    if not roots:
        raise ConfigError("need at least one root")
    if not 0.0 < level < 1.0:
        raise ConfigError(f"level must be in (0, 1), got {level}")
    if horizon < 1 or window < 2 or sims < 1:
        raise ConfigError(f"need horizon >= 1, window >= 2 and sims >= 1; got {horizon}, {window}, {sims}")
    frames = {}
    for root in dict.fromkeys(roots):
        spec = settings.spec(root)
        frames[spec.root] = continuous_series(stored_history(settings, spec.root), spec)
    names = list(frames)
    given = {k.strip().upper(): float(v) for k, v in (weights or {}).items()}
    unknown = [k for k in given if k not in frames]
    if unknown:
        raise ConfigError(f"weights for unknown root(s): {', '.join(unknown)}")
    w = {n: given.get(n, 0.0) if weights else 1.0 / len(names) for n in names}
    if any(not math.isfinite(v) or abs(v) > MAX_TAIL_WEIGHT for v in w.values()):
        raise ConfigError(f"weights must be finite and at most {MAX_TAIL_WEIGHT:g} in absolute value")
    active = [n for n in names if abs(w[n]) > 0.0]  # a root with no weight must not restrict the dates
    if not active:
        raise ConfigError("the weights are all zero")
    returns = risk_returns({n: frames[n] for n in active}, pd.Timestamp.max.normalize(), window=window)
    wanted = TAIL_METHODS[choice] + (("garch_t",) if choice == "all" and dist == "t" else ())
    if returns.empty:
        note = "no date on which every root has a return"
        nan = [TailRisk(m, level, horizon, math.nan, math.nan, 0, math.nan, note) for m in wanted]
        return TailRiskRun(nan, {}, w, None, 0)
    port = pd.Series(returns.to_numpy() @ np.array([w[n] for n in active]), index=returns.index)
    run = {
        "historical": lambda: historical_tail(port, level, horizon),
        "normal": lambda: normal_tail(port, level, horizon),
        "fhs": lambda: fhs_var(port, level, horizon, sims, seed, dist),
        "evt": lambda: _evt(port, level, horizon),
        "garch_t": lambda: garch_t_var(port, level, horizon, sims, seed),
    }
    results = [run[m]() for m in wanted]
    tests = {m: _tail_backtest(port, m, level, backtest_window, refit, dist) for m in wanted if backtest and m != "evt"}
    return TailRiskRun(results, {m: t for m, t in tests.items() if t}, w, pd.Timestamp(port.index.max()), len(port))


@dataclass(frozen=True)
class VintageRun:
    """A vintage table read as of one day.

    Attributes:
        vintages: The table (``observed``, ``vintage``, ``value``).
        known: Value of each observation as known on ``when`` (empty before the first vintage).
        stats: How much the series is revised after its first release.
        when: The day (default: the latest vintage); None for an empty table.
    """

    vintages: pd.DataFrame
    known: pd.Series
    stats: RevisionStats
    when: pd.Timestamp | None


def vintage_run(
    source: str | Path | pd.DataFrame, when: str | None = None, columns: Mapping[str, str] | None = None
) -> VintageRun:
    """Read a vintage file as of ``when`` and measure its revisions.

    Args:
        source: CSV path or frame with one row per publication of one observation.
        when: The day to read it as of; None = the latest vintage.
        columns: Our column name (``observed``, ``vintage``, ``value``) -> the file's name.

    Returns:
        The run (``ConfigError`` on a missing file or column).
    """
    table = load_vintages(source, columns)
    day = pd.Timestamp(when) if when is not None else (pd.Timestamp(table["vintage"].max()) if len(table) else None)
    known = as_of(table, day) if day is not None else pd.Series(dtype=float, name="value")
    return VintageRun(table, known, revision_stats(table), day)


@dataclass(frozen=True)
class UniverseRun:
    """A universe table read as of one day, with the survivorship bias on stored roots when asked.

    Attributes:
        universe: The table.
        members: Roots tradable on ``when``.
        survivors: Roots still listed on ``when``.
        bias: Equal-weight return of the point-in-time members against the survivors (None without ``roots``).
        when: The day (default: the latest date in the table).
    """

    universe: pd.DataFrame
    members: list[str]
    survivors: list[str]
    bias: SurvivorshipBias | None
    when: pd.Timestamp


def _front_returns(settings: Settings, roots: list[str]) -> pd.DataFrame:
    """Daily log returns of each root's front continuous series on the union of dates (NaN where missing)."""
    cols: dict[str, pd.Series] = {}
    for root in dict.fromkeys(roots):
        spec = settings.spec(root)
        frame = continuous_series(stored_history(settings, spec.root), spec)
        last = pd.Series(frame["ret"].to_numpy(dtype=float), index=pd.DatetimeIndex(frame["base_date"]))
        last = last.groupby(level=0).last()
        with np.errstate(divide="ignore", invalid="ignore"):
            cols[spec.root] = pd.Series(np.log1p(last.to_numpy()), index=last.index)
    table = pd.concat(cols, axis=1).sort_index()
    return table.where(np.isfinite(table))


@configured("universe")
def universe_run(
    source: str | Path | pd.DataFrame,
    settings: Settings | None = None,
    roots: list[str] | None = None,
    when: str | None = None,
    lag: int = 1,
    columns: Mapping[str, str] | None = None,
) -> UniverseRun:
    """Read a universe file as of ``when``; with ``roots``, measure the survivorship bias on their stored histories.

    Args:
        source: CSV path or frame with one row per listing spell (``root``, ``listed``, ``delisted``).
        settings: Configuration (needed for ``roots``).
        roots: Stored roots whose front returns measure the bias; None skips it.
        when: The day; None = the latest date in the table up to today.
        lag: Sessions between a listing and the first tradable day in the bias measure.
        columns: Our column name -> the file's name.

    Returns:
        The run (``ConfigError`` on a missing file or column, a negative ``lag``, or ``roots`` without ``settings``).
    """
    table = load_universe(source, columns)
    today = pd.Timestamp.today().normalize()
    dates = pd.concat([table["listed"], table["delisted"]]).dropna()
    dates = dates[dates <= today]  # a far-future delisting sentinel is not a day to ask about
    day = pd.Timestamp(when) if when is not None else (pd.Timestamp(dates.max()) if len(dates) else today)
    bias = None
    if roots:
        if settings is None:
            raise ConfigError("measuring the bias on roots needs settings")
        bias = survivorship_bias(_front_returns(settings, roots), table, lag)
    return UniverseRun(table, members(table, day, lag), survivors(table, day), bias, day)


#: Largest lead-lag window (rows) the services accept.
MAX_LAG = 60
#: Largest bootstrap the services accept.
MAX_BOOTSTRAP = 9999
#: Largest number of lagged differences in a Johansen VECM the services accept.
MAX_K_AR_DIFF = 24
#: Series kinds: levels (cointegration, unit roots) or returns (lead-lag).
RELATIONSHIP_KINDS = ("levels", "returns")
#: Deterministic terms offered for stored series (both keep an intercept, see the M6 spec on appended data).
STORED_DET_ORDERS = (0, 1)
STORED_TRENDS = ("c", "ct")


def relationship_series(
    settings: Settings, assets: list[str], kind: str = "levels", depth: int = 1
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Levels or returns of roots and spreads, one column per asset, on the union of their dates (NaN kept).

    Roots: ``log(ratio_adjusted)`` levels and ``log1p(ret)`` returns; spreads (which can be negative): their
    ``difference_adjusted`` levels and ``pnl`` returns. Appended data shifts earlier levels by a constant only.

    Args:
        settings: Configuration.
        assets: Roots and/or spread names.
        kind: ``levels`` or ``returns``.
        depth: Roll-cycle depth.

    Returns:
        The frame and the skipped assets with their reasons.

    Raises:
        ConfigError: An unknown ``kind``.
    """
    if kind not in RELATIONSHIP_KINDS:
        raise ConfigError(f"kind must be one of {', '.join(RELATIONSHIP_KINDS)}, got {kind!r}")
    loaded = asset_frames(settings, assets, depth)
    columns: dict[str, pd.Series] = {}
    for name, frame in loaded.frames.items():
        indexed = frame.set_index("base_date")
        if name in loaded.spread_names:
            columns[name] = indexed["difference_adjusted" if kind == "levels" else "pnl"]
        elif kind == "levels":
            columns[name] = pd.Series(np.log(indexed["ratio_adjusted"].to_numpy(float)), index=indexed.index)
        else:
            columns[name] = pd.Series(np.log1p(indexed["ret"].to_numpy(float)), index=indexed.index)
    out = pd.DataFrame(columns).astype(float)
    out.index.name = "base_date"
    return out, loaded.skipped


def _require(settings: Settings, assets: list[str], kind: str, depth: int) -> pd.DataFrame:
    """The requested series, every one present (a missing one is a ``DataNotFoundError`` naming it)."""
    frame, skipped = relationship_series(settings, assets, kind, depth)
    if skipped:
        raise DataNotFoundError("; ".join(f"{name}: {why}" for name, why in skipped.items()))
    return frame


def _names(settings: Settings, assets: list[str]) -> list[str]:
    names = [
        settings.spread(a).name if a.strip().lower() in settings.spreads else settings.spec(a).root for a in assets
    ]
    if len(set(names)) != len(names):
        raise ConfigError(f"assets must be distinct, got {', '.join(names)}")
    return names


@dataclass(frozen=True)
class LeadLagRun:
    """Lead-lag of two stored assets (positive lag: the first leads).

    Attributes:
        ccf: Prewhitened cross-correlation of the returns on common dates.
        hy: Hayashi-Yoshida on each asset's own dates.
        granger: Granger tests both ways (None without the ``stats`` extra).
        assets: The two assets.
        n: Common return observations.
    """

    ccf: CcfResult
    hy: HyResult
    granger: GrangerResult | None
    assets: list[str]
    n: int


@configured("leadlag")
def leadlag_run(settings: Settings, x: str, y: str, max_lag: int = 10, depth: int = 1) -> LeadLagRun:
    """Lead-lag between two stored assets.

    Args:
        settings: Configuration.
        x: The candidate leader.
        y: The other asset.
        max_lag: Lags ``-max_lag..max_lag`` (1..60).
        depth: Roll-cycle depth.

    Returns:
        The run.

    Raises:
        ConfigError: ``max_lag`` out of range or the same asset twice (an asset without stored data raises
            ``DataNotFoundError``).
    """
    if not 1 <= max_lag <= MAX_LAG:
        raise ConfigError(f"max_lag must be in 1..{MAX_LAG}, got {max_lag}")
    names = _names(settings, [x, y])
    if len(names) != 2:  # pragma: no cover - two inputs always give two names
        raise ConfigError("lead-lag needs two assets")
    returns = _require(settings, names, "returns", depth)
    levels = _require(settings, names, "levels", depth)
    a, b = names
    ccf = cross_correlation(returns[a], returns[b], max_lag=max_lag, device=settings.device_for())
    hy = hayashi_yoshida(levels[a].dropna(), levels[b].dropna(), max_lag=max_lag, device=settings.device_for())
    try:
        tests = granger(returns[a], returns[b], max_lag=max_lag)
    except DependencyError:
        tests = None
    return LeadLagRun(ccf, hy, tests, names, ccf.n)


@dataclass(frozen=True)
class CointRun:
    """Cointegration of stored assets.

    Attributes:
        johansen: Johansen tests, rank and vectors.
        hedge: Hedge ratio of the first asset on the others, with its spread.
        eg: Engle-Granger (two assets only).
        po: Phillips-Ouliaris (two assets only).
        assets: The assets, the first one hedged.
        n: Common level observations.
    """

    johansen: JohansenResult
    hedge: HedgeResult
    eg: CointResult | None
    po: CointTest | None
    assets: list[str]
    n: int


@configured("coint")
def coint_run(
    settings: Settings,
    assets: list[str],
    det_order: int = 0,
    k_ar_diff: int | None = None,
    bootstrap: int = 399,
    seed: int = 0,
    hedge: str = "dols",
    depth: int = 1,
    device: str | None = None,
) -> CointRun:
    """Cointegration of 2 to 12 stored assets (levels; ``stats`` extra).

    Only deterministic terms with an intercept are offered (``det_order`` 0 or 1), so appended data, which shifts
    earlier levels by a constant, does not change the estimates.

    Args:
        settings: Configuration.
        assets: The assets; the first is hedged with the others.
        det_order: 0 a constant, 1 a linear trend.
        k_ar_diff: Lagged differences (0..24); None by BIC.
        bootstrap: Johansen bootstrap replications (0..9999).
        seed: Bootstrap seed.
        hedge: Hedge-ratio method.
        depth: Roll-cycle depth.
        device: Device of the bootstrap.

    Returns:
        The run.

    Raises:
        ConfigError: An option out of range, fewer than 2 or more than 12 assets, or the same asset twice (an asset
            without stored data raises ``DataNotFoundError``).
    """
    if not 2 <= len(assets) <= JOHANSEN_MAX_SERIES:
        raise ConfigError(f"cointegration needs 2..{JOHANSEN_MAX_SERIES} assets, got {len(assets)}")
    if det_order not in STORED_DET_ORDERS:
        raise ConfigError(f"det_order must be 0 or 1 for stored series, got {det_order}")
    if k_ar_diff is not None and not 0 <= k_ar_diff <= MAX_K_AR_DIFF:
        raise ConfigError(f"k_ar_diff must be in 0..{MAX_K_AR_DIFF}, got {k_ar_diff}")
    if not 0 <= bootstrap <= MAX_BOOTSTRAP:
        raise ConfigError(f"bootstrap must be in 0..{MAX_BOOTSTRAP}, got {bootstrap}")
    if hedge not in HEDGE_METHODS:
        raise ConfigError(f"hedge must be one of {', '.join(HEDGE_METHODS)}, got {hedge!r}")
    names = _names(settings, assets)
    levels = _require(settings, names, "levels", depth).dropna()
    system = johansen(
        levels,
        det_order=det_order,
        k_ar_diff=k_ar_diff,
        bootstrap=bootstrap,
        seed=seed,
        device=settings.device_for(device),
    )
    y, x = levels[names[0]], levels[names[1:]]
    ratio = hedge_ratio(y, x, method=hedge, trend="ct" if det_order == 1 else "c")
    pair = len(names) == 2
    eg = engle_granger(y, levels[names[1]]) if pair else None
    po = phillips_ouliaris(y, levels[names[1]]) if pair else None
    return CointRun(system, ratio, eg, po, names, len(levels))


@dataclass(frozen=True)
class UnitRootRun:
    """Unit-root tests of a stored asset.

    Attributes:
        table: One row per test (see :func:`commodities_quant.unitroot.unit_root`).
        verdict: ``stationary``, ``unit root`` or ``inconclusive``.
        asset: The asset.
        on: ``levels`` or ``returns``.
        n: Observations tested.
    """

    table: pd.DataFrame
    verdict: str
    asset: str
    on: str
    n: int


@configured("unitroot")
def unitroot_run(settings: Settings, asset: str, on: str = "levels", trend: str = "c", depth: int = 1) -> UnitRootRun:
    """Unit-root tests of a stored asset's levels or returns (``stats`` extra).

    Args:
        settings: Configuration.
        asset: Root or spread.
        on: ``levels`` or ``returns``.
        trend: ``c`` or ``ct``.
        depth: Roll-cycle depth.

    Returns:
        The run.

    Raises:
        ConfigError: An unknown ``on`` or ``trend`` (no stored data raises ``DataNotFoundError``).
    """
    if on not in RELATIONSHIP_KINDS:
        raise ConfigError(f"on must be one of {', '.join(RELATIONSHIP_KINDS)}, got {on!r}")
    if trend not in STORED_TRENDS:
        raise ConfigError(f"trend must be one of {', '.join(STORED_TRENDS)} for stored series, got {trend!r}")
    (name,) = _names(settings, [asset])
    series = _require(settings, [name], on, depth)[name].dropna()
    table = unit_root(series, trend=trend)
    return UnitRootRun(table, verdict(table), name, on, len(series))


#: Single-series deseasonalization methods.
DESEASON_METHODS = ("harmonic", "mstl", "uc")
#: Curve seasonality models.
CURVE_SEASON_MODELS = ("premium", "sorensen")


@dataclass(frozen=True)
class DeseasonRun:
    """Seasonal component of a stored asset's levels.

    Attributes:
        asset: The asset.
        method: ``harmonic``, ``mstl`` or ``uc``.
        n: Observations.
        by_month: Columns ``month`` (1..12) and ``seasonal`` (mean seasonal per calendar month).
        amplitude: Peak-to-trough of the monthly seasonal.
        harmonics: Harmonics used (0: BIC found no seasonal; None for MSTL or when nothing was fitted).
        r2: Share of the variance of the daily changes explained by the seasonal.
        tests: Seasonality tests (see :func:`commodities_quant.deseasonalize.seasonality_tests`).
        verdict: ``seasonal``, ``not seasonal`` or ``inconclusive``.
    """

    asset: str
    method: str
    n: int
    by_month: pd.DataFrame
    amplitude: float
    harmonics: int | None
    r2: float
    tests: pd.DataFrame
    verdict: str


def _change_r2(series: pd.Series, seasonal: pd.Series) -> float:
    change, rest = series.diff().to_numpy(float), (series - seasonal).diff().to_numpy(float)
    total = float(np.nanvar(change, ddof=1))
    return 1.0 - float(np.nanvar(rest, ddof=1)) / total if total > 0 and seasonal.notna().any() else math.nan


@configured("deseason")
def deseason_run(
    settings: Settings, asset: str, method: str = "harmonic", harmonics: int | None = None, depth: int = 1
) -> DeseasonRun:
    """Seasonal component and seasonality tests of a stored asset's levels (``stats`` extra for mstl, uc, tests).

    Args:
        settings: Configuration.
        asset: Root or spread.
        method: ``harmonic`` (calendar-time Fourier, harmonics by BIC when None), ``mstl`` or ``uc``.
        harmonics: Harmonics (1..12; None: BIC for harmonic, 2 for uc and the tests).
        depth: Roll-cycle depth.

    Returns:
        The run; NaN seasonal (and an inconclusive verdict) when the history is too short.

    Raises:
        ConfigError: An unknown method or harmonics outside 1..12 (no stored data raises ``DataNotFoundError``).
    """
    if method not in DESEASON_METHODS:
        raise ConfigError(f"method must be one of {', '.join(DESEASON_METHODS)}, got {method!r}")
    if harmonics is not None and not 1 <= harmonics <= MAX_HARMONICS:
        raise ConfigError(f"harmonics must be in 1..{MAX_HARMONICS}, got {harmonics}")
    (name,) = _names(settings, [asset])
    series = _require(settings, [name], "levels", depth)[name].dropna()
    used: int | None = harmonics
    if method == "harmonic":
        fit = harmonic_seasonal(series.to_frame(name), harmonics=harmonics, device=settings.device_for())
        monthly = by_month(fit)[name]
        used = int(fit.harmonics[name]) if np.isfinite(fit.amplitude[name]) else None
        r2 = float(fit.r2[name])
    else:
        if method == "mstl":
            seasonal = mstl(series)["seasonal_252"]
            used = None
        else:
            used = harmonics or 2
            seasonal = unobserved_seasonal(series, harmonics=used)["smoothed"]
        monthly = by_month(seasonal.to_frame(name))[name]
        r2 = _change_r2(series, seasonal)
    amplitude = float(monthly.max() - monthly.min()) if monthly.notna().any() else math.nan
    tests = seasonality_tests(series, harmonics=harmonics or 2)
    table = pd.DataFrame({"month": range(1, 13), "seasonal": monthly.to_numpy(dtype=float)})
    return DeseasonRun(name, method, len(series), table, amplitude, used, r2, tests, season_verdict(tests))


@dataclass(frozen=True)
class CurveSeasonRun:
    """Seasonal premium by delivery month of a stored curve.

    Attributes:
        root: The product.
        model: ``premium`` (pooled cross-section) or ``sorensen`` (two-factor state space).
        basis: ``months`` or ``fourier``.
        premium: Columns ``month`` (1..12), ``premium`` (log) and ``se`` (NaN for months not listed or observed).
        dates_used: Curve dates in the estimate.
        dates_skipped: Dates skipped (too few contracts or one delivery month).
        params: Sørensen parameters (None for ``premium``).
        loglike: Sørensen log-likelihood (None for ``premium``).
    """

    root: str
    model: str
    basis: str
    premium: pd.DataFrame
    dates_used: int
    dates_skipped: int
    params: dict[str, float] | None
    loglike: float | None


@configured("curve_season")
def curve_season_run(
    settings: Settings,
    root: str,
    basis: str = "months",
    harmonics: int = 2,
    model: str = "premium",
    max_tau: float = 2.0,
) -> CurveSeasonRun:
    """Seasonal premium by delivery month from a stored curve history (``stats`` extra for ``sorensen``).

    Args:
        settings: Configuration.
        root: Product root.
        basis: ``months`` or ``fourier`` (``sorensen`` is always Fourier).
        harmonics: Fourier pairs (1..6).
        model: ``premium`` or ``sorensen``.
        max_tau: Longest time to maturity (years).

    Returns:
        The run.

    Raises:
        ConfigError: An unknown model or basis, harmonics outside 1..6 or ``max_tau <= 0`` (no stored data raises
            ``DataNotFoundError``).
    """
    if model not in CURVE_SEASON_MODELS:
        raise ConfigError(f"model must be one of {', '.join(CURVE_SEASON_MODELS)}, got {model!r}")
    if basis not in BASES:
        raise ConfigError(f"basis must be one of {', '.join(BASES)}, got {basis!r}")
    if not 1 <= harmonics <= 6:
        raise ConfigError(f"harmonics must be in 1..6, got {harmonics}")
    if not max_tau > 0:
        raise ConfigError(f"max_tau must be > 0, got {max_tau}")
    spec = settings.spec(root)
    history = stored_history(settings, spec.root)
    if model == "premium":
        fit = seasonal_premium(
            history, spec, basis=basis, harmonics=harmonics, max_tau=max_tau, device=settings.device_for()
        )
        table = pd.DataFrame({"month": range(1, 13), "premium": fit.premium.to_numpy(), "se": fit.se.to_numpy()})
        return CurveSeasonRun(spec.root, model, basis, table, fit.dates_used, fit.dates_skipped, None, None)
    state = sorensen(history, spec, harmonics=harmonics, max_tau=max_tau)
    table = pd.DataFrame({"month": range(1, 13), "premium": state.premium.to_numpy(), "se": np.nan})
    params = {str(k): float(v) for k, v in state.params.items()}
    return CurveSeasonRun(spec.root, model, "fourier", table, state.nobs, 0, params, state.loglike)

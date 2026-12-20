"""Orchestration shared by the command line and the HTTP API.

Each function takes :class:`~commodities_quant.config.Settings` and plain arguments, loads the stored data it needs
and calls the library; it never prints and never touches HTTP. Absent stored data that a call names raises
:class:`~commodities_quant.errors.DataNotFoundError` (messages name the root, spread or date, never a path). A
computation that has data but yields nothing returns an empty frame or a NaN result: the shells decide how to report
it. ``start`` / ``end`` slice a result after it is computed on the full history.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from commodities_quant.backtest import BacktestResult, backtest
from commodities_quant.carry import roll_yield
from commodities_quant.config import Settings
from commodities_quant.continuous import continuous_series
from commodities_quant.contracts import MONTH_CODES
from commodities_quant.errors import ConfigError, DataNotFoundError
from commodities_quant.options import attach_forwards, implied_vols, validate_quotes
from commodities_quant.panel import AssetPanel, asset_panel
from commodities_quant.performance import PerformanceStats, performance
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
from commodities_quant.seasonality import seasonal_profile
from commodities_quant.signals import carry_signal, momentum, seasonal_signal, ts_sign, value, vol_target
from commodities_quant.spreads import SpreadSpec, spread_series
from commodities_quant.storage import load_frame, load_history
from commodities_quant.surface import VolSurface, vol_surface
from commodities_quant.sweep import momentum_sweep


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

SIGNALS = ("momentum", "carry", "value", "seasonal")
#: Default window per signal (rows); seasonal has none.
DEFAULT_LOOKBACK = {"momentum": 252, "value": 1260, "carry": 1, "seasonal": 0}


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
    if name == "momentum":
        return momentum(panel, lookback, skip)
    if name == "value":
        return value(panel, lookback)
    if name == "carry":
        return carry_signal(yields, panel, window=lookback)
    return seasonal_signal(panel, by=by, min_years=min_years)


def _costs(panel: AssetPanel, spread_names: frozenset[str], cost_bps: float) -> dict[str, float]:
    """Roots pay ``cost_bps`` of notional per unit traded; spreads 0."""
    return {a: 0.0 if a in spread_names else cost_bps * 1e-4 for a in panel.pnl.columns}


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
) -> BacktestRun:
    """Backtest vol-targeted sign positions of a signal over roots and spreads.

    Args:
        settings: Configuration.
        signal: ``momentum``, ``carry``, ``value`` or ``seasonal``.
        assets: Roots and/or spread names.
        lookback: Signal window (default: :data:`DEFAULT_LOOKBACK`).
        skip: Momentum: most recent rows left out.
        target: Annual volatility per asset.
        vol_window: Volatility window (rows).
        cost_bps: Cost per unit of notional traded, roots (bp); spreads cost 0.
        by: Seasonal bucket.
        min_years: Seasonal: earlier years required.
        depth: Roll-cycle depth of every series.

    Returns:
        The run (``result`` None when no asset has data).

    Raises:
        ConfigError: If the signal is unknown or a parameter is invalid.
    """
    name = signal.strip().lower()
    if name not in SIGNALS:
        raise ConfigError(f"unknown signal {signal!r}; expected one of {', '.join(SIGNALS)}")
    data = asset_frames(settings, assets, depth)
    if not data.frames:
        return BacktestRun(None, None, [], data.skipped)
    panel = asset_panel(data.frames)
    if panel.pnl.empty:  # series exist but no row has a price (e.g. a depth beyond the stored contracts)
        return BacktestRun(None, None, [], data.skipped)
    window = lookback if lookback is not None else DEFAULT_LOOKBACK[name]
    score = _score(name, panel, data.yields, window, skip, by, min_years)
    positions = vol_target(ts_sign(score), panel, target=target, window=vol_window)
    result = backtest(positions, panel, _costs(panel, data.spread_names, cost_bps))
    return BacktestRun(result, performance(result), list(map(str, panel.pnl.columns)), data.skipped)


def sweep_run(
    settings: Settings,
    assets: list[str],
    lookbacks: list[int],
    skips: list[int],
    vol_windows: list[int],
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
    table = momentum_sweep(panel, lookbacks, skips, vol_windows, target=target, costs=costs, device=device)
    return SweepRun(table, list(map(str, panel.pnl.columns)), data.skipped)


# --- options and risk ------------------------------------------------------------------------------------------------


def quotes_with_vols(
    settings: Settings, quotes: pd.DataFrame, rate: float = 0.0, device: str | None = None
) -> pd.DataFrame:
    """Implied vols of option quotes; forwards missing from the quotes come from the stored histories.

    Args:
        settings: Configuration.
        quotes: Quote rows (:data:`~commodities_quant.options.QUOTE_COLUMNS`, optional ``forward``, ``rate``).
        rate: Rate where the quotes have none.
        device: As in :func:`~commodities_quant.options.implied_vol`.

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
    return implied_vols(frame, rate=rate, device=device)


def surface_from_quotes(settings: Settings, quotes: pd.DataFrame, rate: float = 0.0) -> VolSurface:
    """The implied vol surface of one date and root from option quotes.

    Args:
        settings: Configuration.
        quotes: Quote rows of one ``(base_date, underlying)``.
        rate: Rate where the quotes have none.

    Returns:
        :func:`~commodities_quant.surface.vol_surface` of :func:`quotes_with_vols`.
    """
    return vol_surface(quotes_with_vols(settings, quotes, rate=rate))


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
                                      device=device),
    }  # fmt: skip
    return RiskRun(the_book, [run[m]() for m in RISK_METHODS[choice]], when)

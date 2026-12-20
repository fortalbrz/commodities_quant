"""Orchestration shared by the command line and the HTTP API.

Each function takes :class:`~commodities_quant.config.Settings` and plain arguments, loads the stored data it needs
and calls the library; it never prints and never touches HTTP. Absent stored data that a call names raises
:class:`~commodities_quant.errors.DataNotFoundError` (messages name the root, spread or date, never a path). A
computation that has data but yields nothing returns an empty frame or a NaN result: the shells decide how to report
it. ``start`` / ``end`` slice a result after it is computed on the full history.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.carry import roll_yield
from commodities_quant.config import Settings
from commodities_quant.continuous import continuous_series
from commodities_quant.errors import DataNotFoundError
from commodities_quant.seasonality import seasonal_profile
from commodities_quant.spreads import SpreadSpec, spread_series
from commodities_quant.storage import load_frame, load_history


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

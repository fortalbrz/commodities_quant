"""Weather groups (places as data) and the calculations on their daily series. Pure: no I/O beyond the packaged file."""

from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from types import MappingProxyType
from typing import Any

import pandas as pd

from commodities_quant.errors import ConfigError

#: Variables stored per point.
WEATHER_FIELDS = ("tmax", "tmin", "rain")
#: Group name taken by the ENSO index in the ``weather`` command.
RESERVED = "enso"
_MAX_LAT, _MAX_LON = 90.0, 180.0


@dataclass(frozen=True)
class WeatherPoint:
    """A place.

    Attributes:
        name: Label.
        lat: Latitude in degrees (south negative).
        lon: Longitude in degrees (west negative).
    """

    name: str
    lat: float
    lon: float

    @property
    def key(self) -> str:
        """Name of the place in the store: ``<lat>,<lon>`` with two decimals."""
        return point_key(self.lat, self.lon)


@dataclass(frozen=True)
class WeatherGroup:
    """Places averaged with equal weights.

    Attributes:
        name: Key, lower case.
        title: Description.
        points: The places.
    """

    name: str
    title: str
    points: tuple[WeatherPoint, ...]


def point_key(lat: float, lon: float) -> str:
    """Name of a place in the store.

    Args:
        lat: Latitude in degrees.
        lon: Longitude in degrees.

    Returns:
        ``<lat>,<lon>`` with two decimals.
    """
    return f"{lat:.2f},{lon:.2f}"


def _degrees(where: str, value: object, limit: float) -> float:
    ok = isinstance(value, int | float) and not isinstance(value, bool)
    if not ok or not math.isfinite(value) or abs(value) > limit:
        raise ConfigError(f"{where}: expected degrees between -{limit:g} and {limit:g}, got {value!r}")
    return float(value)


def _point(where: str, table: object) -> WeatherPoint:
    if not isinstance(table, Mapping) or set(table) != {"name", "lat", "lon"}:
        raise ConfigError(f"{where}: a point is {{ name, lat, lon }}, got {table!r}")
    name = table["name"]
    if not isinstance(name, str) or not name.strip():
        raise ConfigError(f"{where}: a point needs a name")
    return WeatherPoint(name, _degrees(where, table["lat"], _MAX_LAT), _degrees(where, table["lon"], _MAX_LON))


def _group(name: str, table: Mapping[str, Any]) -> WeatherGroup:
    where = f"weather.{name}"
    unknown = set(table) - {"title", "points"}
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}")
    title, points = table.get("title", name), table.get("points")
    if not isinstance(title, str):
        raise ConfigError(f"{where}: title must be a string, got {title!r}")
    if not isinstance(points, list) or not points:
        raise ConfigError(f"{where}: points must be a non-empty list")
    out = tuple(_point(where, p) for p in points)
    if len({p.key for p in out}) < len(out):
        raise ConfigError(f"{where}: the same place is listed twice")
    return WeatherGroup(name, title, out)


def load_weather_groups(overrides: Mapping[str, Mapping[str, Any]] | None = None) -> Mapping[str, WeatherGroup]:
    """The built-in ``weather.toml`` with ``overrides`` replacing or adding whole groups.

    Args:
        overrides: ``[weather]`` tables from ``config.toml``: group -> ``title`` and ``points``.

    Returns:
        Read-only mapping name (lower case) -> group.

    Raises:
        ConfigError: On a malformed group or a name that is not letters, digits and ``_`` (``enso`` is taken).
    """
    tables: dict[str, Mapping[str, Any]] = tomllib.loads(
        files("commodities_quant").joinpath("weather.toml").read_text(encoding="utf-8")
    )
    for raw, table in (overrides or {}).items():
        name = raw.strip().lower()
        if name == RESERVED or not re.fullmatch(r"[a-z0-9_]+", name):
            raise ConfigError(f"weather.{raw}: not a valid group name")
        tables[name] = table
    return MappingProxyType({name: _group(name, table) for name, table in tables.items()})


def anomaly(series: pd.Series, window: int = 30, years: int = 10) -> pd.Series:
    """Trailing sum minus its mean on the same calendar day of the ``years`` years before.

    Args:
        series: Daily values on a gap-free, sorted date index (missing days as NaN).
        window: Days summed (>= 1).
        years: Earlier years averaged (>= 1); all of them are needed.

    Returns:
        Series on the same index; NaN where a day of the window or an earlier year is missing. 29 February is compared
        with 28 February. Only the past enters.

    Raises:
        ConfigError: On a ``window`` or ``years`` below 1.
    """
    if window < 1 or years < 1:
        raise ConfigError(f"need window >= 1 and years >= 1; got {window}, {years}")
    total = series.rolling(window).sum()
    index = pd.DatetimeIndex(series.index)
    past = [total.reindex(index - pd.DateOffset(years=k)).to_numpy() for k in range(1, years + 1)]
    return total - pd.DataFrame(past, columns=index).mean(skipna=False)


def group_days(values: pd.DataFrame, group: WeatherGroup, base: float = 18.3) -> pd.DataFrame:
    """Daily means of a group, with degree days taken per place before averaging.

    Args:
        values: One column per ``<place>:<field>``, daily index.
        group: The places.
        base: Balance temperature in Celsius.

    Returns:
        Frame ``tmax, tmin, rain, hdd, cdd`` on every day from the first to the last; NaN on a day some place lacks.
    """
    keys = [p.key for p in group.points]
    wide = values.reindex(columns=[f"{k}:{f}" for k in keys for f in WEATHER_FIELDS]).dropna(how="all")
    if wide.empty:
        return pd.DataFrame(
            columns=[*WEATHER_FIELDS, "hdd", "cdd"], index=pd.DatetimeIndex([], name="date"), dtype=float
        )
    wide = wide.reindex(pd.date_range(wide.index[0], wide.index[-1], name="date"))
    by_field = {f: wide[[f"{k}:{f}" for k in keys]].set_axis(keys, axis=1) for f in WEATHER_FIELDS}
    mean = (by_field["tmax"] + by_field["tmin"]) / 2.0
    by_field["hdd"], by_field["cdd"] = (base - mean).clip(lower=0.0), (mean - base).clip(lower=0.0)
    return pd.DataFrame({f: frame.mean(axis=1, skipna=False) for f, frame in by_field.items()})

"""Services over the public data store: download a source into ``<data_dir>/exogenous`` and read it back.

Re-exported by :mod:`commodities_quant.services`. Only :func:`fetch_public` touches the network.
"""

from __future__ import annotations

import datetime as dt
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError, DataNotFoundError
from commodities_quant.exogenous import align_release, cot_signal, enso_regime, seasonal_anomaly
from commodities_quant.parameters import configured
from commodities_quant.providers.databento import DATABENTO_KEY
from commodities_quant.public_data import (
    COT_FIRST,
    EIA_SERIES,
    POWER_FIRST,
    STORE_COLUMNS,
    HttpClient,
    PublicFetch,
    cot_table,
    fetch_cot,
    fetch_eia,
    fetch_oni,
    fetch_weather,
    merge_vintages,
)
from commodities_quant.storage import load_frame, save_frame
from commodities_quant.weather import WEATHER_FIELDS, WeatherGroup, anomaly, group_days

if TYPE_CHECKING:
    from commodities_quant.config import Settings
    from commodities_quant.panel import AssetPanel

#: Sources of :func:`fetch_public`.
PUBLIC_SOURCES = ("cot", "weather", "enso", "eia")
#: Days re-read before the last stored observation, so late revisions are seen. NASA replaces its first estimate of a
#: day some months later.
REFRESH_DAYS = {"cot": 60, "weather": 120, "eia": 365}
#: Backtest signals read from the stored COT -> its pressure column.
COT_SIGNALS = {"hedging": "hedging", "speculative": "speculative"}
#: Backtest signal read from the stored EIA inventories.
INVENTORY_SIGNAL = "inventory"
#: Start of the Oceanic Nino Index.
ONI_FIRST = dt.date(1950, 1, 1)
#: Environment variable of the EIA key.
EIA_KEY = "EIA_API_KEY"
#: Environment variable -> what it is for and where to get it.
API_KEYS = {
    EIA_KEY: "EIA inventories, free: https://www.eia.gov/opendata/register.php",
    DATABENTO_KEY: "Databento prices, PAID: https://databento.com/portal/keys",
}
#: First week of the oldest EIA series.
EIA_FIRST = dt.date(1982, 1, 1)
#: Days of tolerance of "the same week" in earlier years.
_SAME_WEEK = 3

type _Got = tuple[dt.date, list[PublicFetch]]


@dataclass(frozen=True)
class PublicRun:
    """Outcome of :func:`fetch_public`.

    Attributes:
        source: The source.
        path: The store.
        start: First observation date asked for.
        end: Last observation date asked for.
        added: New observations.
        revised: Observations whose value changed since the last download.
        last: Latest stored observation (None when the store is empty).
        errors: One line per failure. What failed left the store unchanged; the other parts were merged.
    """

    source: str
    path: Path
    start: dt.date
    end: dt.date
    added: int
    revised: int
    last: pd.Timestamp | None
    errors: tuple[str, ...]


def _source(source: str) -> str:
    name = source.strip().lower()
    if name not in PUBLIC_SOURCES:
        raise ConfigError(f"unknown source {source!r}; expected one of {', '.join(PUBLIC_SOURCES)}")
    return name


def _load_store(path: Path) -> pd.DataFrame:
    store = load_frame(path, STORE_COLUMNS)
    if store.empty and path.exists():
        raise ConfigError(f"{path} is not a readable vintage store; move it away to start again")
    return store


def _cot(settings: Settings, store: pd.DataFrame, start: dt.date | None, end: dt.date, client: HttpClient) -> _Got:
    codes = sorted({spec.cftc for spec in settings.instruments.values() if spec.cftc})
    if not codes:
        raise ConfigError("no instrument has a cftc code")
    complete = set(codes) <= set(store["series"].str.split(":").str[0])
    first = start
    if first is None:  # a product added later needs its whole history
        first = _refresh_from(store, "cot") if complete else COT_FIRST
    return first, [fetch_cot(codes, first, end, client)]


def _weather(settings: Settings, store: pd.DataFrame, start: dt.date | None, end: dt.date, client: HttpClient) -> _Got:
    points = {p.key: p for group in settings.weather.values() for p in group.points}
    if not points:
        raise ConfigError("no weather group is configured")
    if start is not None and start > end:
        raise ConfigError(f"start {start} is after end {end}")
    place = store["series"].str.split(":").str[0]
    firsts, got = [], []
    for key, p in points.items():
        mine = store[place == key]
        first = start if start is not None else POWER_FIRST if mine.empty else _refresh_from(mine, "weather")
        firsts.append(first)
        got.append(fetch_weather(p.lat, p.lon, first, end, client))
    return min(firsts), got


def _enso(settings: Settings, store: pd.DataFrame, start: dt.date | None, end: dt.date, client: HttpClient) -> _Got:
    del settings, store, start, end  # one small file, always read whole
    return ONI_FIRST, [fetch_oni(client)]


def _eia(settings: Settings, store: pd.DataFrame, start: dt.date | None, end: dt.date, client: HttpClient) -> _Got:
    del settings
    key = os.environ.get(EIA_KEY, "").strip()
    if not key:
        raise ConfigError(f"{EIA_KEY} is not set; get a free key at https://www.eia.gov/opendata/register.php")
    first = start
    if first is None:
        first = _refresh_from(store, "eia") if set(EIA_SERIES) <= set(store["series"]) else EIA_FIRST
    if first > end:
        raise ConfigError(f"start {first} is after end {end}")
    return first, [fetch_eia(list(EIA_SERIES), first, end, client, key)]


def _refresh_from(store: pd.DataFrame, source: str) -> dt.date:
    return store["observed"].max().date() - dt.timedelta(days=REFRESH_DAYS[source])


_DOWNLOADS: dict[str, Callable[..., _Got]] = {"cot": _cot, "weather": _weather, "enso": _enso, "eia": _eia}


def fetch_public(
    settings: Settings,
    source: str,
    start: dt.date | None = None,
    end: dt.date | None = None,
    client: HttpClient | None = None,
    today: dt.date | None = None,
) -> PublicRun:
    """Download a public source and merge it into its store.

    Args:
        settings: Configuration; ``cot`` covers every instrument with a ``cftc`` code, ``weather`` every point of the
            weather groups, ``eia`` the stocks of ``public_data.EIA_SERIES`` (key in ``EIA_API_KEY``).
        source: One of :data:`PUBLIC_SOURCES`.
        start: First observation date (default: some days before the last stored one, see :data:`REFRESH_DAYS`, or the
            whole history). ``enso`` is one small file, always read whole.
        end: Last observation date (default: today).
        client: HTTP client (default: a new one).
        today: Day of the download (default: the local date).

    Returns:
        The outcome. A failed download leaves the store as it was; for ``weather`` that is per point,
        for ``eia`` per series. An unknown
        source, ``start`` after ``end``, nothing to cover or an unreadable store raises ``ConfigError``.
    """
    name = _source(source)
    day = today if today is not None else dt.date.today()
    path = settings.public_path(name)
    store = _load_store(path)
    last = end if end is not None else day
    first, parts = _DOWNLOADS[name](settings, store, start, last, client if client is not None else HttpClient())
    errors = tuple(line for part in parts for line in part.errors)
    frames = [part.frame for part in parts if not part.frame.empty]
    added = revised = 0
    if frames:
        merged, added, revised = merge_vintages(store, pd.concat(frames, ignore_index=True), day)
        if added or revised:
            if save_frame(merged, path):
                store = merged
            else:
                errors, added, revised = (*errors, f"could not save {path}"), 0, 0
    seen = None if store.empty else pd.Timestamp(store["observed"].max())
    return PublicRun(name, path, first, last, added, revised, seen, errors)


def public_store(settings: Settings, source: str) -> pd.DataFrame:
    """The stored vintages of a source.

    Args:
        settings: Configuration.
        source: One of :data:`PUBLIC_SOURCES`.

    Returns:
        Frame ``series, observed, vintage, value, reconstructed``. ``DataNotFoundError`` when nothing is stored.
    """
    name = _source(source)
    store = _load_store(settings.public_path(name))
    if store.empty:
        raise DataNotFoundError(f"no stored {name} data; run `commodities-quant fetch-data {name}`")
    return store


def cot_frame(settings: Settings) -> pd.DataFrame:
    """The stored COT, one row per market and report, first published values (see ``public_data.cot_table``).

    Args:
        settings: Configuration.

    Returns:
        The frame. ``DataNotFoundError`` when nothing is stored.
    """
    return cot_table(public_store(settings, "cot"))


def cot_score(settings: Settings, panel: AssetPanel, name: str, window: int) -> pd.DataFrame:
    """Score of the ``hedging`` or ``speculative`` backtest signal on a panel, from the stored COT.

    Args:
        settings: Configuration.
        panel: The assets.
        name: Key of :data:`COT_SIGNALS`.
        window: Weeks ranked.

    Returns:
        Score frame in [-1, 1]; NaN for spreads and for roots without a ``cftc`` code.

    Raises:
        ConfigError: When no asset of the panel has a ``cftc`` code.
    """
    markets = {
        str(a): settings.instruments[a].cftc
        for a in panel.pnl.columns
        if a in settings.instruments and settings.instruments[a].cftc
    }
    if not markets:
        raise ConfigError(f"signal {name!r} needs roots covered by the CFTC report (a cftc code in `instruments`)")
    return cot_signal(
        cot_frame(settings),
        panel,
        markets,
        column=COT_SIGNALS[name],
        window=window,
        max_age_days=settings.parameters["public_data"]["max_age_days"],
    ).astype(np.float64)


@dataclass(frozen=True)
class WeatherRun:
    """Outcome of :func:`weather_run`.

    Attributes:
        group: The places.
        frame: Daily rows (``date`` index): ``tmax, tmin, rain, hdd, cdd`` averaged over the places,
            ``rain_anomaly, hdd_anomaly, cdd_anomaly`` and ``available``, the first day the row could be used.
        window: Days summed in the anomalies.
        years: Earlier years compared.
    """

    group: WeatherGroup
    frame: pd.DataFrame
    window: int
    years: int


@configured("weather")
def weather_run(settings: Settings, group: str, window: int = 30, years: int = 10) -> WeatherRun:
    """Degree days, rain and their anomalies for a weather group, from the stored data.

    Args:
        settings: Configuration with the weather groups.
        group: Group name, e.g. ``"br_soy"``.
        window: Days summed in the anomalies (>= 1).
        years: Earlier years compared (>= 1).

    Returns:
        The run, with the first stored value of each day. Days that some place lacks are left out. NASA corrects recent
        days some months later; a later correction is stored and never changes these rows.

    Raises:
        ConfigError: Unknown group, or ``window`` or ``years`` below 1.
    """
    chosen = settings.weather.get(group.strip().lower())
    if chosen is None:
        raise ConfigError(f"unknown weather group {group!r}; expected one of {', '.join(sorted(settings.weather))}")
    if window < 1 or years < 1:
        raise ConfigError(f"need window >= 1 and years >= 1; got {window}, {years}")
    store = public_store(settings, "weather")
    names = [f"{p.key}:{f}" for p in chosen.points for f in WEATHER_FIELDS]
    mine = store[store["series"].isin(names)].drop_duplicates(["series", "observed"], keep="first")
    values = mine.pivot(index="observed", columns="series", values="value")
    frame = group_days(values, chosen)
    for column in ("rain", "hdd", "cdd"):
        frame[f"{column}_anomaly"] = anomaly(frame[column], window, years)
    frame["available"] = mine.groupby("observed")["vintage"].max().reindex(frame.index)
    return WeatherRun(chosen, frame.dropna(subset=[*WEATHER_FIELDS]), window, years)


def enso_frame(settings: Settings) -> pd.DataFrame:
    """The stored Oceanic Nino Index with its confirmed regime.

    Args:
        settings: Configuration.

    Returns:
        Frame ``season_end, oni, available, regime`` (+1 El Nino, -1 La Nina, 0 neither, after five seasons in a row),
        first stored values. ``DataNotFoundError`` when nothing is stored.
    """
    first = public_store(settings, "enso").drop_duplicates(["series", "observed"], keep="first")
    out = first.rename(columns={"observed": "season_end", "value": "oni", "vintage": "available"})
    out = out[["season_end", "oni", "available"]].reset_index(drop=True)
    return out.assign(regime=enso_regime(out["oni"]))


@dataclass(frozen=True)
class InventoryRun:
    """Outcome of :func:`inventory_run`.

    Attributes:
        table: One row per series: ``series, title, unit, week, level, change, anomaly, anomaly_pct, available``.
        history: One row per series and week: ``series, week, level, anomaly, anomaly_pct, available``.
        years: Earlier years compared.
    """

    table: pd.DataFrame
    history: pd.DataFrame
    years: int


def _stock_history(store: pd.DataFrame, name: str, years: int) -> pd.DataFrame:
    """First published level of one series, and its distance from the same week in the ``years`` years before."""
    mine = store[store["series"] == name].drop_duplicates("observed", keep="first").set_index("observed")
    level = mine["value"]
    distance = seasonal_anomaly(level, years=years, tol_days=_SAME_WEEK)
    return pd.DataFrame(
        {
            "series": name,
            "week": level.index,
            "level": level.to_numpy(),
            "anomaly": distance.to_numpy(),
            "anomaly_pct": (100.0 * distance / (level - distance)).to_numpy(),
            "available": mine["vintage"].to_numpy(),
        }
    )


@configured("inventories")
def inventory_run(settings: Settings, years: int = 5) -> InventoryRun:
    """US weekly stocks: level, weekly change and distance from the same week in earlier years.

    Args:
        settings: Configuration.
        years: Earlier years averaged (>= 1); all of them are needed.

    Returns:
        The run, with the first stored value of each week. ``DataNotFoundError`` when nothing is stored, ``ConfigError``
        when ``years`` is below 1.
    """
    if years < 1:
        raise ConfigError(f"need years >= 1; got {years}")
    store = public_store(settings, "eia")
    present = [name for name in EIA_SERIES if (store["series"] == name).any()]
    history = pd.concat([_stock_history(store, name, years) for name in present], ignore_index=True)
    last = history.assign(change=history.groupby("series")["level"].diff()).groupby("series", sort=False).tail(1)
    table = last.assign(
        title=[EIA_SERIES[n].title for n in last["series"]], unit=[EIA_SERIES[n].unit for n in last["series"]]
    )
    columns = ["series", "title", "unit", "week", "level", "change", "anomaly", "anomaly_pct", "available"]
    return InventoryRun(table[columns].reset_index(drop=True), history, years)


def inventory_score(settings: Settings, panel: AssetPanel, years: int) -> pd.DataFrame:
    """Score of the ``inventory`` backtest signal: stocks below the seasonal mean are positive.

    Args:
        settings: Configuration; a root's ``inventory`` names its series.
        panel: The assets.
        years: Earlier years averaged.

    Returns:
        Minus the relative distance from the seasonal mean, from the day after each release and for at most 21 days; NaN
        for spreads and for roots without a series.

    Raises:
        ConfigError: When no asset of the panel has an ``inventory`` series.
    """
    specs = settings.instruments
    names = {a: specs[a].inventory for a in map(str, panel.pnl.columns) if a in specs and specs[a].inventory}
    if not names:
        raise ConfigError("signal 'inventory' needs roots with an inventory series (CL, RB, HO, NG)")
    history = inventory_run(settings, years).history
    out = pd.DataFrame(np.nan, index=panel.pnl.index, columns=panel.pnl.columns)
    for asset, name in names.items():
        mine = history[history["series"] == name].assign(score=lambda f: -f["anomaly_pct"] / 100.0)
        aligned = align_release(
            mine,
            panel.pnl.index,
            "score",
            "week",
            release_col="available",
            max_age_days=settings.parameters["public_data"]["max_age_days"],
        )
        out[asset] = aligned.where(panel.traded[asset])
    return out


def key_status() -> pd.DataFrame:
    """Which API keys the environment holds. The values are never returned.

    Returns:
        Frame ``variable, status`` (``set`` or ``missing``) ``, use``.
    """
    state = ["set" if os.environ.get(name, "").strip() else "missing" for name in API_KEYS]
    return pd.DataFrame({"variable": list(API_KEYS), "status": state, "use": list(API_KEYS.values())})

"""Free public data, downloaded and kept point in time.

Sources: CFTC positioning, NASA POWER weather, the NOAA Oceanic Nino Index and EIA inventories.

A download becomes rows ``series, observed, vintage, value``, where ``vintage`` is the first day the value could be
used. :func:`merge_vintages` adds them to a store that never forgets: a value that changes later is a new row, so a
backtest keeps reading what was known then. Nothing here runs unless it is called; signals read only the store.

A failed download is logged and returned in ``errors``, never raised. Only bad arguments raise ``ConfigError``.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import requests
from pandas.tseries.holiday import USFederalHolidayCalendar

from commodities_quant.errors import ConfigError
from commodities_quant.weather import point_key

logger = logging.getLogger(__name__)

#: Columns of a stored vintage table.
STORE_COLUMNS = ("series", "observed", "vintage", "value", "reconstructed")
_DOWNLOAD_COLUMNS = ("series", "observed", "vintage", "value")
#: A row whose vintage is this many days before the download was not seen when it was published.
RECONSTRUCTED_DAYS = 14

#: CFTC disaggregated futures-only report, public API (no key).
COT_URL = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"
#: First report date served.
COT_FIRST = dt.date(2006, 6, 13)
#: Rows asked for per request.
COT_PAGE = 50_000
#: Our field -> API field.
COT_FIELDS: Mapping[str, str] = MappingProxyType(
    {
        "open_interest": "open_interest_all",
        "prod_long": "prod_merc_positions_long",
        "prod_short": "prod_merc_positions_short",
        "mm_long": "m_money_positions_long_all",
        "mm_short": "m_money_positions_short_all",
    }
)
#: From this report date on the CFTC publishes twice a week, two business days after the report date (three before).
COT_TWICE_WEEKLY = pd.Timestamp("2026-12-14")
#: Report date -> release date where the normal rule does not hold. Sources: the CFTC's historical special
#: announcements, press releases 6745-13 and 7864-19, and the 2026-27 release schedule. Where a notice gives a week
#: and not a day, the last day of that week.
COT_LATE: Mapping[str, str] = MappingProxyType(
    {
        # 2013 government shutdown
        "2013-10-01": "2013-10-25", "2013-10-08": "2013-11-01", "2013-10-15": "2013-11-01",
        "2013-10-22": "2013-11-08", "2013-10-29": "2013-11-08",
        # 2018-19 government shutdown: one report each Tuesday and Friday from 1 February
        "2018-12-24": "2019-02-01", "2018-12-31": "2019-02-05", "2019-01-08": "2019-02-08",
        "2019-01-15": "2019-02-12", "2019-01-22": "2019-02-15", "2019-01-29": "2019-02-19",
        "2019-02-05": "2019-02-22", "2019-02-12": "2019-02-26", "2019-02-19": "2019-03-01",
        "2019-02-26": "2019-03-05",
        # 2023 incident at ION
        "2023-01-31": "2023-02-24", "2023-02-07": "2023-03-03", "2023-02-14": "2023-03-08",
        "2023-02-21": "2023-03-10", "2023-02-28": "2023-03-14", "2023-03-07": "2023-03-16",
        "2023-03-14": "2023-03-21",
        # 2025 government shutdown (final schedule of 9 December 2025)
        "2025-09-30": "2025-11-19", "2025-10-07": "2025-11-21", "2025-10-14": "2025-11-25",
        "2025-10-21": "2025-12-02", "2025-10-28": "2025-12-05", "2025-11-04": "2025-12-09",
        "2025-11-10": "2025-12-10", "2025-11-18": "2025-12-12", "2025-11-25": "2025-12-15",
        "2025-12-02": "2025-12-17", "2025-12-09": "2025-12-19", "2025-12-16": "2025-12-23",
        "2025-12-23": "2025-12-29",
        # no release between 23 and 30 December in the published schedule
        "2026-12-23": "2026-12-30",
    }
)  # fmt: skip
#: Days federal offices were closed by executive order (not in the statutory calendar).
_EXTRA_CLOSED = (
    "2007-01-02", "2008-12-26", "2012-12-24", "2014-12-26", "2018-12-05", "2018-12-24", "2019-12-24", "2020-12-24",
    "2025-01-09", "2025-12-24", "2025-12-26",
)  # fmt: skip

#: NASA POWER daily weather (MERRA-2 and GEOS reanalysis), no key.
POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
#: First day served.
POWER_FIRST = dt.date(1981, 1, 1)
#: Our field -> NASA POWER parameter (Celsius, Celsius, millimetres a day).
POWER_FIELDS: Mapping[str, str] = MappingProxyType({"tmax": "T2M_MAX", "tmin": "T2M_MIN", "rain": "PRECTOTCORR"})
#: A day is served about two days later: usable from the third.
POWER_LAG_DAYS = 3
#: NOAA Oceanic Nino Index, one three-month season per line, no key.
ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
#: Day of the month after a season from which its index is used (NOAA updates it in the first days of the month).
ONI_DAY = 10
_SEASONS = ("DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ")


#: EIA API v2, addressed by the series names of version 1. The key goes in the URL: EIA takes it nowhere else.
EIA_URL = "https://api.eia.gov/v2/seriesid/"


@dataclass(frozen=True)
class EiaSeries:
    """A weekly EIA series.

    Attributes:
        code: EIA series identifier.
        title: Description.
        unit: Unit of the values.
        report: ``petroleum`` (Weekly Petroleum Status Report) or ``gas`` (Weekly Natural Gas Storage Report).
    """

    code: str
    title: str
    unit: str
    report: str


#: Weekly US stocks, by our name.
EIA_SERIES: Mapping[str, EiaSeries] = MappingProxyType(
    {
        "crude": EiaSeries("PET.WCESTUS1.W", "Crude oil without the strategic reserve", "thousand bbl", "petroleum"),
        "cushing": EiaSeries("PET.W_EPC0_SAX_YCUOK_MBBL.W", "Crude oil at Cushing", "thousand bbl", "petroleum"),
        "gasoline": EiaSeries("PET.WGTSTUS1.W", "Total gasoline", "thousand bbl", "petroleum"),
        "distillate": EiaSeries("PET.WDISTUS1.W", "Distillate fuel oil", "thousand bbl", "petroleum"),
        "gas": EiaSeries("NG.NW2_EPG0_SWO_R48_BCF.W", "Working gas in storage", "bcf", "gas"),
    }
)
#: Weekday after which the third federal business day is the release: petroleum counts from Monday, gas from Tuesday.
_EIA_FIRST_DAY = MappingProxyType({"petroleum": 0, "gas": 1})
#: Week ending -> release date where the rule does not hold. Sources: EIA statements of 19 October 2023, June 2022 and 3
#: December 2025, and press reports for October 2013. The gas report of 11 October 2013 has no confirmed date: the next
#: scheduled release is used. The petroleum report of 3 December 2025 came out late that day: the next day is used.
EIA_LATE: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "petroleum": MappingProxyType(
            {
                "2013-10-11": "2013-10-21",
                "2022-06-17": "2022-06-29",
                "2023-11-03": "2023-11-15",
                "2025-11-28": "2025-12-04",
            }
        ),
        "gas": MappingProxyType({"2013-10-11": "2013-10-24", "2023-11-03": "2023-11-16"}),
    }
)

_CODE_RE = re.compile(r"^[0-9A-Z+]{6}$")
_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


class _HideKeys(logging.Filter):
    """Removes ``api_key`` values from the request lines urllib3 logs at DEBUG level."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(_KEY_RE.sub(r"\1***", a) if isinstance(a, str) else a for a in record.args)
        return True


_KEY_RE = re.compile(r"(api_key=)[^&\s\"]+")
logging.getLogger("urllib3.connectionpool").addFilter(_HideKeys())


class _FetchError(Exception):
    """A download that failed for good; the message is safe to show."""


@dataclass(frozen=True)
class PublicFetch:
    """Outcome of one download.

    Attributes:
        frame: ``series, observed, vintage, value`` (empty when anything failed: never half a download).
        errors: One line per failure.
    """

    frame: pd.DataFrame
    errors: tuple[str, ...] = ()


class HttpClient:
    """GET requests with retries on network errors and on HTTP 429 and 5xx."""

    def __init__(
        self,
        session: Any = None,
        timeout: float = 60.0,
        retries: int = 3,
        backoff: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Set up the client.

        Args:
            session: Object with a ``requests.Session``-like ``get``; a new session if omitted.
            timeout: Seconds per request.
            retries: Attempts per request (>= 1).
            backoff: Seconds before the second attempt; doubles each time.
            sleep: Sleep function (injectable so tests do not wait).
        """
        self._session = session if session is not None else requests.Session()
        self._timeout = timeout
        self._retries = max(1, retries)
        self._backoff = backoff
        self._sleep = sleep

    def get(self, url: str, params: Mapping[str, Any], what: str) -> Any:
        """One successful response.

        Args:
            url: Address, shown in no message (it may hold a key).
            params: Query parameters.
            what: Name of the source, for messages.

        Returns:
            The response, HTTP 200.

        Raises:
            _FetchError: When the last attempt failed or the status is not worth a retry.
        """
        problem = ""
        for attempt in range(self._retries):
            if attempt:
                self._sleep(self._backoff * 2 ** (attempt - 1))
            try:
                response = self._session.get(url, params=dict(params), timeout=self._timeout)
            except requests.RequestException as exc:
                problem = type(exc).__name__
            else:
                if response.status_code == 200:
                    return response
                problem = f"HTTP {response.status_code}"
                if response.status_code not in _RETRY_STATUS:
                    break
            logger.warning("%s: %s (attempt %d of %d)", what, problem, attempt + 1, self._retries)
        raise _FetchError(f"{what}: download failed ({problem})")


def _json_rows(response: Any, what: str) -> list[dict[str, Any]]:
    try:
        payload = response.json()
    except ValueError:
        raise _FetchError(f"{what}: the answer is not JSON") from None
    if not isinstance(payload, list):
        raise _FetchError(f"{what}: unexpected answer")
    return payload


def _empty_download() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "series": pd.Series(dtype=str),
            "observed": pd.Series(dtype="datetime64[ns]"),
            "vintage": pd.Series(dtype="datetime64[ns]"),
            "value": pd.Series(dtype=float),
        }
    )


@cache
def _federal_closed(first_year: int, last_year: int) -> np.ndarray:
    days = USFederalHolidayCalendar().holidays(dt.datetime(first_year, 1, 1), dt.datetime(last_year, 12, 31))
    return np.unique(np.concatenate([days.to_numpy("datetime64[D]"), np.array(_EXTRA_CLOSED, dtype="datetime64[D]")]))


def _with_exceptions(dates: pd.Series, released: np.ndarray, late: Mapping[str, str]) -> pd.Series:
    announced = pd.to_datetime(dates.dt.strftime("%Y-%m-%d").map(dict(late)))
    return announced.fillna(pd.Series(released, index=dates.index)).astype("datetime64[ns]")


def cot_release_dates(reports: pd.Series) -> pd.Series:
    """Day each COT report was (or will be) released, at 15:30 Eastern.

    Three federal business days after the report date up to 8 December 2026, two from 14 December 2026, except the
    announced delays of :data:`COT_LATE`.

    Args:
        reports: Report dates.

    Returns:
        Release dates on the same index.
    """
    dates = pd.to_datetime(reports).astype("datetime64[ns]")
    if dates.empty:
        return dates
    closed = _federal_closed(int(dates.dt.year.min()), int(dates.dt.year.max()) + 1)
    days = dates.to_numpy("datetime64[D]")
    wait = np.where(dates >= COT_TWICE_WEEKLY, 2, 3)
    released = np.busday_offset(np.busday_offset(days, 0, "backward", holidays=closed), wait, holidays=closed)
    return _with_exceptions(dates, released, COT_LATE)


def fetch_cot(codes: Sequence[str], start: dt.date, end: dt.date, client: HttpClient) -> PublicFetch:
    """Download the CFTC disaggregated futures-only positions of some markets.

    Args:
        codes: CFTC contract market codes, e.g. ``["005602"]`` for CBOT soybeans.
        start: First report date.
        end: Last report date.
        client: The HTTP client.

    Returns:
        Series ``<code>:<field>`` (:data:`COT_FIELDS`), usable from the day after their release. The CFTC first
        published this report on 4 September 2009 (smaller markets on 4 December); earlier weeks were computed later.

    Raises:
        ConfigError: No code, a malformed code, or ``start`` after ``end``.
    """
    bad = [c for c in codes if not _CODE_RE.match(c)]
    if bad or not codes:
        raise ConfigError(f"need CFTC contract codes of six characters, got {bad or 'no code'}")
    if start > end:
        raise ConfigError(f"start {start} is after end {end}")
    listed = ",".join(f"'{c}'" for c in sorted(set(codes)))
    query = {
        "$select": ",".join(["cftc_contract_market_code", "report_date_as_yyyy_mm_dd", *COT_FIELDS.values()]),
        "$where": (
            f"cftc_contract_market_code in({listed}) and report_date_as_yyyy_mm_dd "
            f"between '{start.isoformat()}T00:00:00' and '{end.isoformat()}T23:59:59'"
        ),
        "$order": "report_date_as_yyyy_mm_dd,cftc_contract_market_code",
        "$limit": COT_PAGE,
    }
    rows: list[dict[str, Any]] = []
    try:
        while True:
            page = _json_rows(client.get(COT_URL, {**query, "$offset": len(rows)}, "cftc"), "cftc")
            rows += page
            if len(page) < COT_PAGE:
                break
    except _FetchError as exc:
        logger.warning("%s", exc)
        return PublicFetch(_empty_download(), (str(exc),))
    if not rows:
        return PublicFetch(_empty_download())
    raw = pd.DataFrame(rows).reindex(
        columns=["cftc_contract_market_code", "report_date_as_yyyy_mm_dd", *COT_FIELDS.values()]
    )
    observed = pd.to_datetime(raw["report_date_as_yyyy_mm_dd"], errors="coerce").astype("datetime64[ns]")
    wide = pd.DataFrame({ours: pd.to_numeric(raw[theirs], errors="coerce") for ours, theirs in COT_FIELDS.items()})
    wide["code"], wide["observed"] = raw["cftc_contract_market_code"].astype(str), observed
    long = wide.melt(["code", "observed"], var_name="field", value_name="value")
    bad_rows = long[["observed", "value"]].isna().any(axis=1)
    if bad_rows.any():
        logger.warning("cftc: %d value(s) without a date or a number dropped", int(bad_rows.sum()))
    long = long[~bad_rows].reset_index(drop=True)
    out = pd.DataFrame(
        {
            "series": long["code"] + ":" + long["field"],
            "observed": long["observed"],
            "vintage": cot_release_dates(long["observed"]) + pd.Timedelta(days=1),
            "value": long["value"].astype(float),
        }
    )
    return PublicFetch(out.sort_values(["series", "observed"], kind="stable").reset_index(drop=True))


def fetch_weather(lat: float, lon: float, start: dt.date, end: dt.date, client: HttpClient) -> PublicFetch:
    """Download the daily weather of one place from NASA POWER.

    Args:
        lat: Latitude in degrees.
        lon: Longitude in degrees.
        start: First day (1981 or later).
        end: Last day; days not served yet are left out.
        client: The HTTP client.

    Returns:
        Series ``<lat>,<lon>:<tmax|tmin|rain>``, usable three days after the day.
    """
    place = point_key(lat, lon)
    what = f"nasa power {place}"
    params = {
        "parameters": ",".join(POWER_FIELDS.values()), "community": "AG", "latitude": lat, "longitude": lon,
        "start": f"{start:%Y%m%d}", "end": f"{end:%Y%m%d}", "format": "JSON",
    }  # fmt: skip
    try:
        response = client.get(POWER_URL, params, what)
        try:
            payload = response.json()
            fill = float(payload["header"]["fill_value"])
            daily = {ours: payload["properties"]["parameter"][theirs] for ours, theirs in POWER_FIELDS.items()}
            wide = pd.DataFrame({k: pd.Series(v, dtype=float) for k, v in daily.items()})
            wide.index = pd.to_datetime(wide.index, format="%Y%m%d")
        except (ValueError, KeyError, TypeError):
            raise _FetchError(f"{what}: unexpected answer") from None
    except _FetchError as exc:
        logger.warning("%s", exc)
        return PublicFetch(_empty_download(), (str(exc),))
    long = wide.where(wide != fill).rename_axis("observed").reset_index()
    long = long.melt("observed", var_name="field", value_name="value").dropna(subset=["value"])
    observed = long["observed"].astype("datetime64[ns]")
    out = pd.DataFrame(
        {
            "series": place + ":" + long["field"].astype(str),
            "observed": observed,
            "vintage": observed + pd.Timedelta(days=POWER_LAG_DAYS),
            "value": long["value"].astype(float),
        }
    )
    return PublicFetch(out.reset_index(drop=True))


def eia_release_dates(weeks: pd.Series, report: str) -> pd.Series:
    """Day each EIA weekly report was (or will be) released, in the morning, Eastern time.

    Petroleum: the third federal business day from Monday (Wednesday, or Thursday after a holiday). Gas: the third from
    Tuesday (Thursday, or Friday). Before some holidays EIA publishes the gas report early; the rule is then later than
    the truth, never earlier. :data:`EIA_LATE` holds the announced delays.

    Args:
        weeks: Dates the reports describe (the Friday a week ends).
        report: ``petroleum`` or ``gas``.

    Returns:
        Release dates on the same index.
    """
    dates = pd.to_datetime(weeks).astype("datetime64[ns]")
    if dates.empty:
        return dates
    closed = _federal_closed(int(dates.dt.year.min()), int(dates.dt.year.max()) + 1)
    monday = dates + pd.to_timedelta(7 - dates.dt.day_of_week, unit="D")
    start = (monday + pd.Timedelta(days=_EIA_FIRST_DAY[report])).to_numpy("datetime64[D]")
    return _with_exceptions(dates, np.busday_offset(start, 2, "forward", holidays=closed), EIA_LATE[report])


def _eia_series(name: str, client: HttpClient, key: str) -> pd.DataFrame:
    spec = EIA_SERIES[name]
    what = f"eia {name}"
    try:
        payload = client.get(EIA_URL + spec.code, {"api_key": key}, what).json()
        rows = payload["response"]["data"]
        total = int(payload["response"].get("total") or len(rows))
        raw = pd.DataFrame({"observed": [r["period"] for r in rows], "value": [r["value"] for r in rows]})
    except (ValueError, KeyError, TypeError, AttributeError):
        raise _FetchError(f"{what}: unexpected answer") from None
    if len(rows) < total:
        raise _FetchError(f"{what}: the answer has {len(rows)} of {total} rows")
    raw["observed"] = pd.to_datetime(raw["observed"], errors="coerce").astype("datetime64[ns]")
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
    good = raw.dropna()
    if len(good) < len(raw):
        logger.warning("%s: %d value(s) without a date or a number dropped", what, len(raw) - len(good))
    vintage = eia_release_dates(good["observed"], spec.report) + pd.Timedelta(days=1)
    out = good.assign(series=name, vintage=vintage).loc[:, list(_DOWNLOAD_COLUMNS)]
    return out.sort_values("observed").reset_index(drop=True)


def fetch_eia(names: Sequence[str], start: dt.date, end: dt.date, client: HttpClient, key: str) -> PublicFetch:
    """Download weekly EIA stocks.

    Args:
        names: Keys of :data:`EIA_SERIES`.
        start: First week kept. The whole history is downloaded: one request per series.
        end: Last week kept.
        client: The HTTP client.
        key: EIA API key. It appears in no message, log line or stored row.

    Returns:
        One series per name, usable from the day after its release. A series that fails is left out and reported.
    """
    frames, errors = [_empty_download()], []
    for name in names:
        try:
            frames.append(_eia_series(name, client, key))
        except _FetchError as exc:
            hint = "; check EIA_API_KEY" if "HTTP 403" in str(exc) else ""
            errors.append(f"{exc}{hint}")
            logger.warning("%s", errors[-1])
    out = pd.concat([f for f in frames if not f.empty] or frames[:1], ignore_index=True)
    inside = out["observed"].between(pd.Timestamp(start), pd.Timestamp(end))
    return PublicFetch(out[inside].reset_index(drop=True), tuple(errors))


def _oni_rows(text: str) -> list[tuple[str, int, float]]:
    """``(season, year, index)`` per line of NOAA's table (season, year, sea temperature, anomaly)."""
    line = re.compile(rf"^\s*({'|'.join(_SEASONS)})\s+(\d{{4}})\s+-?[\d.]+\s+(-?\d+\.\d+)\s*$", re.MULTILINE)
    found = [(season, int(year), float(value)) for season, year, value in line.findall(text)]
    if not found:
        raise _FetchError("noaa oni: unexpected answer")
    return found


def fetch_oni(client: HttpClient) -> PublicFetch:
    """Download the whole Oceanic Nino Index of NOAA.

    Args:
        client: The HTTP client.

    Returns:
        Series ``oni``: ``observed`` is the last day of the three-month season, usable from the 10th of the next month.
        NOAA recomputes past values when it moves the 30-year base period.
    """
    try:
        found = _oni_rows(client.get(ONI_URL, {}, "noaa oni").text)
    except _FetchError as exc:
        logger.warning("%s", exc)
        return PublicFetch(_empty_download(), (str(exc),))
    ends = [pd.Timestamp(year, _SEASONS.index(season) + 1, 1) + pd.offsets.MonthEnd(2) for season, year, _ in found]
    observed = pd.Series(pd.DatetimeIndex(ends)).astype("datetime64[ns]")
    values = [value for *_, value in found]
    vintage = observed + pd.Timedelta(days=ONI_DAY)
    return PublicFetch(pd.DataFrame({"series": "oni", "observed": observed, "vintage": vintage, "value": values}))


def merge_vintages(stored: pd.DataFrame | None, new: pd.DataFrame, today: dt.date) -> tuple[pd.DataFrame, int, int]:
    """Add a download to the store without losing what was known before.

    Args:
        stored: The store so far (:data:`STORE_COLUMNS`), or None.
        new: Rows ``series, observed, vintage, value``.
        today: Day of the download. A changed value is usable from the next day.

    Returns:
        ``(store, added, revised)``: the new store and how many observations are new or changed. ``reconstructed`` is
        True on a new row published more than 14 days before the download: its value is today's, not the one of its
        release day.
    """
    base = stored if stored is not None and not stored.empty else None
    fresh = new.loc[:, list(_DOWNLOAD_COLUMNS)].drop_duplicates(["series", "observed"], keep="last")
    day = pd.Timestamp(today)
    if base is None:
        latest = pd.Series(np.nan, index=fresh.index)
    else:
        last = base.sort_values("vintage", kind="stable").drop_duplicates(["series", "observed"], keep="last")
        keys = pd.MultiIndex.from_frame(fresh[["series", "observed"]])
        latest = pd.Series(last.set_index(["series", "observed"])["value"].reindex(keys).to_numpy(), index=fresh.index)
    is_new = latest.isna()
    changed = ~is_new & (latest != fresh["value"])
    added = fresh[is_new].assign(reconstructed=lambda f: (day - f["vintage"]).dt.days > RECONSTRUCTED_DAYS)
    revised = fresh[changed].assign(vintage=day + pd.Timedelta(days=1), reconstructed=False)
    parts = [p for p in (base, added, revised) if p is not None and not p.empty]
    if not parts:
        return fresh.assign(reconstructed=False).loc[:, list(STORE_COLUMNS)], 0, 0
    out = pd.concat(parts, ignore_index=True).loc[:, list(STORE_COLUMNS)]
    for col in ("observed", "vintage"):
        out[col] = out[col].astype("datetime64[ns]")
    out["reconstructed"] = out["reconstructed"].astype(bool)
    out = out.sort_values(["series", "observed", "vintage"], kind="stable").reset_index(drop=True)
    return out, int(is_new.sum()), int(changed.sum())


def cot_table(store: pd.DataFrame) -> pd.DataFrame:
    """The stored COT as the frame :func:`~commodities_quant.exogenous.cot_signal` takes.

    Args:
        store: Vintage store of COT series.

    Returns:
        Frame ``report_date, code, market, open_interest, prod_long, prod_short, mm_long, mm_short, release_date``, one
        row per market and report, with the **first** published values (a later revision would be look-ahead).
        ``release_date`` is the first usable day; ``market`` repeats the code.
    """
    first = store.sort_values("vintage", kind="stable").drop_duplicates(["series", "observed"], keep="first")
    parts = first["series"].str.split(":", n=1, expand=True).reindex(columns=[0, 1])
    flat = first.assign(code=parts[0], field=parts[1])
    keys = ["observed", "code"]
    wide = flat.pivot(index=keys, columns="field", values="value").reindex(columns=list(COT_FIELDS))
    wide["release_date"] = flat.groupby(keys)["vintage"].max()
    out = wide.reset_index().rename(columns={"observed": "report_date"})
    out.insert(2, "market", out["code"])
    out.columns.name = None
    return out

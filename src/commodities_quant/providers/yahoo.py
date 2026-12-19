"""Daily futures history via the public Yahoo Finance chart API, for any product with a ``yahoo`` symbol template.

Yahoo serves LIVE contracts only, with an exchange suffix taken from the instrument metadata (``ZSF27.CBT``,
``KCH27.NYB``, ``CLF27.NYM``). Expired contracts return HTTP 404 ("No data found") and are treated as an empty
series. CME's own website endpoints are blocked (403) and are never used.
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from collections.abc import Callable
from typing import Any

import pandas as pd
import requests

from commodities_quant.contracts import ContractSpec
from commodities_quant.curves import DEFAULT_N, CurveService
from commodities_quant.errors import ContractError
from commodities_quant.models import empty_history

logger = logging.getLogger(__name__)

_BASE_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
#: Zone of Yahoo's US futures daily bar stamps (midnight New York: 04:00 UTC in summer, 05:00 UTC in winter);
#: the real meta says ``exchangeTimezoneName='America/New_York'``.
_EXCHANGE_TZ = "America/New_York"
_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
_HTTP_OK = 200


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class YahooProvider:
    """Provider backed by Yahoo Finance chart data (see :mod:`commodities_quant.providers.base`).

    Timestamps are epoch seconds (UTC). They are converted to exchange-local time using the
    ``exchangeTimezoneName`` of the response meta (DST-aware), else ``America/New_York`` (the ``gmtoffset`` is the
    CURRENT offset and would shift bars across DST, so it is never used); the result is then normalized to midnight
    and made tz-naive, so the index holds the trading date.

    The bar of a session that has not finished yet (``now`` before ``meta.currentTradingPeriod.regular.end``) is an
    unsettled intraday price and is dropped, so it is never persisted as a close.
    """

    name = "yahoo"

    def __init__(
        self,
        session: Any = None,
        timeout: float = 20.0,
        retries: int = 3,
        backoff: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], dt.datetime] = _utc_now,
        n: int = DEFAULT_N,
    ) -> None:
        """Create the provider.

        Args:
            session: Object with a ``requests.Session``-like ``get``; a new session if omitted.
            timeout: Per-request timeout in seconds.
            retries: Maximum number of attempts per contract.
            backoff: Base delay in seconds; attempt ``k`` waits ``backoff * 2**k`` before the next try.
            sleep: Sleep function (injectable so tests do not wait).
            now: Clock returning an aware datetime (injectable), used to drop the unsettled current-session bar.
            n: Number of listed contracts per curve in :meth:`curve_history`.
        """
        self._session = session if session is not None else requests.Session()
        self._timeout = timeout
        self._retries = max(1, retries)
        self._backoff = backoff
        self._sleep = sleep
        self._now = now
        self.n = n

    def curve_history(self, spec: ContractSpec, start: dt.date, end: dt.date) -> pd.DataFrame:
        """Stacked curves of ``spec`` built from the first :attr:`n` listed contracts on every business day.

        Args:
            spec: The product; needs a ``yahoo`` symbol template.
            start: First base date.
            end: Last base date.

        Returns:
            History frame; empty (one logged warning) if the spec has no Yahoo symbol or nothing is available.
        """
        if spec.symbol_pattern(self.name) is None:
            logger.warning("yahoo: no Yahoo symbol for root %s; skipped", spec.root)
            return empty_history()
        return CurveService(self, spec).build_history(start, end, n=self.n)

    def history(self, code: str, spec: ContractSpec) -> pd.Series:
        """Daily closes of one live contract.

        Args:
            code: Contract code of ``spec`` with two-digit year, e.g. ``"ZSF27"``.
            spec: The product; its ``yahoo`` template gives the symbol.

        Returns:
            Float series indexed by tz-naive normalized dates; empty (with a logged warning) on an invalid code,
            a spec without Yahoo symbol, HTTP error, 404 (expired contract) or unparsable payload.
        """
        try:
            symbol = spec.symbol(self.name, code)
        except ContractError as exc:
            logger.warning("yahoo: %s", exc)
            return _empty()
        if symbol is None:
            logger.warning("yahoo: no Yahoo symbol for %s", code)
            return _empty()
        payload = self._fetch(code, symbol)
        if payload is None:
            return _empty()
        try:
            return _parse_chart(payload, self._now())
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            logger.warning("yahoo: unexpected payload for %s: %r", code, exc)
            return _empty()

    def _fetch(self, code: str, symbol: str) -> dict | None:
        url = _BASE_URL.format(symbol=symbol)
        headers = {"User-Agent": _USER_AGENT}
        # NOT range=max: Yahoo then silently downgrades to weekly bars stamped on the week start (verified vs B3).
        params = {"range": "10y", "interval": "1d"}
        for attempt in range(self._retries):
            last = attempt == self._retries - 1
            try:
                resp = self._session.get(url, params=params, headers=headers, timeout=self._timeout)
            except requests.RequestException as exc:
                logger.warning("yahoo: %s request failed (attempt %d): %s", code, attempt + 1, exc)
            else:
                if resp.status_code == _HTTP_OK:
                    return self._decode(code, resp)
                if resp.status_code not in _RETRY_STATUS:
                    logger.warning("yahoo: %s no data (HTTP %d)", code, resp.status_code)
                    return None
                logger.warning("yahoo: %s HTTP %d (attempt %d)", code, resp.status_code, attempt + 1)
            if not last:
                self._sleep(self._backoff * 2**attempt)
        return None

    @staticmethod
    def _decode(code: str, resp: Any) -> dict | None:
        try:
            data = resp.json()
        except ValueError as exc:
            logger.warning("yahoo: %s bad JSON: %s", code, exc)
            return None
        return data if isinstance(data, dict) else None


def _empty() -> pd.Series:
    return pd.Series(dtype="float64", index=pd.DatetimeIndex([]))


def _to_local(idx: pd.Series, meta: dict) -> pd.Series:
    """Exchange-local naive timestamps.

    The zone NAME is used: ``gmtoffset`` is the CURRENT offset, so applying it to bars stamped in daylight time
    (04:00 UTC = midnight in New York) shifted every summer date one day back (verified against B3 settlements).
    A missing or unknown name falls back to ``America/New_York``, the zone of Yahoo's CBT bar stamps (``Chicago``
    would move every midnight-New-York bar to 23:00 of the previous day).
    """
    name = meta.get("exchangeTimezoneName")
    if name:
        try:
            return idx.dt.tz_convert(name).dt.tz_localize(None)
        except (KeyError, ValueError, TypeError):
            logger.warning("yahoo: unknown exchange timezone %r; using %s", name, _EXCHANGE_TZ)
    return idx.dt.tz_convert(_EXCHANGE_TZ).dt.tz_localize(None)


def _unsettled_date(meta: dict, now: dt.datetime | None) -> pd.Timestamp | None:
    """Trading date of the current, not yet finished session (its bar is an intraday price), else ``None``.

    The date is taken from the session END (not from ``regularMarketTime``): over a weekend the current period is
    Monday's, so Friday's settled bar is kept, while a Sunday-night Globex bar (labelled Monday) is dropped.

    Args:
        meta: Chart meta with ``currentTradingPeriod.regular.end`` (epoch seconds).
        now: Current aware time; ``None`` disables the check.

    Returns:
        Exchange-local date of the current regular session while ``now`` is before its end, else ``None``.
    """
    try:
        end = int(meta["currentTradingPeriod"]["regular"]["end"])
    except (KeyError, TypeError, ValueError):
        return None
    if now is None or now.timestamp() >= end:
        return None
    stamp = pd.to_datetime(pd.Series([end], dtype="int64"), unit="s", utc=True)
    return pd.Timestamp(_to_local(stamp, meta).dt.normalize().iloc[0])


def _parse_chart(payload: dict, now: dt.datetime | None = None) -> pd.Series:
    result = payload["chart"]["result"][0]
    stamps = result["timestamp"]
    closes = result["indicators"]["quote"][0]["close"]
    if len(stamps) != len(closes):
        raise ValueError("timestamp/close length mismatch")
    meta = result.get("meta", {})
    idx = pd.to_datetime(pd.Series(stamps, dtype="int64"), unit="s", utc=True)
    local = _to_local(idx, meta)
    s = pd.Series(
        pd.to_numeric(pd.Series(closes), errors="coerce").to_numpy(dtype="float64"),
        index=pd.DatetimeIndex(local.dt.normalize()),
    )
    s = s.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    open_day = _unsettled_date(meta, now)
    if open_day is not None and (s.index >= open_day).any():
        logger.info("yahoo: dropped the unsettled bar(s) from %s (session still open)", open_day.date())
        s = s[s.index < open_day]
    return s

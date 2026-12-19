"""B3 daily settlements ('preco de ajuste') from the public ``TradeInformationConsolidatedFile``, for any product.

The file lists every B3 instrument with its settlement (``AdjstdQt``). A product is served when its spec has a ``b3``
symbol template (``{code}`` for SJC/SOY, ``BGI{month}{yy}`` ...); tickers are matched EXACTLY against the template, so
options (``SJCF27C002000``) and other roots never leak in. Downloads follow the B3 session calendar whatever the
product. B3 keeps only about the last 18 months online.
"""

from __future__ import annotations

import datetime as dt
import io
import logging
import time
from collections.abc import Callable
from typing import Any

import pandas as pd
import requests

from commodities_quant.calendars import is_b3_session
from commodities_quant.contracts import ContractSpec
from commodities_quant.models import HISTORY_COLUMNS, empty_history

logger = logging.getLogger(__name__)

BASE_URL = "https://arquivos.b3.com.br/api/download"
FILE_NAME = "TradeInformationConsolidatedFile"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
#: HTTP statuses worth retrying (throttling, transient server errors). 400 means "no file for that date".
_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
_HTTP_OK = 200

_REQUIRED = ("RptDt", "TckrSymb", "AdjstdQt")


def _parse(content: bytes, spec: ContractSpec) -> pd.DataFrame:
    """Parse the file (may raise on malformed input; see :func:`parse_settlement`).

    Args:
        content: Raw file bytes.
        spec: The product (its ``b3`` template selects the tickers).

    Returns:
        Parsed frame, empty when the file is not final or has no settlement for the product.
    """
    status, _, body = content.decode("utf-8-sig").partition("\n")
    if "final" not in status.lower():
        logger.warning("b3: file is not final (%r); ignored", status.strip())
        return empty_history()
    raw = pd.read_csv(io.StringIO(body), sep=";", decimal=",", dtype=str)
    if any(c not in raw.columns for c in _REQUIRED):
        logger.warning("b3: unexpected columns %s", list(raw.columns)[:8])
        return empty_history()
    codes = raw["TckrSymb"].map(lambda t: spec.parse_symbol("b3", t) if isinstance(t, str) else None)
    rows = raw.assign(contract=codes).dropna(subset=["contract"])
    rows["last_price"] = pd.to_numeric(rows["AdjstdQt"].str.replace(",", ".", regex=False), errors="coerce")
    rows = rows.dropna(subset=["last_price"])
    if rows.empty:
        return empty_history()
    out = pd.DataFrame(
        {
            "base_date": pd.to_datetime(rows["RptDt"]).astype("datetime64[ns]"),
            "contract": rows["contract"].astype(str),
            "maturity": [pd.Timestamp(spec.maturity(c)) for c in rows["contract"]],
            "last_price": rows["last_price"].astype("float64"),
        },
    )
    out["maturity"] = out["maturity"].astype("datetime64[ns]")
    return out.sort_values(["maturity", "contract"]).reset_index(drop=True).loc[:, list(HISTORY_COLUMNS)]


def parse_settlement(content: bytes, spec: ContractSpec) -> pd.DataFrame:
    """Parse one ``TradeInformationConsolidatedFile`` into the settlement rows of one product.

    Args:
        content: Raw bytes of the semicolon-separated B3 file (first line ``Status do Arquivo: Final``).
        spec: The product; needs a ``b3`` symbol template.

    Returns:
        Frame with ``HISTORY_COLUMNS`` (one row per future of the product with a settlement price; options and other
        products excluded). EMPTY (logged) if the spec has no B3 symbol or the file is not final or malformed.
    """
    if spec.symbol_pattern("b3") is None:
        logger.warning("b3: no B3 symbol for root %s; skipped", spec.root)
        return empty_history()
    try:
        return _parse(content, spec)
    except Exception as exc:
        logger.warning("b3: could not parse B3 file: %s", exc)
        return empty_history()


class _FetchError(Exception):
    """A download that FAILED (network, throttling, server error), as opposed to B3 having no file."""


class B3Provider:
    """Downloads B3 daily files and returns settlement curves (never raises on recoverable errors).

    ``failed_dates`` lists the report dates whose download failed (not the dates without a file) during the last
    :meth:`curve_history` call (or since creation for direct :meth:`fetch` calls), so a later run can re-fetch them
    before they roll out of B3's retention window.
    """

    name = "b3"

    def __init__(
        self,
        session: Any = None,
        base_url: str = BASE_URL,
        pause: float = 0.3,
        timeout: float = 60.0,
        retries: int = 3,
        backoff: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        """Create the provider.

        Args:
            session: ``requests``-like object with ``get(url, params=, headers=, timeout=)``; a new
                ``requests.Session`` when omitted (inject a fake in tests).
            base_url: B3 download API root.
            pause: Seconds slept before each request, to be polite to B3.
            timeout: Per-request timeout in seconds.
            retries: Maximum attempts per request on network errors and HTTP 429/5xx (400 = no file, not retried).
            backoff: Base delay in seconds; attempt ``k`` waits ``backoff * 2**k`` before the next try.
            sleep: Sleep function (injectable so tests do not wait).
        """
        self.session = session if session is not None else requests.Session()
        self.base_url = base_url.rstrip("/")
        self.pause = pause
        self.timeout = timeout
        self.retries = max(1, retries)
        self.backoff = backoff
        self.sleep = sleep
        self.failed_dates: list[dt.date] = []

    def _get(self, url: str, params: dict[str, str], iso: str) -> Any:
        """One request with retries on transient failures.

        Args:
            url: Endpoint.
            params: Query parameters.
            iso: Report date, for the log.

        Returns:
            A response whose status is not retryable.

        Raises:
            _FetchError: When every attempt failed with a network error or a retryable status.
        """
        for attempt in range(1, self.retries + 1):
            if self.pause:
                self.sleep(self.pause)
            try:
                resp = self.session.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=self.timeout)
            except requests.RequestException as exc:
                logger.warning("b3: %s request failed (attempt %d/%d): %s", iso, attempt, self.retries, exc)
            else:
                if resp.status_code not in _RETRY_STATUS:
                    return resp
                logger.warning("b3: %s HTTP %d (attempt %d/%d)", iso, resp.status_code, attempt, self.retries)
            if attempt < self.retries:
                self.sleep(self.backoff * 2 ** (attempt - 1))
        raise _FetchError(f"gave up after {self.retries} attempt(s)")

    def _download(self, iso: str) -> bytes | None:
        """Run the two-step download.

        Args:
            iso: Report date as ``YYYY-MM-DD``.

        Returns:
            File bytes or None when B3 has no file for the date (HTTP 400, or an empty file outside retention).

        Raises:
            _FetchError: On a failed download (after retries) or an unexpected HTTP status.
        """
        first = self._get(f"{self.base_url}/requestname", {"fileName": FILE_NAME, "date": iso}, iso)
        if first.status_code == 400:
            logger.info("b3: no file for %s (HTTP 400)", iso)
            return None
        if first.status_code != _HTTP_OK:
            raise _FetchError(f"unexpected HTTP {first.status_code} on the token request")
        token = first.json().get("token")
        if not token:
            logger.info("b3: no download token for %s", iso)
            return None
        second = self._get(f"{self.base_url}/", {"token": token}, iso)
        if second.status_code != _HTTP_OK:
            raise _FetchError(f"unexpected HTTP {second.status_code} on the file download")
        if not second.content:
            logger.info("b3: empty download for %s (outside retention?)", iso)
            return None
        return second.content

    def fetch(self, day: dt.date) -> bytes | None:
        """Download the consolidated file of one trading day (two-step token protocol).

        Args:
            day: Report date.

        Returns:
            File bytes, or None for holidays, dates outside B3's retention window and empty downloads (logged at
            INFO) and for failed downloads (logged at WARNING and appended to ``failed_dates``).
        """
        try:
            return self._download(day.isoformat())
        except Exception as exc:
            logger.warning("b3: download FAILED for %s (re-fetch later): %s", day, exc)
            self.failed_dates.append(day)
            return None

    def day(self, day: dt.date, spec: ContractSpec) -> pd.DataFrame:
        """Settlement rows of one product on one date.

        Args:
            day: Report date.
            spec: The product.

        Returns:
            History-schema frame; empty when unavailable.
        """
        content = self.fetch(day)
        return empty_history() if content is None else parse_settlement(content, spec)

    def curve_history(self, spec: ContractSpec, start: dt.date, end: dt.date) -> pd.DataFrame:
        """Stacked settlement curves of ``spec`` for every B3 session in ``[start, end]``.

        Args:
            spec: The product; needs a ``b3`` symbol template (else empty, nothing downloaded).
            start: First date (inclusive).
            end: Last date (inclusive).

        Returns:
            Long frame with ``HISTORY_COLUMNS``, unique on (base_date, contract) (last file wins); dates that fail
            are logged, skipped and listed in ``failed_dates``.
        """
        self.failed_dates = []
        if spec.symbol_pattern("b3") is None:
            logger.warning("b3: no B3 symbol for root %s; skipped", spec.root)
            return empty_history()
        frames: list[pd.DataFrame] = []
        for ts in pd.bdate_range(start, end):
            if not is_b3_session(ts.date()):
                continue
            frame = self.day(ts.date(), spec)
            if not frame.empty:
                frames.append(frame)
        if self.failed_dates:
            logger.warning(
                "b3: %d session(s) failed and should be re-fetched: %s",
                len(self.failed_dates),
                ", ".join(d.isoformat() for d in self.failed_dates),
            )
        if not frames:
            return empty_history()
        out = pd.concat(frames, ignore_index=True)
        dup = out.duplicated(subset=["base_date", "contract"], keep="last")
        if dup.any():
            logger.info("b3: dropped %d duplicated (base_date, contract) row(s)", int(dup.sum()))
        return out.loc[~dup].reset_index(drop=True)

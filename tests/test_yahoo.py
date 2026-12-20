"""Tests for the Yahoo provider using a fake session and canned JSON."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest
import requests

from commodities_quant.contracts import ExpiryRule
from commodities_quant.models import HISTORY_COLUMNS
from commodities_quant.providers.yahoo import YahooProvider
from tests.helpers import make_spec

FIXTURES = Path(__file__).parent / "fixtures"
ZS = make_spec()


class FakeResponse:
    def __init__(self, status_code: int = 200, payload: object = None, text: str | None = None):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text is not None else json.dumps(payload)

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    """Scripted session: each ``get`` pops the next item (response or exception)."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls: list[dict] = []

    def get(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item


def _fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def _source(*script, retries: int = 3):
    sleeps: list[float] = []
    session = FakeSession(*script)
    src = YahooProvider(session=session, retries=retries, backoff=0.5, sleep=sleeps.append)
    return src, session, sleeps


def test_parses_series_drops_nan_and_normalizes_index():
    src, session, _ = _source(FakeResponse(200, _fixture("yahoo_zsf27_chart.json")))
    s = src.history("ZSF27", ZS)
    assert list(s.index) == [pd.Timestamp("2026-12-03"), pd.Timestamp("2026-12-07"), pd.Timestamp("2026-12-08")]
    assert isinstance(s.index, pd.DatetimeIndex)
    assert s.index.tz is None
    assert s.dtype == "float64"
    assert list(s.values) == [1100.25, 1105.5, 1110.0]
    call = session.calls[0]
    assert "ZSF27.CBT" in call["url"]
    assert "Mozilla" in call["headers"]["User-Agent"]
    # Regression: range=max makes Yahoo return WEEKLY bars stamped on the week start; 10y keeps daily bars.
    assert call["params"] == {"range": "10y", "interval": "1d"}
    assert call["timeout"] > 0


REAL_STAMPS = [1796706000, 1789012800]  # 2026-12-08 05:00Z (EST midnight), 2026-09-10 04:00Z (EDT midnight)
REAL_DATES = [pd.Timestamp("2026-09-10"), pd.Timestamp("2026-12-08")]


def _real(**meta) -> dict:
    payload = _fixture("yahoo_zsf27_chart.json")
    res = payload["chart"]["result"][0]
    res["meta"] = meta
    res["timestamp"] = REAL_STAMPS
    res["indicators"]["quote"][0]["close"] = [1.0, 2.0]
    return payload


@pytest.mark.parametrize(
    "meta",
    [
        {},  # Regression: the America/Chicago fallback moved every midnight-New-York bar to the previous day.
        {"gmtoffset": -18000},  # Regression: the gmtoffset fallback shifted summer (EDT) bars one day back.
        {"gmtoffset": -18000, "exchangeTimezoneName": "Bad/Zone"},
        {"gmtoffset": -18000, "exchangeTimezoneName": "America/New_York"},
    ],
)
def test_real_yahoo_stamps_keep_their_trading_date(meta):
    src, _, _ = _source(FakeResponse(200, _real(**meta)))
    assert list(src.history("ZSF27", ZS).index) == REAL_DATES


def _single(stamp: int, **meta) -> dict:
    payload = _fixture("yahoo_zsf27_chart.json")
    res = payload["chart"]["result"][0]
    res["meta"] = meta
    res["timestamp"] = [stamp]
    res["indicators"]["quote"][0]["close"] = [1.0]
    return payload


def test_daylight_time_bar_keeps_its_trading_date():
    # Regression: 2026-09-10 04:00 UTC is midnight in New York (EDT). The meta gmtoffset is the CURRENT (winter)
    # offset -18000, which used to shift the bar to 2026-09-09.
    payload = _single(1789012800, gmtoffset=-18000, exchangeTimezoneName="America/New_York")
    src, _, _ = _source(FakeResponse(200, payload))
    assert list(src.history("ZSF27", ZS).index) == [pd.Timestamp("2026-09-10")]


def test_unknown_timezone_name_falls_back_to_new_york(caplog):
    payload = _single(1789012800, gmtoffset=-18000, exchangeTimezoneName="Mars/Olympus")
    src, _, _ = _source(FakeResponse(200, payload))
    with caplog.at_level("WARNING"):
        assert list(src.history("ZSF27", ZS).index) == [pd.Timestamp("2026-09-10")]
    assert "Mars/Olympus" in caplog.text


def _live_session(now: str) -> YahooProvider:
    """Source whose payload is the fixture with a 2026-12-08 regular session (14:30Z-19:20Z) and a clock."""
    payload = _fixture("yahoo_zsf27_chart.json")
    meta = payload["chart"]["result"][0]["meta"]
    meta["regularMarketTime"] = 1796721000  # 2026-12-08 09:10Z, overnight Globex
    meta["currentTradingPeriod"] = {"regular": {"start": 1796740200, "end": 1796757600}}
    stamp = pd.Timestamp(now, tz="UTC").to_pydatetime()
    return YahooProvider(session=FakeSession(FakeResponse(200, payload)), sleep=lambda _s: None, now=lambda: stamp)


def test_unsettled_current_session_bar_is_dropped():
    # Regression: the 2026-12-08 bar fetched at 09:19Z was a moving intraday price persisted as a close.
    s = _live_session("2026-12-08 09:19").history("ZSF27", ZS)
    assert list(s.index) == [pd.Timestamp("2026-12-03"), pd.Timestamp("2026-12-07")]


def test_bar_is_kept_after_the_session_end():
    s = _live_session("2026-12-08 19:20").history("ZSF27", ZS)
    assert s.index[-1] == pd.Timestamp("2026-12-08")


def test_weekend_keeps_the_last_settled_bar():
    # Over a weekend the current period is the NEXT session's: the last settled bar (12-08 here) must stay.
    payload = _fixture("yahoo_zsf27_chart.json")
    meta = payload["chart"]["result"][0]["meta"]
    monday_end = int(pd.Timestamp("2026-12-14 19:20", tz="UTC").timestamp())
    meta["currentTradingPeriod"] = {"regular": {"end": monday_end}}
    now = pd.Timestamp("2026-12-12 12:00", tz="UTC").to_pydatetime()
    src = YahooProvider(session=FakeSession(FakeResponse(200, payload)), now=lambda: now)
    assert src.history("ZSF27", ZS).index[-1] == pd.Timestamp("2026-12-08")


@pytest.mark.parametrize("period", [None, {}, {"regular": {"end": "x"}}])
def test_missing_trading_period_keeps_all_bars(period):
    payload = _fixture("yahoo_zsf27_chart.json")
    if period is not None:
        payload["chart"]["result"][0]["meta"]["currentTradingPeriod"] = period
    src = YahooProvider(session=FakeSession(FakeResponse(200, payload)), now=lambda: pd.Timestamp(0, tz="UTC"))
    assert len(src.history("ZSF27", ZS)) == 3


def test_duplicate_dates_keep_last():
    payload = _fixture("yahoo_zsf27_chart.json")
    res = payload["chart"]["result"][0]
    res["timestamp"] = [res["timestamp"][0], res["timestamp"][0] + 60]
    res["indicators"]["quote"][0]["close"] = [1.0, 2.0]
    src, _, _ = _source(FakeResponse(200, payload))
    s = src.history("ZSF27", ZS)
    assert len(s) == 1
    assert s.iloc[0] == pytest.approx(2.0)


def test_404_returns_empty_without_retry(caplog):
    src, session, sleeps = _source(FakeResponse(404, _fixture("yahoo_not_found.json")))
    with caplog.at_level("WARNING"):
        s = src.history("ZSN26", ZS)
    assert s.empty
    assert len(session.calls) == 1
    assert sleeps == []
    assert "ZSN26" in caplog.text


def test_retries_on_5xx_then_succeeds():
    ok = FakeResponse(200, _fixture("yahoo_zsf27_chart.json"))
    src, session, sleeps = _source(FakeResponse(503, {}), FakeResponse(429, {}), ok)
    s = src.history("ZSF27", ZS)
    assert len(s) == 3
    assert len(session.calls) == 3
    assert sleeps == [0.5, 1.0]


def test_retries_on_connection_error_then_gives_up(caplog):
    src, session, sleeps = _source(requests.ConnectionError("boom"), retries=3)
    with caplog.at_level("WARNING"):
        s = src.history("ZSF27", ZS)
    assert s.empty
    assert len(session.calls) == 3
    assert sleeps == [0.5, 1.0]
    assert "ZSF27" in caplog.text


def test_bad_json_returns_empty(caplog):
    src, _, _ = _source(FakeResponse(200, None, text="<html>nope</html>"))
    with caplog.at_level("WARNING"):
        assert src.history("ZSF27", ZS).empty
    assert "ZSF27" in caplog.text


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"chart": {"result": []}},
        {"chart": {"result": [{"meta": {}}]}},
        {"chart": {"result": [{"meta": {}, "timestamp": [1], "indicators": {"quote": [{}]}}]}},
        {"chart": {"result": [{"meta": {}, "timestamp": [1, 2], "indicators": {"quote": [{"close": [1.0]}]}}]}},
    ],
)
def test_unexpected_shapes_return_empty(payload):
    src, _, _ = _source(FakeResponse(200, payload))
    assert src.history("ZSF27", ZS).empty


def test_invalid_code_returns_empty_without_request():
    src, session, _ = _source(FakeResponse(200, {}))
    assert src.history("ZSF2027", ZS).empty
    assert session.calls == []


def test_default_session_is_created():
    src = YahooProvider()
    assert hasattr(src, "history")


class _FailIfCalled:
    def get(self, *_a, **_k):
        raise AssertionError("no request expected")


def test_spec_without_yahoo_template_returns_empty(caplog):
    soy = make_spec(root="SOY", calendar="b3", symbols={"b3": "{code}"})
    provider = YahooProvider(session=_FailIfCalled())
    with caplog.at_level("WARNING"):
        assert provider.history("SOYK26", soy).empty
    assert "no Yahoo symbol" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert provider.curve_history(soy, dt.date(2026, 1, 5), dt.date(2026, 1, 9)).empty
    assert caplog.text.count("no Yahoo symbol") == 1  # one warning per call, not per contract or date


def test_code_of_another_root_returns_empty_without_request(caplog):
    provider = YahooProvider(session=_FailIfCalled())
    with caplog.at_level("WARNING"):
        assert provider.history("KCH27", ZS).empty
    assert "KCH27" in caplog.text


def test_symbol_comes_from_template():
    kc = make_spec(
        root="KC",
        months="HKNUZ",
        expiry_rule=ExpiryRule("business_days_before_month_end", n=8),
        symbols={"yahoo": "{root}{month}{yy}.NYB"},
    )
    src, session, _ = _source(FakeResponse(200, _fixture("yahoo_zsf27_chart.json")))
    assert len(src.history("KCH27", kc)) == 3
    assert session.calls[0]["url"].endswith("/KCH27.NYB")


def test_curve_history_builds_from_contracts():
    src, session, _ = _source(FakeResponse(200, _fixture("yahoo_zsf27_chart.json")))
    src.n = 2
    df = src.curve_history(ZS, dt.date(2026, 12, 7), dt.date(2026, 12, 8))
    assert tuple(df.columns) == HISTORY_COLUMNS
    assert set(df["contract"]) == {"ZSF27", "ZSH27"}
    assert len(df) == 4  # two contracts x two dates
    assert [c["url"].rsplit("/", 1)[-1] for c in session.calls] == ["ZSF27.CBT", "ZSH27.CBT"]

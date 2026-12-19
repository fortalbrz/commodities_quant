"""Offline tests for the B3 provider (fixture + fake session; never hits the network)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import requests

from commodities_quant.models import HISTORY_COLUMNS
from commodities_quant.providers.b3 import B3Provider, parse_settlement
from tests.helpers import make_spec

FIXTURE = Path(__file__).parent / "fixtures" / "b3_trade_information_20261204.csv"
D = dt.date


@pytest.fixture(scope="module")
def sjc_spec(instruments):
    return instruments["SJC"]


@pytest.fixture(scope="module")
def soy_spec(instruments):
    return instruments["SOY"]


class FakeResponse:
    def __init__(self, status: int = 200, payload: Any = None, content: bytes = b""):
        self.status_code = status
        self._payload = payload
        self.content = content

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    """Serves ``{date: bytes | None | Exception}`` through the two-step B3 download protocol."""

    def __init__(self, files: dict[str, Any]):
        self.files = files
        self.calls: list[str] = []
        self.days: list[str] = []

    def get(self, url: str, params: dict | None = None, **_: Any) -> FakeResponse:
        assert params is not None
        self.calls.append(url)
        if url.endswith("requestname"):
            day = params["date"]
            self.days.append(day)
            item = self.files.get(day)
            if isinstance(item, Exception):
                raise item
            if item is None and day not in self.files:
                return FakeResponse(400, {"title": "Bad Request"})
            return FakeResponse(200, {"token": f"tok-{day}"})
        day = params["token"].removeprefix("tok-")
        content = self.files[day]
        if isinstance(content, Exception):
            raise content
        return FakeResponse(200, content=content or b"")


@pytest.fixture
def raw() -> bytes:
    return FIXTURE.read_bytes()


def _file_for(day: str, price: str = "27,5", ticker: str = "SJCH27") -> bytes:
    return (
        "Status do Arquivo: Final\n"
        "RptDt;TckrSymb;ISIN;SgmtNm;MinPric;MaxPric;TradAvrgPric;LastPric;OscnPctg;AdjstdQt;AdjstdQtTax;RefPric;"
        "TradQty;FinInstrmQty;NtlFinVol\n"
        f"{day};{ticker};BRBMEFSJC360;AGRIBUSINESS;;;;;;{price};;;;;\n"
    ).encode()


def test_parse_settlement_fixture_sjc(raw, sjc_spec):
    df = parse_settlement(raw, sjc_spec)
    assert list(df.columns) == list(HISTORY_COLUMNS)
    assert sorted(df["contract"]) == [
        "SJCF27",
        "SJCF28",
        "SJCH27",
        "SJCK27",
        "SJCK28",
        "SJCN27",
        "SJCQ27",
        "SJCU27",
        "SJCX27",
    ]
    assert str(df["base_date"].dtype) == "datetime64[ns]"
    assert str(df["maturity"].dtype) == "datetime64[ns]"
    assert df["last_price"].dtype == "float64"
    assert (df["base_date"] == pd.Timestamp("2026-12-04")).all()
    f27 = df.set_index("contract").loc["SJCF27"]
    assert f27["last_price"] == pytest.approx(27.7337)  # AdjstdQt, not LastPric (27,67)
    assert f27["maturity"] == pd.Timestamp("2026-12-29")
    assert df["maturity"].is_monotonic_increasing


def test_parse_settlement_fixture_soy(raw, soy_spec):
    df = parse_settlement(raw, soy_spec)
    assert list(df["contract"]) == ["SOYH27", "SOYK27", "SOYX27"]  # options and SJC/BGI excluded
    assert list(df["last_price"]) == [451.6, 460.4, 485.0]
    assert list(df["maturity"].dt.date) == [D(2027, 2, 16), D(2027, 4, 16), D(2027, 10, 18)]
    assert (df["base_date"] == pd.Timestamp("2026-12-04")).all()


def test_spec_without_b3_template_returns_empty(raw, instruments, caplog):
    zs = instruments["ZS"]
    with caplog.at_level("WARNING"):
        assert parse_settlement(raw, zs).empty
    assert "no B3 symbol" in caplog.text
    session = FakeSession({"2026-12-04": raw})
    assert B3Provider(session=session, pause=0).curve_history(zs, D(2026, 12, 4), D(2026, 12, 4)).empty
    assert session.calls == []  # nothing downloaded


def test_parse_settlement_other_product(raw):
    bgi = make_spec(root="BGI", calendar="b3", symbols={"b3": "{code}"}, months="FGHJKMNQUVXZ")
    df = parse_settlement(raw, bgi)
    assert list(df["contract"]) == ["BGIF27"]
    assert df["last_price"].iloc[0] == pytest.approx(401.9)
    assert df["maturity"].iloc[0] == pd.Timestamp(bgi.maturity("BGIF27"))


def test_parse_settlement_matches_the_whole_ticker(raw):
    sj = make_spec(root="SJ", calendar="b3", symbols={"b3": "SJ{month}{yy}"})
    assert parse_settlement(raw, sj).empty  # SJCF27 is not an SJ contract
    renamed = make_spec(root="XSJ", calendar="b3", symbols={"b3": "SJC{month}{yy}"})
    df = parse_settlement(raw, renamed)
    assert sorted(df["contract"])[0] == "XSJF27"  # template symbols map onto the spec's own codes
    assert len(df) == 9  # options (SJCF27C002000 ...) never match


def test_parse_settlement_drops_rows_without_adjusted_quote(raw, sjc_spec):
    text = raw.decode().replace("27,7337", "")
    df = parse_settlement(text.encode(), sjc_spec)
    assert "SJCF27" not in set(df["contract"])
    assert len(df) == 8


def test_parse_settlement_not_final_returns_empty(raw, soy_spec):
    df = parse_settlement(raw.replace(b"Final", b"Parcial", 1), soy_spec)
    assert df.empty
    assert list(df.columns) == list(HISTORY_COLUMNS)


@pytest.mark.parametrize("content", [b"", b"garbage", b"Status do Arquivo: Final\nA;B\n1;2\n", b"\xff\xfe\x00"])
def test_parse_settlement_bad_input_returns_empty(content, soy_spec):
    df = parse_settlement(content, soy_spec)
    assert df.empty
    assert list(df.columns) == list(HISTORY_COLUMNS)


def test_fetch_two_step_download(raw):
    session = FakeSession({"2026-12-04": raw})
    assert B3Provider(session=session, pause=0).fetch(D(2026, 12, 4)) == raw
    assert session.calls[0].endswith("requestname")


@pytest.mark.parametrize("files", [{}, {"2026-12-04": None}, {"2026-12-04": RuntimeError("boom")}])
def test_fetch_failures_return_none(files):
    assert B3Provider(session=FakeSession(files), pause=0).fetch(D(2026, 12, 4)) is None


def test_fetch_bad_json_returns_none():
    class BadJson(FakeSession):
        def get(self, url, params=None, **kw):
            return FakeResponse(200, ValueError("no json"))

    assert B3Provider(session=BadJson({}), pause=0).fetch(D(2026, 12, 4)) is None


def test_fetch_missing_token_returns_none():
    class NoToken(FakeSession):
        def get(self, url, params=None, **kw):
            return FakeResponse(200, {"redirectUrl": "x"})

    assert B3Provider(session=NoToken({}), pause=0).fetch(D(2026, 12, 4)) is None


def test_fetch_download_error_returns_none():
    session = FakeSession({"2026-12-04": RuntimeError("net")})
    # request step ok? FakeSession raises on both steps for exceptions: still a sentinel.
    assert B3Provider(session=session, pause=0).fetch(D(2026, 12, 4)) is None


def test_day_returns_parsed_frame(raw, soy_spec, sjc_spec):
    df = B3Provider(session=FakeSession({"2026-12-04": raw}), pause=0).day(D(2026, 12, 4), soy_spec)
    assert len(df) == 3
    sjc = B3Provider(session=FakeSession({"2026-12-04": raw}), pause=0).day(D(2026, 12, 4), sjc_spec)
    assert len(sjc) == 9


def test_curve_history_skips_weekends_holidays_and_failures(soy_spec):
    files = {
        "2026-12-02": _file_for("2026-12-02", "27,1", "SOYH27"),
        "2026-12-03": None,  # B3 says 'no file' (zero bytes)
        "2026-12-04": _file_for("2026-12-04", "27,3", "SOYH27"),
        "2026-12-07": RuntimeError("boom"),
        "2026-12-08": _file_for("2026-12-08", "27,9", "SOYH27"),
    }
    session = FakeSession(files)
    df = B3Provider(session=session, pause=0).curve_history(soy_spec, D(2026, 11, 30), D(2026, 12, 8))
    assert list(df.columns) == list(HISTORY_COLUMNS)
    assert list(df["base_date"].dt.date) == [D(2026, 12, 2), D(2026, 12, 4), D(2026, 12, 8)]
    assert list(df["last_price"]) == [27.1, 27.3, 27.9]
    # weekend days (12-05, 12-06) were never requested
    assert "2026-12-05" not in session.days
    assert "2026-12-06" not in session.days


def test_curve_history_empty_range_returns_empty_frame(soy_spec):
    df = B3Provider(session=FakeSession({}), pause=0).curve_history(soy_spec, D(2026, 12, 8), D(2026, 12, 1))
    assert df.empty
    assert list(df.columns) == list(HISTORY_COLUMNS)


def test_default_session_is_created():
    src = B3Provider(pause=0)
    assert src.session is not None


class ScriptedSession:
    """Each ``get`` pops the next item (response or exception); the last item repeats."""

    def __init__(self, *script: Any):
        self.script = list(script)
        self.calls = 0

    def get(self, url: str, params: dict | None = None, **_: Any) -> FakeResponse:
        self.calls += 1
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item


def _scripted(*script: Any, retries: int = 3) -> tuple[B3Provider, ScriptedSession, list[float]]:
    sleeps: list[float] = []
    session = ScriptedSession(*script)
    src = B3Provider(session=session, pause=0, retries=retries, backoff=0.5, sleep=sleeps.append)
    return src, session, sleeps


def test_fetch_retries_transient_failures_on_both_steps(raw):
    # Regression: a transient timeout/429/5xx used to be logged as 'no file' and the day silently skipped.
    token = FakeResponse(200, {"token": "t"})
    src, session, sleeps = _scripted(
        requests.ConnectionError("reset"),
        FakeResponse(503),
        token,
        FakeResponse(429),
        FakeResponse(200, content=raw),
    )
    assert src.fetch(D(2026, 12, 4)) == raw
    assert session.calls == 5
    assert sleeps == [0.5, 1.0, 0.5]
    assert src.failed_dates == []


def test_fetch_gives_up_and_records_failed_date(caplog):
    src, session, sleeps = _scripted(requests.Timeout("slow"), retries=3)
    with caplog.at_level("WARNING"):
        assert src.fetch(D(2026, 12, 4)) is None
    assert session.calls == 3
    assert sleeps == [0.5, 1.0]
    assert src.failed_dates == [D(2026, 12, 4)]
    assert "2026-12-04" in caplog.text
    assert "FAILED" in caplog.text


@pytest.mark.parametrize("status", [500, 502, 504])
def test_fetch_persistent_5xx_is_a_failure(status):
    src, session, _ = _scripted(FakeResponse(status), retries=2)
    assert src.fetch(D(2026, 12, 4)) is None
    assert session.calls == 2
    assert src.failed_dates == [D(2026, 12, 4)]


def test_fetch_400_is_no_file_and_not_retried(caplog):
    src, session, sleeps = _scripted(FakeResponse(400))
    with caplog.at_level("INFO"):
        assert src.fetch(D(2026, 12, 5)) is None
    assert session.calls == 1
    assert sleeps == []
    assert src.failed_dates == []
    assert "no file" in caplog.text


@pytest.mark.parametrize(
    "script",
    [(FakeResponse(403),), (FakeResponse(200, {"token": "t"}), FakeResponse(404))],
)
def test_fetch_unexpected_status_is_a_failure(script):
    src, _, _ = _scripted(*script)
    assert src.fetch(D(2026, 12, 4)) is None
    assert src.failed_dates == [D(2026, 12, 4)]


def test_pause_uses_injected_sleep(raw):
    sleeps: list[float] = []
    src = B3Provider(session=FakeSession({"2026-12-04": raw}), pause=0.3, sleep=sleeps.append)
    assert src.fetch(D(2026, 12, 4)) == raw
    assert sleeps == [0.3, 0.3]


def test_curve_history_reports_failed_sessions(soy_spec, caplog):
    files = {"2026-12-04": _file_for("2026-12-04", "27,3", "SOYH27"), "2026-12-07": RuntimeError("boom")}
    src = B3Provider(session=FakeSession(files), pause=0)
    with caplog.at_level("WARNING"):
        df = src.curve_history(soy_spec, D(2026, 12, 4), D(2026, 12, 7))
    assert len(df) == 1
    assert src.failed_dates == [D(2026, 12, 7)]
    assert "re-fetched: 2026-12-07" in caplog.text
    src.session = FakeSession({"2026-12-07": _file_for("2026-12-07")})
    src.curve_history(soy_spec, D(2026, 12, 7), D(2026, 12, 7))
    assert src.failed_dates == []


def test_curve_history_drops_duplicate_rows(soy_spec):
    # A repeated ticker (or RptDt) in a B3 file must not produce duplicate (base_date, contract) keys.
    dup = _file_for("2026-12-04", "27,3", "SOYH27") + b"2026-12-04;SOYH27;X;AGRIBUSINESS;;;;;;27,4;;;;;\n"
    df = B3Provider(session=FakeSession({"2026-12-04": dup}), pause=0).curve_history(
        soy_spec, D(2026, 12, 4), D(2026, 12, 4)
    )
    assert len(df) == 1
    assert df["last_price"].iloc[0] == pytest.approx(27.4)

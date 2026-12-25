"""Public data: release calendars, the download client and the point-in-time store (offline, recorded responses)."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pandas as pd
import pytest
import requests

from commodities_quant import ConfigError
from commodities_quant.public_data import (
    STORE_COLUMNS,
    HttpClient,
    cot_release_dates,
    cot_table,
    fetch_cot,
    merge_vintages,
)

ROW = {
    "cftc_contract_market_code": "005602",
    "report_date_as_yyyy_mm_dd": "2026-12-21T00:00:00.000",
    "open_interest_all": "976610",
    "prod_merc_positions_long": "336206",
    "prod_merc_positions_short": "560113",
    "m_money_positions_long_all": "172387",
    "m_money_positions_short_all": "34564",
}


class FakeResponse:
    def __init__(self, payload: Any, status: int = 200) -> None:
        self.status_code = status
        self._payload = payload
        self.text = str(payload)

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    """Answers in order; an exception in the list is raised."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, params: Any = None, timeout: float | None = None, headers: Any = None) -> FakeResponse:
        self.calls.append((url, dict(params or {})))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _client(*answers: Any, retries: int = 3) -> tuple[HttpClient, FakeSession]:
    session = FakeSession(*answers)
    return HttpClient(session=session, retries=retries, sleep=lambda _: None), session


def _releases(*days: str) -> list[str]:
    return [d.date().isoformat() for d in cot_release_dates(pd.Series(pd.to_datetime(list(days))))]


# --- release calendar ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("report", "released"),
    [
        ("2026-12-08", "2026-12-11"),  # Tuesday -> Friday, the last weekly one
        ("2026-12-14", "2026-12-16"),  # Monday -> Wednesday
        ("2026-12-16", "2026-12-18"),  # Wednesday -> Friday
        ("2026-12-21", "2026-12-23"),
        ("2026-12-23", "2026-12-30"),  # no release between the two in the published schedule
        # the delayed dates the CFTC marks with * for 2027
        ("2026-12-30", "2027-01-04"),
        ("2027-06-16", "2027-06-21"),
        ("2027-11-10", "2027-11-15"),
        ("2027-11-24", "2027-11-29"),
        ("2027-12-22", "2027-12-27"),
        # notices
        ("2014-12-23", "2014-12-30"),
        ("2015-06-30", "2015-07-06"),
        ("2021-06-15", "2021-06-21"),
        ("2020-12-21", "2020-12-28"),
        ("2025-01-07", "2025-01-13"),
        ("2013-10-01", "2013-10-25"),
        ("2018-12-24", "2019-02-01"),
        ("2019-02-26", "2019-03-05"),
        ("2019-03-05", "2019-03-08"),
        ("2023-01-31", "2023-02-24"),
        ("2023-03-14", "2023-03-21"),
        ("2025-09-30", "2025-11-19"),
        ("2025-12-16", "2025-12-23"),
        ("2025-12-23", "2025-12-29"),
        ("2024-03-12", "2024-03-15"),
    ],
)
def test_cot_release_dates(report: str, released: str) -> None:
    assert _releases(report) == [released]


def test_releases_never_go_back_in_time() -> None:
    reports = pd.Series(pd.date_range("2006-06-13", "2026-12-08", freq="7D"))
    monday = {"2018-12-25": "2018-12-24", "2019-01-01": "2018-12-31", "2025-11-11": "2025-11-10"}  # holiday Tuesdays
    reports = reports.replace({pd.Timestamp(k): pd.Timestamp(v) for k, v in monday.items()})
    released = cot_release_dates(reports)
    assert (released.diff().dropna() >= pd.Timedelta(0)).all()
    assert (released > reports).all()
    assert released.dt.day_of_week.max() <= 4


# --- download ------------------------------------------------------------------------------------------------------


def test_fetch_cot_gives_one_row_per_series() -> None:
    client, session = _client(FakeResponse([ROW]))
    got = fetch_cot(["005602"], dt.date(2026, 12, 1), dt.date(2026, 12, 24), client)
    assert got.errors == ()
    assert list(got.frame.columns) == ["series", "observed", "vintage", "value"]
    values = got.frame.set_index("series")["value"]
    assert values["005602:open_interest"] == 976610
    assert values["005602:prod_short"] == 560113
    assert len(values) == 5
    assert set(got.frame["observed"]) == {pd.Timestamp("2026-12-21")}
    assert set(got.frame["vintage"]) == {pd.Timestamp("2026-12-24")}  # the day after the 15:30 release
    where = session.calls[0][1]["$where"]
    assert "'005602'" in where
    assert "2026-12-01" in where


def test_fetch_cot_reads_every_page(monkeypatch) -> None:
    from commodities_quant import public_data

    monkeypatch.setattr(public_data, "COT_PAGE", 2)
    later = {**ROW, "report_date_as_yyyy_mm_dd": "2026-12-16T00:00:00.000"}
    other = {**ROW, "report_date_as_yyyy_mm_dd": "2026-12-14T00:00:00.000"}
    client, session = _client(FakeResponse([ROW, later]), FakeResponse([other]))
    got = fetch_cot(["005602"], dt.date(2026, 12, 1), dt.date(2026, 12, 24), client)
    assert got.frame["observed"].nunique() == 3
    assert [c[1]["$offset"] for c in session.calls] == [0, 2]


def test_fetch_cot_drops_unreadable_values_and_says_so(caplog) -> None:
    bad = {**ROW, "open_interest_all": "", "prod_merc_positions_long": "n/a"}
    del bad["m_money_positions_long_all"]
    client, _ = _client(FakeResponse([bad]))
    got = fetch_cot(["005602"], dt.date(2026, 12, 1), dt.date(2026, 12, 24), client)
    assert set(got.frame["series"]) == {"005602:prod_short", "005602:mm_short"}
    assert "3 value(s)" in caplog.text


@pytest.mark.parametrize(
    "answers",
    [
        [requests.ConnectionError("down")] * 3,
        [FakeResponse("busy", 503)] * 3,
        [FakeResponse("no", 404)],
        [FakeResponse(ValueError("not json"))],
        [FakeResponse({"message": "bad query"})],
    ],
)
def test_a_failed_download_is_reported_not_raised(answers: list[Any]) -> None:
    client, session = _client(*answers)
    got = fetch_cot(["005602"], dt.date(2026, 12, 1), dt.date(2026, 12, 24), client)
    assert got.frame.empty
    assert len(got.errors) == 1
    assert session.answers == []


def test_a_failure_on_the_second_page_returns_nothing(monkeypatch) -> None:
    from commodities_quant import public_data

    monkeypatch.setattr(public_data, "COT_PAGE", 1)
    client, _ = _client(FakeResponse([ROW]), FakeResponse("no", 400))
    got = fetch_cot(["005602"], dt.date(2026, 12, 1), dt.date(2026, 12, 24), client)
    assert got.frame.empty
    assert got.errors


def test_retry_then_success_and_waits_grow() -> None:
    waits: list[float] = []
    session = FakeSession(FakeResponse("busy", 429), requests.Timeout("slow"), FakeResponse([ROW]))
    client = HttpClient(session=session, retries=3, backoff=1.0, sleep=waits.append)
    assert not fetch_cot(["005602"], dt.date(2026, 12, 1), dt.date(2026, 12, 24), client).frame.empty
    assert waits == [1.0, 2.0]


def test_fetch_cot_arguments() -> None:
    client, _ = _client()
    with pytest.raises(ConfigError, match="code"):
        fetch_cot([], dt.date(2026, 1, 1), dt.date(2026, 2, 1), client)
    with pytest.raises(ConfigError, match="code"):
        fetch_cot(["005602' OR 1=1"], dt.date(2026, 1, 1), dt.date(2026, 2, 1), client)
    with pytest.raises(ConfigError, match="start"):
        fetch_cot(["005602"], dt.date(2026, 2, 1), dt.date(2026, 1, 1), client)


# --- store ---------------------------------------------------------------------------------------------------------


def _new(value: float = 1.0, observed: str = "2026-12-21", vintage: str = "2026-12-24", series: str = "a"):
    return pd.DataFrame(
        {
            "series": [series],
            "observed": pd.to_datetime([observed]),
            "vintage": pd.to_datetime([vintage]),
            "value": [value],
        }
    )


def test_the_same_download_twice_changes_nothing() -> None:
    day = dt.date(2026, 12, 24)
    first, added, revised = merge_vintages(None, _new(), day)
    assert (added, revised) == (1, 0)
    assert list(first.columns) == list(STORE_COLUMNS)
    again, added, revised = merge_vintages(first, _new(), dt.date(2027, 1, 5))
    assert (added, revised) == (0, 0)
    pd.testing.assert_frame_equal(again, first)


def test_a_revision_is_a_new_vintage_usable_the_day_after_the_download() -> None:
    first, _, _ = merge_vintages(None, _new(1.0), dt.date(2026, 12, 24))
    second, added, revised = merge_vintages(first, _new(2.0), dt.date(2027, 1, 5))
    assert (added, revised) == (0, 1)
    assert second["value"].tolist() == [1.0, 2.0]
    assert second["vintage"].tolist() == [pd.Timestamp("2026-12-24"), pd.Timestamp("2027-01-06")]
    third, _, revised = merge_vintages(second, _new(2.0), dt.date(2027, 1, 9))
    assert revised == 0  # compared with the latest vintage, not the first
    assert len(third) == 2


def test_old_dates_are_marked_reconstructed() -> None:
    frame = pd.concat([_new(), _new(observed="2020-01-07", vintage="2020-01-11")])
    out, _, _ = merge_vintages(None, frame, dt.date(2026, 12, 24))
    assert out.set_index("observed")["reconstructed"].to_dict() == {
        pd.Timestamp("2020-01-07"): True,
        pd.Timestamp("2026-12-21"): False,
    }


def test_cot_table_uses_the_first_release() -> None:
    fields = ("open_interest", "prod_long", "prod_short", "mm_long", "mm_short")
    rows = pd.concat([_new(float(i), series=f"005602:{f}") for i, f in enumerate(fields, 1)])
    store, _, _ = merge_vintages(None, rows, dt.date(2026, 12, 24))
    store, _, _ = merge_vintages(store, _new(99.0, series="005602:prod_long"), dt.date(2027, 1, 5))
    table = cot_table(store)
    row = table.iloc[0]
    assert len(table) == 1
    assert [row["code"], row["market"]] == ["005602", "005602"]
    assert [row[f] for f in fields] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert row["release_date"] == pd.Timestamp("2026-12-24")
    partial = cot_table(store[store["series"] != "005602:mm_short"])
    assert partial["mm_short"].isna().all()


@pytest.mark.live
def test_live_cot() -> None:
    got = fetch_cot(["005602"], dt.date(2026, 11, 1), dt.date(2026, 12, 24), HttpClient())
    assert got.errors == ()
    assert got.frame["observed"].nunique() >= 7

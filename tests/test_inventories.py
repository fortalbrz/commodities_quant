"""EIA inventories: release calendar, download, report, signal, and a key that never leaks (offline)."""

from __future__ import annotations

import datetime as dt
import logging
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
from typer.testing import CliRunner

from commodities_quant import ConfigError, DataNotFoundError, cli, services
from commodities_quant.instruments import load_instruments
from commodities_quant.panel import asset_panel
from commodities_quant.public_data import EIA_SERIES, HttpClient, eia_release_dates, fetch_eia
from commodities_quant.public_services import inventory_score
from tests.test_public_data import FakeResponse, FakeSession

runner = CliRunner()
KEY = "SECRETKEY0123456789"
TODAY = dt.date(2026, 12, 25)
WEEKS = pd.date_range("2018-01-05", "2026-12-18", freq="7D")


def _answer(values, weeks=WEEKS, total=None) -> FakeResponse:
    data = [
        {"period": str(w.date()), "series": "X", "value": str(v), "units": "MBBL"}
        for w, v in zip(weeks, values, strict=True)
    ]
    return FakeResponse({"response": {"total": str(total or len(data)), "data": data[::-1]}, "apiVersion": "2.1.10"})


def _client(*answers) -> HttpClient:
    return HttpClient(session=FakeSession(*answers), retries=1, sleep=lambda _: None)


def _released(kind: str, *weeks: str) -> list[str]:
    dates = eia_release_dates(pd.Series(pd.to_datetime(list(weeks))), kind)
    return [str(d.date()) for d in dates]


@pytest.fixture
def key(monkeypatch) -> str:
    monkeypatch.setenv("EIA_API_KEY", KEY)
    return KEY


# --- release calendar ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("week", "released"),
    [
        ("2026-12-11", "2026-12-16"),  # Wednesday
        # the exceptions EIA lists
        ("2026-01-16", "2026-01-22"),
        ("2026-05-22", "2026-05-28"),
        ("2026-11-06", "2026-11-12"),
        ("2027-07-02", "2027-07-08"),
        ("2028-01-14", "2028-01-20"),
        ("2025-12-19", "2025-12-29"),
        # announced delays
        ("2013-10-11", "2013-10-21"),
        ("2022-06-17", "2022-06-29"),
        ("2022-06-24", "2022-06-29"),
        ("2023-11-03", "2023-11-15"),
        ("2025-11-28", "2025-12-04"),
    ],
)
def test_petroleum_release(week: str, released: str) -> None:
    assert _released("petroleum", week) == [released]


@pytest.mark.parametrize(
    ("week", "released"),
    [
        ("2026-12-11", "2026-12-17"),  # Thursday
        ("2026-01-16", "2026-01-22"),  # a Monday holiday changes nothing
        ("2024-12-27", "2025-01-03"),
        ("2025-11-07", "2025-11-14"),
        ("2026-11-06", "2026-11-13"),
        ("2023-11-03", "2023-11-16"),
    ],
)
def test_gas_release(week: str, released: str) -> None:
    assert _released("gas", week) == [released]


@pytest.mark.parametrize(
    ("week", "released"),
    [
        ("2025-11-21", "2025-11-26"),
        ("2025-12-19", "2025-12-29"),
        ("2025-12-26", "2025-12-31"),
        ("2027-11-05", "2027-11-10"),
    ],
)
def test_gas_published_early_is_used_late_never_early(week: str, released: str) -> None:
    assert _released("gas", week)[0] >= released


# --- download --------------------------------------------------------------------------------------------------------


def test_fetch_eia_parses_text_values_and_cuts_the_dates() -> None:
    session = FakeSession(_answer([1.0, 2.0, 3.0], WEEKS[-3:]))
    got = fetch_eia(["crude"], dt.date(2026, 12, 10), TODAY, HttpClient(session=session), KEY)
    assert got.errors == ()
    assert got.frame["value"].tolist() == [2.0, 3.0]
    assert got.frame["observed"].tolist() == [pd.Timestamp("2026-12-11"), pd.Timestamp("2026-12-18")]
    assert got.frame["vintage"].tolist()[0] == pd.Timestamp("2026-12-17")
    assert set(got.frame["series"]) == {"crude"}
    url, params = session.calls[0]
    assert url.endswith("/v2/seriesid/PET.WCESTUS1.W")
    assert KEY not in url
    assert params == {"api_key": KEY}


@pytest.mark.parametrize(
    "answer",
    [
        FakeResponse("forbidden", 403),
        FakeResponse({"error": {"code": "API_KEY_INVALID", "message": KEY}}),
        FakeResponse(ValueError("no json")),
        _answer([1.0], WEEKS[-1:], total=9000),
        requests.ConnectionError(f"https://api.eia.gov/?api_key={KEY}"),
    ],
)
def test_failures_are_reported_without_the_key(answer, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    got = fetch_eia(["crude"], dt.date(2026, 12, 1), TODAY, _client(answer), KEY)
    assert got.frame.empty
    assert len(got.errors) == 1
    assert KEY not in got.errors[0]
    assert KEY not in caplog.text


def test_a_refused_key_says_what_to_check() -> None:
    got = fetch_eia(["crude"], dt.date(2026, 12, 1), TODAY, _client(FakeResponse("forbidden", 403)), KEY)
    assert "EIA_API_KEY" in got.errors[0]


def test_one_failed_series_keeps_the_others() -> None:
    client = _client(FakeResponse("x", 500), _answer([5.0], WEEKS[-1:]))
    got = fetch_eia(["crude", "gasoline"], dt.date(2026, 12, 1), TODAY, client, KEY)
    assert set(got.frame["series"]) == {"gasoline"}
    assert len(got.errors) == 1


def test_the_http_library_never_logs_the_key(caplog) -> None:
    caplog.set_level(logging.DEBUG)
    HttpClient(session=FakeSession())
    logging.getLogger("urllib3.connectionpool").debug(
        '%s://%s:%s "%s %s %s" %s %s',
        "https",
        "api.eia.gov",
        443,
        "GET",
        f"/v2/x?api_key={KEY}&a=1",
        "HTTP/1.1",
        200,
        9,
    )
    assert "api.eia.gov" in caplog.text
    assert KEY not in caplog.text


# --- metadata, services, signal --------------------------------------------------------------------------------------


def test_products_name_their_series() -> None:
    specs = load_instruments()
    assert {r: s.inventory for r, s in specs.items() if s.inventory} == {
        "CL": "crude",
        "RB": "gasoline",
        "HO": "distillate",
        "NG": "gas",
    }
    with pytest.raises(ConfigError, match="inventory"):
        load_instruments({"CL": {"inventory": "coal"}})


def _seasonal(shift_last: float = 0.0) -> np.ndarray:
    values = 100.0 + 10.0 * np.sin(2 * np.pi * WEEKS.day_of_year.to_numpy() / 365.25)
    values[-1] += shift_last
    return values


def test_fetch_and_report(seeded, key) -> None:
    client = _client(*[_answer(_seasonal(-20.0))] * len(EIA_SERIES))
    got = services.fetch_public(seeded, "eia", client=client, today=TODAY)
    assert got.errors == ()
    assert got.added == len(WEEKS) * len(EIA_SERIES)
    run = services.inventory_run(seeded)
    assert list(run.table["series"]) == list(EIA_SERIES)
    row = run.table.iloc[0]
    assert row["week"] == pd.Timestamp("2026-12-18")
    assert row["anomaly"] == pytest.approx(-20.0, abs=0.5)
    assert row["anomaly_pct"] == pytest.approx(-20.0 / _seasonal()[-1] * 100, abs=0.5)
    assert row["change"] == pytest.approx(_seasonal(-20.0)[-1] - _seasonal()[-2])
    assert KEY.encode() not in got.path.read_bytes()


def test_no_key_and_no_data(seeded, monkeypatch) -> None:
    for value in (None, "  "):
        if value is None:
            monkeypatch.delenv("EIA_API_KEY", raising=False)
        else:
            monkeypatch.setenv("EIA_API_KEY", value)
        with pytest.raises(ConfigError, match="EIA_API_KEY"):
            services.fetch_public(seeded, "eia", client=_client(), today=TODAY)
    with pytest.raises(DataNotFoundError, match="fetch-data eia"):
        services.inventory_run(seeded)


@pytest.fixture
def stocked(seeded, key):
    """ZS and ZC of the synthetic histories, pretending to be oil products so that the signal has prices."""
    names = {"ZS": "crude", "ZC": "gasoline"}
    specs = {r: replace(s, inventory=names.get(r, "")) for r, s in seeded.instruments.items()}
    settings = replace(seeded, instruments=specs)
    low = _seasonal() - np.where(pd.Timestamp("2023-06-01") <= WEEKS, 15.0, 0.0)
    services.fetch_public(
        settings,
        "eia",
        client=_client(_answer(low), _answer(_seasonal() + 0.01), *[_answer(_seasonal())] * 3),
        today=TODAY,
    )
    return settings


def _scores(settings, roots) -> pd.DataFrame:
    return inventory_score(settings, asset_panel(services.asset_frames(settings, roots, 1).frames), 5)


def test_low_stocks_are_a_long_position(stocked) -> None:
    run = services.backtest_run(stocked, "inventory", ["ZS", "ZC"], vol_window=20)
    assert run.result is not None
    assert run.result.frame["turnover"].sum() > 0
    score = _scores(stocked, ["ZS", "ZC"])["ZS"].dropna()
    assert (score > 0).all()
    with pytest.raises(ConfigError, match="inventory"):
        services.backtest_run(stocked, "inventory", ["ZM"], vol_window=20)


def test_the_score_ignores_what_was_published_later(stocked) -> None:
    before = _scores(stocked, ["ZS"])["ZS"]
    path = stocked.public_path("eia")
    store = pd.read_parquet(path)
    cut = before.dropna().index[len(before.dropna()) // 2]
    later = store["vintage"] > cut
    store.loc[later, "value"] *= 3.0
    store.to_parquet(path, index=False)
    after = _scores(stocked, ["ZS"])["ZS"]
    pd.testing.assert_series_equal(before[:cut], after[:cut])
    assert not before.equals(after)


# --- commands --------------------------------------------------------------------------------------------------------


def test_commands(seeded, tmp_path: Path, monkeypatch) -> None:
    cfg = ["--config", str(tmp_path / "config.toml")]
    monkeypatch.setattr(cli, "_today", lambda: TODAY)
    monkeypatch.delenv("EIA_API_KEY", raising=False)
    no_key = runner.invoke(cli.app, ["fetch-data", "eia", *cfg])
    assert no_key.exit_code == 2
    assert "register" in no_key.output
    listed = runner.invoke(cli.app, ["keys"])
    assert listed.exit_code == 0
    assert "EIA_API_KEY" in listed.output
    assert "missing" in listed.output
    monkeypatch.setenv("EIA_API_KEY", KEY)
    listed = runner.invoke(cli.app, ["keys"])
    assert "set" in listed.output
    assert KEY not in listed.output
    assert runner.invoke(cli.app, ["inventories", *cfg]).exit_code == 1
    monkeypatch.setattr(cli, "_http", lambda: _client(*[_answer(_seasonal())] * len(EIA_SERIES)))
    done = runner.invoke(cli.app, ["fetch-data", "eia", *cfg])
    assert done.exit_code == 0, done.output
    assert KEY not in done.output
    shown = runner.invoke(cli.app, ["inventories", *cfg])
    assert shown.exit_code == 0, shown.output
    assert "Cushing" in shown.output
    assert runner.invoke(cli.app, ["inventories", "--years", "0", *cfg]).exit_code == 2


@pytest.mark.live
@pytest.mark.skipif(not os.environ.get("EIA_API_KEY"), reason="EIA_API_KEY is not set")
def test_live_eia() -> None:
    got = fetch_eia(list(EIA_SERIES), dt.date(2026, 11, 1), TODAY, HttpClient(), os.environ["EIA_API_KEY"])
    assert got.errors == ()
    assert got.frame["series"].nunique() == len(EIA_SERIES)

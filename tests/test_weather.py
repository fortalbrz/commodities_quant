"""Weather and ENSO: groups as data, the two downloads, degree days and anomalies (offline, recorded formats)."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from commodities_quant import ConfigError, DataNotFoundError, cli, services
from commodities_quant.config import load_settings
from commodities_quant.public_data import HttpClient, fetch_oni, fetch_weather
from commodities_quant.weather import WeatherGroup, WeatherPoint, anomaly, load_weather_groups
from tests.test_public_data import FakeResponse, FakeSession

runner = CliRunner()
TODAY = dt.date(2026, 12, 25)
ONI = """ SEAS  YR   TOTAL   ANOM
  DJF 2026  26.00  -0.60
  ASO 2026  29.28   2.51
  SON 2026  29.44   2.73
  NDJ 2026  29.50   2.80
"""
A, B = WeatherPoint("A", 42.0, -93.6), WeatherPoint("B", 40.1, -89.4)


def _power(days: dict[str, tuple[float, float, float]], fill: float = -999.0) -> FakeResponse:
    names = ("T2M_MAX", "T2M_MIN", "PRECTOTCORR")
    parameter = {n: {d: v[i] for d, v in days.items()} for i, n in enumerate(names)}
    return FakeResponse({"properties": {"parameter": parameter}, "header": {"fill_value": fill}})


def _client(*answers) -> HttpClient:
    return HttpClient(session=FakeSession(*answers), retries=1, sleep=lambda _: None)


def _days(start: str, end: str, shift: float = 0.0) -> dict[str, tuple[float, float, float]]:
    return {f"{d:%Y%m%d}": (10.0 + d.year % 100 + shift, 0.0, 1.0) for d in pd.date_range(start, end)}


@pytest.fixture
def two(seeded):
    return replace(seeded, weather={"mine": WeatherGroup("mine", "Mine", (A, B))})


# --- groups ----------------------------------------------------------------------------------------------------------


def test_built_in_groups() -> None:
    groups = load_weather_groups()
    assert set(groups) == {"us_grains", "us_heating", "br_soy", "br_coffee"}
    assert len(groups["us_grains"].points) == 5
    for group in groups.values():
        for p in group.points:
            south = group.name.startswith("br_")
            assert (p.lat < 0) == south
            assert p.lon < 0


def test_config_replaces_and_adds_groups(tmp_path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        '[weather.br_soy]\npoints = [{ name = "Sinop", lat = -11.86, lon = -55.51 }]\n'
        '[weather.ar_soy]\ntitle = "Pampas"\npoints = [{ name = "Rosario", lat = -32.95, lon = -60.65 }]\n',
        encoding="utf-8",
    )
    groups = load_settings(path).weather
    assert [p.name for p in groups["br_soy"].points] == ["Sinop"]
    assert groups["ar_soy"].title == "Pampas"
    assert len(groups["us_grains"].points) == 5


@pytest.mark.parametrize(
    "table",
    [
        {"points": []},
        {},
        {"points": "x"},
        {"points": [{"name": "x", "lat": 91.0, "lon": 0.0}]},
        {"points": [{"name": "x", "lat": 0.0, "lon": 181.0}]},
        {"points": [{"name": "x", "lat": True, "lon": 0.0}]},
        {"points": [{"name": "", "lat": 0.0, "lon": 0.0}]},
        {"points": [{"name": "x", "lat": 0.0}]},
        {"points": [{"name": "x", "lat": 0.0, "lon": 0.0, "alt": 1}]},
        {"points": [{"name": "x", "lat": 0.0, "lon": 0.0}], "colour": "red"},
        {"points": [{"name": "x", "lat": 0.0, "lon": 0.0}, {"name": "y", "lat": 0.0, "lon": 0.0}]},
    ],
)
def test_malformed_groups(table) -> None:
    with pytest.raises(ConfigError, match="weather"):
        load_weather_groups({"g": table})


@pytest.mark.parametrize("name", ["enso", "a b", "../x", ""])
def test_group_names(name: str) -> None:
    with pytest.raises(ConfigError, match="weather"):
        load_weather_groups({name: {"points": [{"name": "x", "lat": 0.0, "lon": 0.0}]}})


# --- downloads -------------------------------------------------------------------------------------------------------


def test_fetch_weather_drops_the_fill_value() -> None:
    client = _client(_power({"20261221": (6.48, -1.36, 0.59), "20261222": (-999.0, 0.36, -999.0)}))
    got = fetch_weather(42.0, -93.6, dt.date(2026, 12, 21), dt.date(2026, 12, 22), client)
    assert got.errors == ()
    values = got.frame.set_index(["series", "observed"])["value"]
    assert values["42.00,-93.60:tmax", pd.Timestamp("2026-12-21")] == 6.48
    assert values["42.00,-93.60:tmin", pd.Timestamp("2026-12-22")] == 0.36
    assert len(values) == 4
    assert ((got.frame["vintage"] - got.frame["observed"]).dt.days == 3).all()


@pytest.mark.parametrize("answer", [FakeResponse("down", 500), FakeResponse([]), FakeResponse({"properties": {}})])
def test_a_failed_point_is_an_error(answer) -> None:
    got = fetch_weather(42.0, -93.6, dt.date(2026, 12, 21), dt.date(2026, 12, 22), _client(answer))
    assert got.frame.empty
    assert "42.00,-93.60" in got.errors[0]


def test_fetch_oni_dates_each_season() -> None:
    response = FakeResponse(None)
    response.text = ONI
    frame = fetch_oni(_client(response)).frame
    assert frame["observed"].dt.date.astype(str).tolist() == ["2026-02-28", "2026-10-31", "2026-11-30", "2027-01-31"]
    assert frame["vintage"].dt.date.astype(str).tolist() == ["2026-03-10", "2026-11-10", "2026-12-10", "2027-02-10"]
    assert frame["value"].tolist() == [-0.60, 2.51, 2.73, 2.80]
    assert set(frame["series"]) == {"oni"}


@pytest.mark.parametrize("text", ["", "<html>moved</html>", " SEAS YR TOTAL ANOM\n XXX 2026 1 2\n"])
def test_an_unreadable_oni_file_is_an_error(text: str) -> None:
    response = FakeResponse(None)
    response.text = text
    got = fetch_oni(_client(response))
    assert got.frame.empty
    assert got.errors


# --- calculations ----------------------------------------------------------------------------------------------------


def test_anomaly_exact_and_blind_to_the_future() -> None:
    days = pd.date_range("2020-01-01", "2024-12-31")
    x = pd.Series(np.random.default_rng(0).normal(size=len(days)), index=days)
    out = anomaly(x, window=5, years=3)
    total = x.rolling(5).sum()
    d = pd.Timestamp("2024-03-10")
    past = [total[pd.Timestamp(f"{y}-03-10")] for y in (2021, 2022, 2023)]
    assert out[d] == pytest.approx(total[d] - np.mean(past))
    assert out[: pd.Timestamp("2023-01-04")].isna().all()  # three earlier years are needed
    leap = pd.Timestamp("2024-02-29")
    assert out[leap] == pytest.approx(
        total[leap] - np.mean([total[pd.Timestamp(f"{y}-02-28")] for y in (2021, 2022, 2023)])
    )
    changed = x.copy()
    changed[days > d] += 100.0
    pd.testing.assert_series_equal(anomaly(changed, window=5, years=3)[:d], out[:d])


def test_anomaly_needs_every_year_and_good_arguments() -> None:
    days = pd.date_range("2020-01-01", "2024-12-31")
    x = pd.Series(1.0, index=days)
    x = x.where(x.index != pd.Timestamp("2022-03-08"))
    out = anomaly(x, window=5, years=3)
    assert np.isnan(out[pd.Timestamp("2024-03-10")])
    assert out[pd.Timestamp("2024-03-20")] == 0.0
    for window, years in ((0, 3), (5, 0)):
        with pytest.raises(ConfigError):
            anomaly(x, window=window, years=years)


# --- services and command --------------------------------------------------------------------------------------------


def test_weather_store_and_run(two) -> None:
    client = _client(_power(_days("2020-01-01", "2026-12-20")), _power(_days("2020-01-01", "2026-12-20", shift=20.0)))
    got = services.fetch_public(two, "weather", client=client, today=TODAY)
    assert got.errors == ()
    assert got.start == dt.date(1981, 1, 1)
    run = services.weather_run(two, "MINE", window=30, years=5)
    assert run.group.points == (A, B)
    last = run.frame.loc[pd.Timestamp("2026-12-20")]
    # A: max 36, min 0 -> mean 18, hdd 0.3; B: max 56 -> mean 28, cdd 9.7
    assert last["tmax"] == pytest.approx(46.0)
    assert last["hdd"] == pytest.approx(0.15)
    assert last["cdd"] == pytest.approx(4.85)
    assert last["rain"] == pytest.approx(1.0)
    assert last["available"] == pd.Timestamp("2026-12-23")
    assert last["rain_anomaly"] == pytest.approx(0.0)
    assert last["cdd_anomaly"] > 0  # every year is one degree warmer


def test_one_failed_point_keeps_the_others(two) -> None:
    client = _client(_power(_days("2026-12-01", "2026-12-20")), FakeResponse("down", 500))
    got = services.fetch_public(two, "weather", client=client, today=TODAY)
    assert len(got.errors) == 1
    assert got.added == 60
    assert services.weather_run(two, "mine").frame.empty  # a group mean of one point would be another series
    session = FakeSession(_power({}), _power(_days("2026-12-01", "2026-12-20")))
    again = services.fetch_public(two, "weather", client=HttpClient(session=session, retries=1), today=TODAY)
    assert again.added == 60
    assert [c[1]["start"] for c in session.calls] == ["20260822", "19810101"]  # each point from its own last day
    assert len(services.weather_run(two, "mine").frame) == 20


def test_first_values_are_kept_when_nasa_revises(two) -> None:
    first = _client(_power(_days("2026-12-01", "2026-12-20")), _power(_days("2026-12-01", "2026-12-20")))
    services.fetch_public(two, "weather", client=first, today=TODAY)
    changed = _power(_days("2026-12-01", "2026-12-20", shift=5.0))
    later = services.fetch_public(two, "weather", client=_client(changed, changed), today=dt.date(2027, 3, 1))
    assert later.revised == 40
    assert services.weather_run(two, "mine").frame["tmax"].iloc[-1] == pytest.approx(36.0)


def test_enso(two) -> None:
    response = FakeResponse(None)
    response.text = ONI
    assert services.fetch_public(two, "enso", client=_client(response), today=TODAY).added == 4
    frame = services.enso_frame(two)
    assert list(frame.columns) == ["season_end", "oni", "available", "regime"]
    assert frame["oni"].tolist() == [-0.60, 2.51, 2.73, 2.80]
    assert frame["regime"].tolist() == [0, 0, 0, 0]  # five seasons are needed


def test_run_errors(two) -> None:
    with pytest.raises(ConfigError, match="unknown weather group"):
        services.weather_run(two, "nope")
    with pytest.raises(DataNotFoundError, match="fetch-data weather"):
        services.weather_run(two, "mine")
    with pytest.raises(DataNotFoundError, match="fetch-data enso"):
        services.enso_frame(two)
    with pytest.raises(ConfigError, match="no weather group"):
        services.fetch_public(replace(two, weather={}), "weather", client=_client(), today=TODAY)


def test_weather_command(seeded, tmp_path, monkeypatch) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        config.read_text(encoding="utf-8")
        + '\n[weather.mine]\ntitle = "Mine"\npoints = [{ name = "A", lat = 42.0, lon = -93.6 }]\n',
        encoding="utf-8",
    )
    cfg = ["--config", str(config)]
    monkeypatch.setattr(cli, "_today", lambda: TODAY)
    missing = runner.invoke(cli.app, ["weather", "mine", *cfg])
    assert missing.exit_code == 1
    assert "fetch-data weather" in missing.output.replace("\n", " ")
    n_points = 1 + sum(len(g.points) for g in load_weather_groups().values())
    good = _power(_days("2020-01-01", "2026-12-20"))
    monkeypatch.setattr(cli, "_http", lambda: _client(FakeResponse("x", 500), *[good] * (n_points - 1)))
    partial = runner.invoke(cli.app, ["fetch-data", "weather", *cfg])
    assert partial.exit_code == 1
    assert "the rest was saved" in partial.output.replace("\n", " ")
    monkeypatch.setattr(cli, "_http", lambda: _client(*[good] * n_points))
    assert runner.invoke(cli.app, ["fetch-data", "weather", *cfg]).exit_code == 0
    shown = runner.invoke(cli.app, ["weather", "mine", "--years", "5", *cfg])
    assert shown.exit_code == 0, shown.output
    assert "2026-12-20" in shown.output
    assert runner.invoke(cli.app, ["weather", "nope", *cfg]).exit_code == 2
    assert runner.invoke(cli.app, ["weather", "mine", "--years", "0", *cfg]).exit_code == 2
    response = FakeResponse(None)
    response.text = ONI
    monkeypatch.setattr(cli, "_http", lambda: _client(response))
    assert runner.invoke(cli.app, ["fetch-data", "enso", *cfg]).exit_code == 0
    enso = runner.invoke(cli.app, ["weather", "enso", *cfg])
    assert enso.exit_code == 0
    assert "2.73" in enso.output


@pytest.mark.live
def test_live_sources() -> None:
    assert len(fetch_oni(HttpClient()).frame) > 900
    got = fetch_weather(42.0, -93.6, dt.date(2026, 12, 1), dt.date(2026, 12, 10), HttpClient())
    assert len(got.frame) == 30

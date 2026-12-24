"""Opus review of the infrastructure branch: each finding reproduced first."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError, services
from commodities_quant.universe import load_universe, members, membership, survivors, survivorship_bias
from commodities_quant.vintages import as_of, load_vintages, parse_dates, pit_series


def test_an_unparsable_universe_date_drops_the_row_instead_of_making_a_survivor(caplog) -> None:
    u = load_universe(
        pd.DataFrame(
            {
                "root": ["AA", "BB", "CC"],
                "listed": ["2010-01-01", "2010-01-01", "TBD"],
                "delisted": ["2015-06-30", "n/a", None],
            }
        )
    )
    assert u["root"].tolist() == ["AA"]
    assert "unparsable" in caplog.text
    assert survivors(u, "2024-12-31") == []


def test_mixed_date_formats_and_time_zones_are_read_not_dropped() -> None:
    t = pd.DataFrame(
        {
            "observed": ["2024-01-01", "2024-02-01", "2024-03-01"],
            "vintage": ["2024-01-10", "2024-02-10 15:00", "2024-03-10T09:00-05:00"],
            "value": [1.0, 2.0, 3.0],
        }
    )
    v = load_vintages(t)
    assert len(v) == 3
    assert v["vintage"].dt.tz is None
    assert pit_series(v, pd.DatetimeIndex(["2024-03-20"])).iloc[0] == 3.0
    assert as_of(v, "2024-03-12T00:00:00+02:00").tolist() == [1.0, 2.0, 3.0]  # a tz-aware day does not crash
    u = load_universe(pd.DataFrame({"root": ["CL"], "listed": ["2024-01-03T00:00:00Z"], "delisted": [None]}))
    assert len(u) == 1


def test_far_future_sentinels_do_not_overflow() -> None:
    t = pd.DataFrame({"observed": ["2024-01-01"], "vintage": ["9999-12-31"], "value": [1.0]})
    assert np.isnan(pit_series(load_vintages(t), pd.DatetimeIndex(["2024-06-01"])).iloc[0])
    u = load_universe(pd.DataFrame({"root": ["CL"], "listed": [None], "delisted": ["9999-12-31"]}))
    assert members(u, "2024-06-01") == ["CL"]


@pytest.mark.parametrize("far", ["9999-12-31", "9999-12-31T00:00:00Z", dt.date(9999, 12, 31)])
def test_parse_dates_clips_far_dates_and_still_rejects_bad_ones(far) -> None:
    got = parse_dates(pd.Series(["2024-01-02", far, "0001-01-01", "garbage", "2024-13-45", None], dtype=object))
    assert got.iloc[0] == pd.Timestamp("2024-01-02")
    assert got.iloc[1] == pd.Timestamp("2261-12-31")
    assert got.iloc[2] == pd.Timestamp("1678-01-01")
    assert got.iloc[3:].isna().all()


def test_members_lag_counts_business_days_like_membership() -> None:
    u = load_universe(
        pd.DataFrame({"root": ["CL", "NG"], "listed": ["2024-01-03", "2023-01-02"], "delisted": [None, None]})
    )
    assert members(u, "2024-01-03", lag=1) == ["NG"]
    assert members(u, "2024-01-04", lag=1) == ["CL", "NG"]
    sat = load_universe(pd.DataFrame({"root": ["CL"], "listed": ["2024-01-06"], "delisted": [None]}))  # a Saturday
    idx = pd.bdate_range("2024-01-02", periods=8)
    assert [d for d in idx if members(sat, d, lag=1) == ["CL"]] == [
        d for d in idx if membership(sat, idx, 1).loc[d, "CL"]
    ]


def test_universe_run_applies_the_lag_to_the_tradable_list(tmp_path) -> None:
    path = tmp_path / "u.csv"
    pd.DataFrame({"root": ["CL", "NG"], "listed": ["2024-01-03", None], "delisted": [None, None]}).to_csv(
        path, index=False
    )
    run = services.universe_run(path, when="2024-01-03", lag=1)
    assert run.members == ["NG"]
    assert run.survivors == ["CL", "NG"]


def test_the_delisting_day_return_is_in_the_point_in_time_series() -> None:
    idx = pd.bdate_range("2024-01-02", "2024-01-31")
    r = pd.DataFrame(0.0, index=idx, columns=["A", "B"])
    r.loc["2024-01-09", "B"] = -0.5  # B crashes on the day it is delisted: a holder at the close of the 8th lost it
    u = load_universe(pd.DataFrame({"root": ["A", "B"], "listed": [None, None], "delisted": [None, "2024-01-09"]}))
    s = survivorship_bias(r, u, lag=0)
    assert s.table.loc[2024, "pit"] == pytest.approx(-0.25)
    assert s.table.loc[2024, "bias"] == pytest.approx(0.25)


def test_roots_outside_the_universe_are_said_so(caplog) -> None:
    idx = pd.bdate_range("2024-01-02", periods=5)
    u = load_universe(pd.DataFrame({"root": ["CL"], "listed": [None], "delisted": [None]}))
    s = survivorship_bias(pd.DataFrame(0.001, index=idx, columns=["zs"]), u)
    assert np.isnan(s.mean_bias)
    assert "not in the universe" in s.note
    assert "zs" in caplog.text.lower()
    lower = survivorship_bias(pd.DataFrame(0.001, index=idx, columns=["cl"]), u)  # case does not matter
    assert lower.table["pit"].notna().all()


def test_an_empty_file_is_a_config_error(tmp_path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ConfigError, match="empty"):
        load_vintages(path)
    with pytest.raises(ConfigError, match="empty"):
        load_universe(path)

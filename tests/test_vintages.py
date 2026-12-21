"""Point-in-time handling of revised fundamentals (vintages)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.vintages import (
    as_of,
    final_values,
    first_release,
    load_vintages,
    lookahead_gap,
    pit_series,
    revision_stats,
)


def _table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "observed": ["2020-01-31", "2020-01-31", "2020-02-29", "2020-02-29"],
            "vintage": ["2020-02-15", "2020-03-15", "2020-03-15", "2020-04-15"],
            "value": [100.0, 104.0, 110.0, 108.0],
        }
    )


def _v() -> pd.DataFrame:
    return load_vintages(_table())


def test_as_of_reads_the_latest_revision_known_then() -> None:
    assert as_of(_v(), "2020-03-20").to_dict() == {pd.Timestamp("2020-01-31"): 104.0, pd.Timestamp("2020-02-29"): 110.0}
    assert as_of(_v(), "2020-02-20").to_dict() == {pd.Timestamp("2020-01-31"): 100.0}
    assert as_of(_v(), "2019-12-31").empty


def test_pit_series_is_the_latest_observation_with_its_latest_revision() -> None:
    idx = pd.DatetimeIndex(["2020-02-10", "2020-02-16", "2020-03-15", "2020-04-20"])
    out = pit_series(_v(), idx)
    assert np.isnan(out.iloc[0])
    assert out.iloc[1:].tolist() == [100.0, 110.0, 108.0]


def test_a_revision_of_an_older_observation_does_not_replace_the_newest() -> None:
    t = pd.concat([_table(), pd.DataFrame({"observed": ["2020-01-31"], "vintage": ["2020-05-01"], "value": [99.0]})])
    out = pit_series(load_vintages(t), pd.DatetimeIndex(["2020-04-20", "2020-05-02"]))
    assert out.tolist() == [108.0, 108.0]  # February is still the latest observation


def test_first_release_and_final_values_are_the_two_naive_reads() -> None:
    assert first_release(_v()).tolist() == [100.0, 110.0]
    assert final_values(_v()).tolist() == [104.0, 108.0]


def test_lookahead_gap_is_what_a_naive_backtest_imports() -> None:
    idx = pd.DatetimeIndex(["2020-02-16", "2020-03-15", "2020-04-20"])
    gap = lookahead_gap(_v(), idx)
    assert gap["pit"].tolist() == [100.0, 110.0, 108.0]
    assert gap["final"].tolist() == [104.0, 108.0, 108.0]
    assert gap["first"].tolist() == [100.0, 110.0, 110.0]
    assert gap["gap"].tolist() == [4.0, -2.0, 0.0]


def test_revision_stats_summarises_first_against_last() -> None:
    s = revision_stats(_v())
    assert s.table["revision"].tolist() == [4.0, -2.0]
    assert s.n == 2
    assert s.mean == pytest.approx(1.0)
    assert s.up_share == pytest.approx(0.5)
    assert np.isnan(s.t_stat)  # two observations are too few for a t statistic


def test_revision_stats_flags_a_bias() -> None:
    rng = np.random.default_rng(0)
    obs = pd.date_range("2015-01-31", periods=60, freq="ME")
    first = rng.normal(100, 5, 60)
    t = pd.concat(
        [
            pd.DataFrame({"observed": obs, "vintage": obs + pd.Timedelta(days=15), "value": first}),
            pd.DataFrame(
                {"observed": obs, "vintage": obs + pd.Timedelta(days=45), "value": first + 2 + rng.normal(0, 1, 60)}
            ),
        ]
    )
    s = revision_stats(load_vintages(t))
    assert s.mean == pytest.approx(2.0, abs=0.5)
    assert s.t_stat > 5
    assert s.up_share > 0.9


def test_same_vintage_duplicates_keep_the_last_row_and_bad_rows_are_dropped(caplog) -> None:
    t = pd.concat(
        [
            _table(),
            pd.DataFrame(
                {
                    "observed": ["2020-01-31", "2020-03-31"],
                    "vintage": ["2020-02-15", "2020-04-30"],
                    "value": [101.0, np.nan],
                }
            ),
        ]
    )
    v = load_vintages(t)
    assert v.loc[(v["observed"] == "2020-01-31") & (v["vintage"] == "2020-02-15"), "value"].tolist() == [101.0]
    assert len(v) == 4
    assert "dropped" in caplog.text


def test_load_vintages_maps_columns_and_rejects_missing_ones(tmp_path) -> None:
    path = tmp_path / "stocks.csv"
    _table().rename(columns={"observed": "period", "vintage": "published", "value": "stocks"}).to_csv(path, index=False)
    v = load_vintages(path, {"observed": "period", "vintage": "published", "value": "stocks"})
    assert len(v) == 4
    with pytest.raises(ConfigError, match="column"):
        load_vintages(_table().drop(columns="vintage"))


def test_pit_series_edge_cases() -> None:
    idx = pd.DatetimeIndex(["2020-02-16", "2020-04-20", "2020-06-30"])
    stale = pit_series(_v(), idx, max_age_days=30)
    assert stale.iloc[:2].tolist() == [100.0, 108.0]
    assert np.isnan(stale.iloc[2])  # last published 76 days earlier
    empty = pit_series(load_vintages(_table().iloc[:0]), idx)
    assert empty.isna().all()
    with pytest.raises(ConfigError, match="sorted"):
        pit_series(_v(), pd.DatetimeIndex(["2020-04-20", "2020-02-16"]))

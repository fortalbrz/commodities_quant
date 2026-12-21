"""A survivorship-aware universe: who was tradable when."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.universe import (
    apply_membership,
    load_universe,
    members,
    membership,
    survivors,
    survivorship_bias,
)

IDX = pd.bdate_range("2020-01-06", periods=10)  # 01-06 .. 01-17


def _u() -> pd.DataFrame:
    return load_universe(
        pd.DataFrame(
            {
                "root": ["A", "B", "C", "D", "E", "E"],
                "listed": [None, "2020-01-08", None, "2019-06-01", "2020-01-06", "2020-01-13"],
                "delisted": [None, "2020-01-14", "2020-01-10", None, "2020-01-08", None],
                "reason": ["", "merged", "stopped trading", "", "suspended", ""],
            }
        )
    )


def _days(col: pd.Series) -> list[int]:
    return [int(i) for i in np.flatnonzero(col.to_numpy())]


def test_membership_applies_a_lag_to_listings_and_stops_on_the_delisting_day() -> None:
    m = membership(_u(), IDX, lag=1)
    assert list(m.columns) == ["A", "B", "C", "D", "E"]
    assert _days(m["A"]) == list(range(10))  # no dates: always listed
    assert _days(m["B"]) == [3, 4, 5]  # listed on day 2, tradable a session later; delisted on day 6
    assert _days(m["C"]) == [0, 1, 2, 3]  # delisted on day 4: not tradable that day
    assert _days(m["D"]) == list(range(10))  # listed before the index starts: no lag
    assert _days(m["E"]) == [1, 6, 7, 8, 9]  # two spells (relisted)
    assert _days(membership(_u(), IDX, lag=0)["B"]) == [2, 3, 4, 5]


def test_members_and_survivors() -> None:
    assert members(_u(), "2020-01-09") == ["A", "B", "C", "D"]
    assert members(_u(), "2020-01-09", lag=2) == ["A", "C", "D"]  # B listed the day before: not yet after 2 days
    assert survivors(_u(), "2020-12-31") == ["A", "D", "E"]  # B and C are gone
    assert survivors(_u(), "2020-01-09") == ["A", "B", "C", "D"]


def test_bad_rows_are_dropped_with_a_log_and_bad_arguments_raise(caplog) -> None:
    u = load_universe(
        pd.DataFrame(
            {
                "root": ["a", None, "X"],
                "listed": ["2020-01-10", "2020-01-01", "2020-01-10"],
                "delisted": ["2020-01-10", None, "2020-01-09"],
            }
        )
    )
    assert u.empty  # listed == delisted and delisted < listed are empty spells; a missing root is no row
    assert "dropped" in caplog.text
    with pytest.raises(ConfigError, match="column"):
        load_universe(pd.DataFrame({"root": ["A"]}))
    with pytest.raises(ConfigError, match="lag"):
        membership(_u(), IDX, lag=-1)
    with pytest.raises(ConfigError, match="sorted"):
        membership(_u(), IDX[::-1])
    assert membership(_u(), pd.DatetimeIndex([])).shape == (0, 5)


def test_a_root_delisted_before_the_index_starts_is_never_a_member() -> None:
    u = load_universe(pd.DataFrame({"root": ["Z"], "listed": ["2010-01-01"], "delisted": ["2019-12-31"]}))
    assert not membership(u, IDX)["Z"].any()


def test_apply_membership_zeroes_positions_outside_the_universe() -> None:
    w = pd.DataFrame(1.0, index=IDX, columns=["A", "B", "C", "Q"])
    out = apply_membership(w, membership(_u(), IDX, lag=1))
    assert _days(out["B"] != 0) == [3, 4, 5]
    assert (out["Q"] == 0).all()  # not in the universe at all
    assert (out["A"] == 1.0).all()


def _returns(years: int = 3) -> pd.DataFrame:
    idx = pd.bdate_range("2018-01-01", periods=260 * years)
    rng = np.random.default_rng(1)
    r = pd.DataFrame(rng.normal(0.0004, 0.004, (len(idx), 3)), index=idx, columns=["A", "D", "C"])
    r["C"] = rng.normal(-0.002, 0.004, len(idx))  # C bleeds until it is delisted
    return r


def test_survivorship_bias_is_positive_when_the_losers_are_delisted() -> None:
    r = _returns()
    u = load_universe(
        pd.DataFrame(
            {"root": ["A", "D", "C"], "listed": [None, None, None], "delisted": [None, None, str(r.index[400].date())]}
        )
    )
    s = survivorship_bias(r, u, lag=1)
    assert (s.table["bias"].iloc[:2] > 0).all()  # the years in which C was alive
    assert s.mean_bias > 0
    assert s.table.index.tolist() == [2018, 2019, 2020]


def test_no_delistings_means_no_bias_and_all_delisted_means_nan() -> None:
    r = _returns()
    none = survivorship_bias(
        r, load_universe(pd.DataFrame({"root": ["A", "D", "C"], "listed": [None] * 3, "delisted": [None] * 3}))
    )
    assert none.table["bias"].abs().max() == 0.0
    gone = load_universe(pd.DataFrame({"root": ["A", "D", "C"], "listed": [None] * 3, "delisted": ["2020-06-01"] * 3}))
    s = survivorship_bias(r, gone)
    assert np.isnan(s.mean_bias)
    assert "no survivor" in s.note

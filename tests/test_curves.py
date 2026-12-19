"""Tests for CurveService using a fake source."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from commodities_quant.contracts import ExpiryRule
from commodities_quant.curves import CurveService
from commodities_quant.models import CURVE_COLUMNS, HISTORY_COLUMNS
from tests.helpers import make_spec


class FakeSource:
    def __init__(self, data: dict[str, dict[str, float]]):
        self.data = data
        self.calls: list[str] = []

    def history(self, code: str, spec) -> pd.Series:
        assert spec.root == code[: len(spec.root)]
        self.calls.append(code)
        d = self.data.get(code, {})
        return pd.Series(list(d.values()), index=pd.DatetimeIndex(list(d.keys())), dtype="float64")


ZS = make_spec()
BASE = dt.date(2026, 12, 8)
DATA = {
    "ZSF27": {"2026-12-07": 1100.0, "2026-12-08": 1101.0},
    "ZSH27": {"2026-12-07": 1110.0, "2026-12-08": 1111.0},
    "ZSK27": {"2026-12-07": 1120.0},  # no price on 12-08
    "ZSN27": {"2026-12-08": 1131.0},
}


def test_get_curve_exact_base_date_only():
    res = CurveService(FakeSource(DATA), ZS).get_curve(BASE, n=4)
    assert res.ok
    assert not res.error
    assert tuple(res.curve.columns) == CURVE_COLUMNS
    assert list(res.curve["contract"]) == ["ZSF27", "ZSH27", "ZSN27"]
    assert list(res.curve["last_price"]) == [1101.0, 1111.0, 1131.0]
    assert res.curve["maturity"].dtype == "datetime64[ns]"
    assert res.curve["maturity"].iloc[0] == pd.Timestamp("2027-01-14")


def test_get_curve_only_first_n_listed_contracts():
    src = FakeSource(DATA)
    res = CurveService(src, ZS).get_curve(BASE, n=2)
    assert list(res.curve["contract"]) == ["ZSF27", "ZSH27"]
    assert src.calls == ["ZSF27", "ZSH27"]


def test_get_curve_no_data_is_sentinel(caplog):
    with caplog.at_level("WARNING"):
        res = CurveService(FakeSource({}), ZS).get_curve(BASE, n=3)
    assert not res.ok
    assert res.curve.empty
    assert tuple(res.curve.columns) == CURVE_COLUMNS
    assert "2026-12-08" in res.error
    assert "2026-12-08" in caplog.text


def test_get_curve_caches_source_calls():
    src = FakeSource(DATA)
    svc = CurveService(src, ZS)
    svc.get_curve(BASE, n=2)
    svc.get_curve(dt.date(2026, 12, 7), n=2)
    assert src.calls == ["ZSF27", "ZSH27"]


def test_build_history_stacks_business_dates_and_fetches_once():
    src = FakeSource(DATA)
    df = CurveService(src, ZS).build_history(dt.date(2026, 12, 5), dt.date(2026, 12, 8), n=3)
    assert tuple(df.columns) == HISTORY_COLUMNS
    # 12-05/12-06 are a weekend: only 12-07 and 12-08 produce rows.
    assert list(df["base_date"].dt.strftime("%Y-%m-%d").unique()) == ["2026-12-07", "2026-12-08"]
    assert len(df) == 3 + 2  # 12-07: F,H,K ; 12-08: F,H (K missing; N beyond n=3)
    assert df["base_date"].dtype == "datetime64[ns]"
    assert df["maturity"].dtype == "datetime64[ns]"
    assert df["last_price"].dtype == "float64"
    assert df["contract"].dtype == object or str(df["contract"].dtype).startswith("str")
    assert len(src.calls) == len(set(src.calls))
    assert df.equals(df.sort_values(["base_date", "maturity"]).reset_index(drop=True))


def test_build_history_empty_is_sentinel_frame(caplog):
    with caplog.at_level("WARNING"):
        df = CurveService(FakeSource({}), ZS).build_history(dt.date(2026, 12, 7), dt.date(2026, 12, 8), n=2)
    assert df.empty
    assert tuple(df.columns) == HISTORY_COLUMNS
    assert caplog.text


def test_build_history_inverted_range_is_empty():
    df = CurveService(FakeSource(DATA), ZS).build_history(dt.date(2026, 12, 8), dt.date(2026, 12, 1), n=2)
    assert df.empty
    assert tuple(df.columns) == HISTORY_COLUMNS


def test_latest_curve_walks_back_to_last_available_day():
    # Sunday 12-13: nothing; Friday 12-11 nothing; data only up to 12-08.
    res = CurveService(FakeSource(DATA), ZS).latest_curve(dt.date(2026, 12, 13), n=2)
    assert res.ok
    assert list(res.curve["last_price"]) == [1101.0, 1111.0]


def test_latest_curve_nothing_within_lookback():
    res = CurveService(FakeSource(DATA), ZS).latest_curve(dt.date(2027, 6, 1), n=2, max_lookback=3)
    assert not res.ok
    assert res.curve.empty


def test_curve_for_non_soy_spec():
    kc = make_spec(
        root="KC",
        months="HKNUZ",
        expiry_rule=ExpiryRule("business_days_before_month_end", n=8),
        symbols={"yahoo": "{root}{month}{yy}.NYB"},
    )
    src = FakeSource({"KCH27": {"2026-12-08": 350.0}, "KCK27": {"2026-12-08": 345.0}})
    res = CurveService(src, kc).get_curve(BASE, n=3)
    assert list(res.curve["contract"]) == ["KCH27", "KCK27"]
    assert src.calls == ["KCZ26", "KCH27", "KCK27"]  # KCZ26 is live (expires 2026-12-18) but unpriced
    assert res.curve["maturity"].iloc[0] == pd.Timestamp(kc.expiry(2027, 3))


class RawSource:
    def __init__(self, series: object):
        self.series = series

    def history(self, code: str, spec) -> pd.Series:
        return self.series  # type: ignore[return-value]


def test_duplicate_source_dates_keep_last_instead_of_crashing():
    # Regression: a repeated date made series.loc[stamp] a Series and float() raised TypeError.
    dup = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2026-12-04", "2026-12-04"]))
    svc = CurveService(RawSource(dup), ZS)
    res = svc.get_curve(dt.date(2026, 12, 4), n=2)
    assert res.ok
    assert list(res.curve["last_price"]) == [2.0, 2.0]
    hist = svc.build_history(dt.date(2026, 12, 1), dt.date(2026, 12, 8), n=1)
    assert len(hist) == 1


def test_intraday_tz_aware_stamps_are_normalized():
    s = pd.Series([5.0, float("nan")], index=pd.DatetimeIndex(["2026-12-04 15:30", "2026-12-07 15:30"], tz="UTC"))
    res = CurveService(RawSource(s), ZS).get_curve(dt.date(2026, 12, 4), n=1)
    assert list(res.curve["last_price"]) == [5.0]
    assert not CurveService(RawSource(s), ZS).get_curve(dt.date(2026, 12, 7), n=1).ok  # NaN is not a price


def test_unusable_source_result_is_skipped(caplog):
    with caplog.at_level("WARNING"):
        res = CurveService(RawSource(None), ZS).get_curve(BASE, n=1)
    assert not res.ok
    assert "unusable history" in caplog.text


@pytest.mark.parametrize("n", [0, -1])
def test_non_positive_n_is_sentinel(n):
    res = CurveService(FakeSource(DATA), ZS).get_curve(BASE, n=n)
    assert not res.ok
    assert res.curve.empty

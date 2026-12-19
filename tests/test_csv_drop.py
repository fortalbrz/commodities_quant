"""Offline tests for the user-supplied CSV fallback provider."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from commodities_quant.models import HISTORY_COLUMNS
from commodities_quant.providers.csv_drop import CsvProvider

CSV = """base_date,contract,maturity,last_price
2026-12-03,sjch27,2027-02-26,27.50
2026-12-04,SJCH27,2027-02-26,27.75
2026-12-04,SJCF27,2026-12-29,27.73
2026-12-04,SJCK27,2027-04-29,not-a-number
2026-12-04,BAD,2027-04-29,1.0
bad-date,SJCN27,2027-06-29,27.9
"""


@pytest.fixture
def path(tmp_path: Path) -> Path:
    p = tmp_path / "drop.csv"
    p.write_text(CSV, encoding="utf-8")
    return p


def test_load_normalizes_and_drops_bad_rows(path):
    df = CsvProvider(path).load()
    assert list(df.columns) == list(HISTORY_COLUMNS)
    assert str(df["base_date"].dtype) == "datetime64[ns]"
    assert str(df["maturity"].dtype) == "datetime64[ns]"
    assert df["last_price"].dtype == "float64"
    assert list(df["contract"]) == ["SJCH27", "SJCF27", "SJCH27"]  # upper-cased, bad rows dropped, sorted by date
    assert list(df["base_date"].dt.date) == [dt.date(2026, 12, 3), dt.date(2026, 12, 4), dt.date(2026, 12, 4)]


def test_curve_history_filters_dates(path, instruments):
    sjc = instruments["SJC"]
    df = CsvProvider(path).curve_history(sjc, dt.date(2026, 12, 4), dt.date(2026, 12, 4))
    assert len(df) == 2
    assert set(df["contract"]) == {"SJCH27", "SJCF27"}
    assert len(CsvProvider(path).curve_history(sjc, dt.date(2026, 1, 1), dt.date(2026, 12, 31))) == 3


def test_curve_history_filters_root_exactly(tmp_path, instruments):
    p = tmp_path / "mixed.csv"
    p.write_text(
        "base_date,contract,maturity,last_price\n"
        "2026-12-04,ZSF27,2027-01-14,1258.0\n"
        "2026-12-04,SJCF27,2026-12-29,27.73\n"
        "2026-12-04,ZSXF27,2027-01-14,9.0\n",
        encoding="utf-8",
    )
    df = CsvProvider(p).curve_history(instruments["ZS"], dt.date(2026, 12, 4), dt.date(2026, 12, 4))
    assert list(df["contract"]) == ["ZSF27"]


def test_curve_history_maturity_comes_from_the_spec(tmp_path, instruments):
    p = tmp_path / "wrong.csv"
    p.write_text("base_date,contract,maturity,last_price\n2026-12-04,ZSF27,2030-01-01,1258.0\n", encoding="utf-8")
    df = CsvProvider(p).curve_history(instruments["ZS"], dt.date(2026, 12, 4), dt.date(2026, 12, 4))
    assert df["maturity"].iloc[0] == pd.Timestamp(instruments["ZS"].maturity("ZSF27"))
    assert df["maturity"].dtype == "datetime64[ns]"


def test_duplicates_keep_last(tmp_path):
    p = tmp_path / "dup.csv"
    p.write_text(
        "base_date,contract,maturity,last_price\n2026-12-04,SJCH27,2027-02-26,1.0\n2026-12-04,SJCH27,2027-02-26,2.0\n",
        encoding="utf-8",
    )
    df = CsvProvider(p).load()
    assert list(df["last_price"]) == [2.0]


def test_history_series_of_one_contract(path, instruments):
    sjc = instruments["SJC"]
    s = CsvProvider(path).history("sjch27", sjc)
    assert list(s.index) == [pd.Timestamp("2026-12-03"), pd.Timestamp("2026-12-04")]
    assert list(s) == [27.5, 27.75]
    assert s.dtype == "float64"
    assert CsvProvider(path).history("SJCZ99", sjc).empty
    assert CsvProvider(path).history("garbage", sjc).empty


def test_missing_file_returns_empty(tmp_path, instruments):
    df = CsvProvider(tmp_path / "nope.csv").load()
    assert df.empty
    assert list(df.columns) == list(HISTORY_COLUMNS)
    assert CsvProvider(tmp_path / "nope.csv").history("SJCH27", instruments["SJC"]).empty
    assert CsvProvider(tmp_path / "nope.csv").name == "csv"


def test_missing_columns_returns_empty(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    assert CsvProvider(p).load().empty

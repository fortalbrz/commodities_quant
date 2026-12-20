"""Tests for the shared result models."""

import datetime as dt

import pandas as pd

from commodities_quant.models import CURVE_COLUMNS, HISTORY_COLUMNS, ContractQuote, CurveResult, empty_history


def test_empty_history_has_canonical_dtypes():
    df = empty_history()
    assert df.empty
    assert tuple(df.columns) == HISTORY_COLUMNS
    assert str(df["base_date"].dtype) == "datetime64[ns]"
    assert str(df["maturity"].dtype) == "datetime64[ns]"
    assert str(df["last_price"].dtype) == "float64"
    assert pd.api.types.is_string_dtype(df["contract"]) or df["contract"].dtype == object


def test_empty_history_is_a_new_frame_each_call():
    a = empty_history()
    a["x"] = 1
    assert "x" not in empty_history().columns


def test_result_types():
    quote = ContractQuote("ZSF27", dt.date(2027, 1, 14), 1100.0)
    assert quote.contract == "ZSF27"
    result = CurveResult(ok=False, curve=pd.DataFrame(columns=list(CURVE_COLUMNS)), error="no data")
    assert not result.ok
    assert result.error == "no data"

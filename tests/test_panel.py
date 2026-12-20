"""Asset panel: unit pnl, rolled and traded masks on the union of the assets' dates."""

from __future__ import annotations

import numpy as np
import pandas as pd

from commodities_quant.panel import AssetPanel, asset_panel, carry_untraded, own_index
from tests.helpers import synthetic_frames

MON, TUE, WED, THU = (
    pd.Timestamp("2027-03-01"),
    pd.Timestamp("2027-03-02"),
    pd.Timestamp("2027-03-03"),
    pd.Timestamp("2027-03-04"),
)


def cont(days, ret, rolled=None) -> pd.DataFrame:
    return pd.DataFrame(
        {"base_date": days, "contract": "X", "price": 1.0, "ret": ret, "rolled": rolled or [False] * len(days)}
    )


def spread(days, pnl) -> pd.DataFrame:
    return pd.DataFrame({"base_date": days, "value": 1.0, "pnl": pnl, "rolled": [False] * len(days)})


def test_kinds_and_columns() -> None:
    panel = asset_panel({"ZS": cont([MON, TUE], [np.nan, 0.01]), "crush": spread([MON, TUE], [np.nan, 0.5])})
    assert isinstance(panel, AssetPanel)
    assert dict(panel.kinds) == {"ZS": "return", "crush": "price"}
    assert list(panel.pnl.columns) == ["ZS", "crush"]
    assert panel.pnl.loc[TUE, "ZS"] == 0.01
    assert panel.pnl.loc[TUE, "crush"] == 0.5
    assert panel.pnl.index.name == "base_date"


def test_union_index_and_traded() -> None:
    panel = asset_panel(
        {"A": cont([MON, TUE, WED], [0.0, 0.01, 0.02], [False, True, False]), "B": cont([TUE, WED, THU], [0.0] * 3)}
    )
    assert list(panel.pnl.index) == [MON, TUE, WED, THU]
    assert panel.traded["A"].tolist() == [True, True, True, False]
    assert panel.traded["B"].tolist() == [False, True, True, True]
    assert pd.isna(panel.pnl.loc[THU, "A"])
    assert pd.isna(panel.pnl.loc[MON, "B"])
    assert panel.rolled["A"].tolist() == [False, True, False, False]
    assert all(d == np.dtype(bool) for d in panel.rolled.dtypes)


def test_data_gap_is_traded_nan() -> None:
    panel = asset_panel({"A": cont([MON, TUE, WED], [0.0, np.nan, 0.02])})
    assert panel.traded["A"].tolist() == [True, True, True]
    assert pd.isna(panel.pnl.loc[TUE, "A"])


def test_bad_frames_skipped(caplog) -> None:
    panel = asset_panel(
        {
            "A": cont([MON], [0.0]),
            "EMPTY": cont([], []),
            "ODD": pd.DataFrame({"base_date": [MON], "price": [1.0]}),
            "NONE": None,
        }
    )
    assert list(panel.pnl.columns) == ["A"]
    for name in ("EMPTY", "ODD", "NONE"):
        assert name in caplog.text
    empty = asset_panel({"ODD": pd.DataFrame({"base_date": [MON]})})
    assert empty.pnl.empty
    assert list(empty.pnl.columns) == []


def test_duplicate_dates_keep_last(caplog) -> None:
    panel = asset_panel({"A": cont([MON, MON, TUE], [0.01, 0.02, 0.03])})
    assert panel.pnl.loc[MON, "A"] == 0.02
    assert "duplicate" in caplog.text


def test_carry_untraded() -> None:
    idx = pd.DatetimeIndex([MON, TUE, WED, THU])
    values = pd.DataFrame({"A": [1.0, 5.0, np.nan, 7.0], "B": [np.nan, 2.0, 3.0, 4.0]}, index=idx)
    traded = pd.DataFrame({"A": [True, False, True, False], "B": [False, True, False, True]}, index=idx)
    out = carry_untraded(values, traded)
    assert out["A"].tolist()[:2] == [1.0, 1.0]
    assert np.isnan(out["A"].iloc[2])
    assert np.isnan(out["A"].iloc[3])
    assert np.isnan(out["B"].iloc[0])
    assert out["B"].tolist()[1:] == [2.0, 2.0, 4.0]
    assert own_index(traded)["A"].tolist() == [0, 2]


def test_synthetic_panel_two_calendars() -> None:
    panel = asset_panel(synthetic_frames(3, 100, seed=1))
    assert not panel.traded["A00"].all()
    assert panel.traded["A01"].all()
    assert panel.rolled["A01"].sum() == 1

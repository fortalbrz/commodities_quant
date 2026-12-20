"""Tradable continuous series (offline, synthetic and seed data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from commodities_quant.continuous import CONTINUOUS_COLUMNS, actual_prices, continuous_series
from commodities_quant.models import HISTORY_COLUMNS
from commodities_quant.storage import load_history
from tests.helpers import make_spec

ZS = make_spec()  # default roll: five sessions before expiry -> ZSF27 rolls on 2027-01-07
DAYS = pd.bdate_range("2026-12-28", "2027-01-15")
ROLL = pd.Timestamp("2027-01-07")


def history(series: dict[str, dict[pd.Timestamp, float]]) -> pd.DataFrame:
    rows = [
        (day, code, pd.Timestamp(ZS.maturity(code)) if code.startswith("ZS") else pd.Timestamp("2027-03-12"), price)
        for code, points in series.items()
        for day, price in points.items()
    ]
    frame = pd.DataFrame(rows, columns=list(HISTORY_COLUMNS))
    return frame.astype({"base_date": "datetime64[ns]", "maturity": "datetime64[ns]", "last_price": "float64"})


def ramp(start: float, step: float, days=DAYS) -> dict[pd.Timestamp, float]:
    return {d: start + step * i for i, d in enumerate(days)}


@pytest.fixture
def two() -> pd.DataFrame:
    return history({"ZSF27": ramp(1000.0, 2.0), "ZSH27": ramp(1010.0, 3.0)})


def row(out: pd.DataFrame, day: str) -> pd.Series:
    found = out.loc[out["base_date"] == pd.Timestamp(day)]
    assert len(found) == 1
    return found.iloc[0]


def test_columns_and_dates(two) -> None:
    out = continuous_series(two, ZS)
    assert list(out.columns) == list(CONTINUOUS_COLUMNS)
    assert list(out["base_date"]) == list(DAYS)
    assert pd.isna(out["ret"].iloc[0])


def test_roll_day_books_old_contract(two) -> None:
    out = continuous_series(two, ZS)
    r = row(out, "2027-01-07")
    f = dict(ramp(1000.0, 2.0))
    assert r["contract"] == "ZSF27"
    assert r["rolled"]
    assert r["price"] == f[ROLL]
    assert r["ret"] == pytest.approx(f[ROLL] / f[pd.Timestamp("2027-01-06")] - 1)
    assert not row(out, "2027-01-06")["rolled"]


def test_day_after_roll_books_new_contract(two) -> None:
    out = continuous_series(two, ZS)
    r = row(out, "2027-01-08")
    h = dict(ramp(1010.0, 3.0))
    assert r["contract"] == "ZSH27"
    assert not r["rolled"]
    assert r["ret"] == pytest.approx(h[pd.Timestamp("2027-01-08")] / h[ROLL] - 1)


def test_ratio_adjusted_returns_equal_ret(two) -> None:
    out = continuous_series(two, ZS)
    np.testing.assert_allclose(out["ratio_adjusted"].pct_change().iloc[1:], out["ret"].iloc[1:], rtol=1e-12)
    assert out["ratio_adjusted"].iloc[-1] == out["price"].iloc[-1]


def test_difference_adjusted_changes_equal_price_changes(two) -> None:
    out = continuous_series(two, ZS)
    diffs = out["difference_adjusted"].diff().iloc[1:].to_numpy()
    booked_changes = (out["price"] - out["price"] / (1 + out["ret"])).iloc[1:].to_numpy()
    np.testing.assert_allclose(diffs, booked_changes, rtol=1e-12)
    assert out["difference_adjusted"].iloc[-1] == out["price"].iloc[-1]


def test_depth_two_books_the_next_contract(two) -> None:
    three = pd.concat([two, history({"ZSK27": ramp(1020.0, 1.0)})], ignore_index=True)
    out = continuous_series(three, ZS, depth=2)
    assert row(out, "2027-01-06")["contract"] == "ZSH27"
    assert row(out, "2027-01-08")["contract"] == "ZSK27"


def test_gap_breaks_chain_without_fill(two, caplog) -> None:  # Review Focus 2
    gap = two[~((two["contract"] == "ZSH27") & (two["base_date"] == pd.Timestamp("2027-01-11")))]
    out = continuous_series(gap, ZS).set_index("base_date")
    assert pd.isna(out.loc[pd.Timestamp("2027-01-11"), "price"])
    assert pd.isna(out.loc[pd.Timestamp("2027-01-11"), "ret"])
    assert pd.isna(out.loc[pd.Timestamp("2027-01-12"), "ret"])
    assert out.loc[: pd.Timestamp("2027-01-11"), "ratio_adjusted"].isna().all()
    assert out.loc[: pd.Timestamp("2027-01-11"), "difference_adjusted"].isna().all()
    assert out.loc[pd.Timestamp("2027-01-12") :, "ratio_adjusted"].notna().all()
    assert "NaN return" in caplog.text


def test_backfilled_rows_are_ignored(two) -> None:  # Review Focus 3
    actual = two.rename(columns={"last_price": "price"}).assign(source="actual")
    fake = actual.assign(source="backfilled", price=9999.0, contract="ZSK27")
    mixed = pd.concat([actual, fake, actual.head(1).assign(source="backfilled", price=9999.0)], ignore_index=True)
    out = continuous_series(mixed, ZS)
    pd.testing.assert_frame_equal(out, continuous_series(two, ZS))


def test_other_roots_dropped(two, caplog) -> None:
    zc = two.assign(contract=two["contract"].str.replace("ZS", "ZC"), last_price=1.0)
    out = continuous_series(pd.concat([two, zc], ignore_index=True), ZS)
    pd.testing.assert_frame_equal(out, continuous_series(two, ZS))
    assert "other roots" in caplog.text


def test_leading_rows_trimmed() -> None:
    late = DAYS[pd.Timestamp("2026-12-30") <= DAYS]
    out = continuous_series(history({"ZSF27": ramp(1000.0, 2.0, late), "ZSH27": ramp(1010.0, 3.0)}), ZS)
    assert out["base_date"].iloc[0] == pd.Timestamp("2026-12-30")


def test_empty_input_returns_empty_columns() -> None:
    for empty in (None, history({})):
        out = continuous_series(empty, ZS)
        assert out.empty
        assert list(out.columns) == list(CONTINUOUS_COLUMNS)


def test_actual_prices_contract() -> None:
    frame = history({"ZSF27": {DAYS[0]: 1.0}}).assign(contract=" zsf27 ")
    frame = pd.concat([frame, frame.assign(last_price=3.0), frame.assign(last_price=float("inf"))], ignore_index=True)
    out = actual_prices(frame, ZS)
    assert list(out.columns) == ["base_date", "contract", "price"]
    assert out.to_dict("records") == [{"base_date": DAYS[0], "contract": "ZSF27", "price": 2.0}]


def _long_history(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-06-01", "2027-12-31")
    codes = [ZS.code(y, m) for y in (2026, 2027, 2028) for m in ZS.months]
    series = {}
    for code in codes:
        mat = pd.Timestamp(ZS.maturity(code))
        live = days[(days <= mat) & (days >= mat - pd.Timedelta(days=500))]
        if len(live):
            steps = rng.normal(0, 0.01, len(live))
            series[code] = dict(zip(live, 1000 * np.exp(np.cumsum(steps)), strict=True))
    return history(series)


@pytest.mark.parametrize("cut", ["2026-09-15", "2026-12-24", "2027-01-07", "2027-06-24", "2027-11-02"])
def test_no_look_ahead_continuous(cut) -> None:  # Review Focus 4
    base = _long_history()
    stamp = pd.Timestamp(cut)
    bumped = base.assign(last_price=np.where(base["base_date"] > stamp, base["last_price"] * 1.37, base["last_price"]))
    cols = ["base_date", "contract", "price", "ret", "rolled"]
    a = continuous_series(base, ZS)
    b = continuous_series(bumped, ZS)
    pd.testing.assert_frame_equal(a.loc[a["base_date"] <= stamp, cols], b.loc[b["base_date"] <= stamp, cols])


def test_seed_zs_has_no_nan_returns(instruments) -> None:
    path = Path(__file__).resolve().parents[1] / "data" / "curves" / "zs_curve_history.parquet"
    if not path.exists():
        pytest.skip("seed data not present")
    seed = load_history(path)
    out = continuous_series(seed, instruments["ZS"])
    assert out["base_date"].iloc[0] >= pd.Timestamp("2025-04-01")
    # The seed lacks the front contract on a few dates (8 in the current file): exactly those rows and the rows after
    # them have NaN returns, nothing is filled.
    missing = out["price"].isna()
    expected_nan = missing | missing.shift(1, fill_value=False)
    assert (out["ret"].iloc[1:].isna() == expected_nan.iloc[1:]).all()
    assert int(missing.sum()) <= 10
    for day, code in zip(out.loc[missing, "base_date"], out.loc[missing, "contract"], strict=True):
        assert not ((seed["base_date"] == day) & (seed["contract"] == code)).any()
    assert out["rolled"].sum() >= 7  # about seven rolls a year over the seed's ~20 months


def test_timezone_aware_dates_are_accepted(two) -> None:  # final review, Important 1
    aware = two.assign(base_date=two["base_date"].dt.tz_localize("UTC"))
    pd.testing.assert_frame_equal(continuous_series(aware, ZS), continuous_series(two, ZS))

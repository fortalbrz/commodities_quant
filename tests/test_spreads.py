"""Spread series: booked packages, value, tradable pnl (offline, synthetic data)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ContractError
from commodities_quant.models import HISTORY_COLUMNS
from commodities_quant.spreads import (
    SPREAD_BASE_COLUMNS,
    calendar_spread,
    load_spreads,
    spread_contracts,
    spread_series,
)

SPREADS = load_spreads()
CRUSH = SPREADS["crush"]
FOB = SPREADS["fob_premium"]


def frame(points: dict[str, dict[pd.Timestamp, float]]) -> pd.DataFrame:
    rows = [(day, code, day, price) for code, series in points.items() for day, price in series.items()]
    out = pd.DataFrame(rows, columns=list(HISTORY_COLUMNS))
    return out.astype({"base_date": "datetime64[ns]", "maturity": "datetime64[ns]", "last_price": "float64"})


def ramp(days, start: float, step: float) -> dict[pd.Timestamp, float]:
    return {d: start + step * i for i, d in enumerate(days)}


def by_root(points: dict[str, dict[pd.Timestamp, float]]) -> dict[str, pd.DataFrame]:
    roots: dict[str, dict] = {}
    for code, series in points.items():
        roots.setdefault(code[:-3], {})[code] = series
    return {root: frame(p) for root, p in roots.items()}


ROLL = CRUSH.driver.roll_date("ZSX27")
DAYS = pd.bdate_range(pd.Timestamp(ROLL) - pd.Timedelta(days=7), pd.Timestamp(ROLL) + pd.Timedelta(days=7))
AROUND = {
    "ZSX27": ramp(DAYS, 1000, 2),
    "ZMZ27": ramp(DAYS, 300, 1),
    "ZLZ27": ramp(DAYS, 40, 0.1),
    "ZSF28": ramp(DAYS, 1010, 3),
    "ZMF28": ramp(DAYS, 305, 0.5),
    "ZLF28": ramp(DAYS, 41, 0.2),
}


def row(out: pd.DataFrame, day) -> pd.Series:
    found = out.loc[out["base_date"] == pd.Timestamp(day)]
    assert len(found) == 1
    return found.iloc[0]


def test_columns() -> None:
    out = spread_series(by_root(AROUND), CRUSH)
    assert tuple(out.columns) == (
        *SPREAD_BASE_COLUMNS,
        "contract_1",
        "price_1",
        "contract_2",
        "price_2",
        "contract_3",
        "price_3",
    )


def test_value_on_hand_numbers() -> None:
    days = pd.bdate_range("2027-03-01", "2027-03-02")
    points = {
        "ZSK27": dict.fromkeys(days, 1000.0),
        "ZMK27": dict.fromkeys(days, 300.0),
        "ZLK27": dict.fromkeys(days, 40.0),
    }
    out = spread_series(by_root(points), CRUSH)
    assert spread_contracts(CRUSH, dt.date(2027, 3, 1)) == ("ZSK27", "ZMK27", "ZLK27")
    assert out["value"].tolist() == pytest.approx([1.0, 1.0])  # 0.022*300 + 0.11*40 - 1000/100
    assert pd.isna(out["pnl"].iloc[0])
    assert out["pnl"].iloc[1] == pytest.approx(0.0)


def test_package_rolls_on_driver_roll_date() -> None:
    out = spread_series(by_root(AROUND), CRUSH)
    assert out.loc[out["rolled"], "base_date"].tolist() == [pd.Timestamp(ROLL)]
    on, after = row(out, ROLL), row(out, out.loc[out["base_date"] > pd.Timestamp(ROLL), "base_date"].iloc[0])
    assert (on["contract_1"], on["contract_2"], on["contract_3"]) == ("ZSX27", "ZMZ27", "ZLZ27")
    assert (after["contract_1"], after["contract_2"], after["contract_3"]) == ("ZSF28", "ZMF28", "ZLF28")


def test_pnl_is_booked_package_change() -> None:
    out = spread_series(by_root(AROUND), CRUSH)
    for i in range(1, len(out)):
        r, prev_day = out.iloc[i], out["base_date"].iloc[i - 1]
        codes = (r["contract_1"], r["contract_2"], r["contract_3"])
        expected = sum(
            c * (AROUND[k][r["base_date"]] - AROUND[k][prev_day])
            for c, k in zip(CRUSH.coefficients, codes, strict=True)
        )
        assert r["pnl"] == pytest.approx(expected)
    np.testing.assert_allclose(out["difference_adjusted"].diff().iloc[1:], out["pnl"].iloc[1:], atol=1e-12)
    assert out["difference_adjusted"].iloc[-1] == pytest.approx(out["value"].iloc[-1])


def test_missing_leg_price_gives_nan(caplog) -> None:
    gap_day = DAYS[3]
    points = {k: {d: p for d, p in v.items() if not (k == "ZMZ27" and d == gap_day)} for k, v in AROUND.items()}
    out = spread_series(by_root(points), CRUSH)
    assert pd.isna(row(out, gap_day)["value"])
    assert pd.isna(row(out, gap_day)["pnl"])
    assert pd.isna(row(out, DAYS[4])["pnl"])
    assert out.loc[out["base_date"] <= gap_day, "difference_adjusted"].isna().all()
    assert "NaN" in caplog.text


def test_rows_are_common_dates_and_pnl_spans_gaps() -> None:  # Review Focus 1
    days = pd.bdate_range("2027-03-01", "2027-03-05")
    only_zs = days[2]
    soy = {"SOYK27": {d: 400.0 + i for i, d in enumerate(days) if d != only_zs}}
    zs = {"ZSK27": {d: 1000.0 + 10 * i for i, d in enumerate(days)}}
    out = spread_series({"SOY": frame(soy), "ZS": frame(zs)}, FOB)
    assert pd.Timestamp(only_zs) not in set(out["base_date"])
    after = row(out, days[3])
    expected = 1.0 * (soy["SOYK27"][days[3]] - soy["SOYK27"][days[1]]) - 0.367437 * (
        zs["ZSK27"][days[3]] - zs["ZSK27"][days[1]]
    )
    assert after["pnl"] == pytest.approx(expected)
    assert out["pnl"].iloc[1:].notna().all()


def _long_crush(seed: int = 11) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-06-01", "2027-12-31")
    points = {}
    for root, start in (("ZS", 1000.0), ("ZM", 300.0), ("ZL", 40.0)):
        for year in (2026, 2027, 2028):
            for month in CRUSH.specs[root].months:
                code = CRUSH.specs[root].code(year, month)
                points[code] = dict(zip(days, start * np.exp(np.cumsum(rng.normal(0, 0.01, len(days)))), strict=True))
    return by_root(points)


@pytest.mark.parametrize("cut", ["2026-09-15", "2026-10-26", "2027-02-19", "2027-06-24", "2027-11-02"])
def test_no_look_ahead_spread(cut) -> None:  # Review Focus 4
    base = _long_crush()
    stamp = pd.Timestamp(cut)
    bumped = {
        r: f.assign(last_price=np.where(f["base_date"] > stamp, f["last_price"] * 1.37, f["last_price"]))
        for r, f in base.items()
    }
    a, b = spread_series(base, CRUSH), spread_series(bumped, CRUSH)
    cols = [
        "base_date",
        "value",
        "pnl",
        "rolled",
        "contract_1",
        "price_1",
        "contract_2",
        "price_2",
        "contract_3",
        "price_3",
    ]
    pd.testing.assert_frame_equal(a.loc[a["base_date"] <= stamp, cols], b.loc[b["base_date"] <= stamp, cols])


def test_fixed_package() -> None:
    out = spread_series(_long_crush(), CRUSH, contracts=("ZSN27", "ZMN27", "ZLN27"))
    assert set(out["contract_1"]) == {"ZSN27"}
    assert set(out["contract_3"]) == {"ZLN27"}
    assert not out["rolled"].any()
    assert out["pnl"].iloc[1:].notna().all()
    for bad in (("ZMN27", "ZSN27", "ZLN27"), ("ZSN27", "ZMN27")):
        with pytest.raises(ContractError):
            spread_series(_long_crush(), CRUSH, contracts=bad)


def test_calendar_spread() -> None:
    hist = _long_crush()["ZS"]
    out = calendar_spread(hist, CRUSH.specs["ZS"], near=1, far=2)
    np.testing.assert_allclose(out["value"], out["price_1"] - out["price_2"])
    first = out.iloc[0]
    assert (first["contract_1"], first["contract_2"]) == ("ZSN26", "ZSQ26")
    third = calendar_spread(hist, CRUSH.specs["ZS"], near=2, far=4).iloc[0]
    assert (third["contract_1"], third["contract_2"]) == ("ZSQ26", "ZSX26")
    for near, far in ((0, 1), (2, 2), (3, 1)):
        with pytest.raises(ContractError, match="near"):
            calendar_spread(hist, CRUSH.specs["ZS"], near=near, far=far)


def test_backfilled_and_missing_roots(caplog) -> None:
    hist = by_root(AROUND)
    zs = hist["ZS"].rename(columns={"last_price": "price"}).assign(source="actual")
    fake = zs.assign(source="backfilled", price=1.0)
    with_fake = {**hist, "ZS": pd.concat([zs, fake], ignore_index=True)}
    pd.testing.assert_frame_equal(spread_series(with_fake, CRUSH), spread_series(hist, CRUSH))
    out = spread_series({"ZS": hist["ZS"], "ZM": hist["ZM"]}, CRUSH)
    assert out.empty
    assert tuple(out.columns)[:5] == SPREAD_BASE_COLUMNS
    assert "ZL" in caplog.text

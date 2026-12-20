"""Tests for the proxy backfill (pure, synthetic, no network)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ContractError, backfill as bf
from commodities_quant.contracts import ExpiryRule
from commodities_quant.models import HISTORY_COLUMNS
from commodities_quant.storage import load_frame, save_history
from tests.helpers import make_spec

ZS = make_spec()
RESULT_COLUMNS = ["base_date", "position", "contract", "maturity", "price", "source"]
DATES = pd.bdate_range("2026-03-02", periods=24)


def make_history(series: dict[str, dict[int, float]], dates: pd.DatetimeIndex = DATES) -> pd.DataFrame:
    """Long HISTORY_COLUMNS frame from {code: {date_index: price}}."""
    rows = [
        {"base_date": dates[i].date(), "contract": code, "maturity": ZS.maturity(code), "last_price": price}
        for code, pts in series.items()
        for i, price in pts.items()
    ]
    return pd.DataFrame(rows, columns=list(HISTORY_COLUMNS))


def px(result: pd.DataFrame, code: str) -> pd.Series:
    """Price series of one contract indexed by position in DATES (missing dates absent)."""
    sub = result[result["contract"] == code]
    idx = DATES.get_indexer(pd.DatetimeIndex(sub["base_date"]))
    return pd.Series(sub["price"].to_numpy(), index=idx).sort_index()


def src(result: pd.DataFrame, code: str) -> pd.Series:
    """Source series of one contract indexed by position in DATES."""
    sub = result[result["contract"] == code]
    idx = DATES.get_indexer(pd.DatetimeIndex(sub["base_date"]))
    return pd.Series(sub["source"].to_numpy(), index=idx).sort_index()


def ramp(start: float, n: int, step: float = 0.5, first: int = 0) -> dict[int, float]:
    return {first + i: start + step * i + (i % 3) * 0.1 for i in range(n)}


def test_formula_three_contract_chain():
    n28 = ramp(1000.0, 20)
    n29 = {10 + i: 1100.0 + 2 * i for i in range(10)}
    res = bf.backfill_history(make_history({"ZSN28": n28, "ZSN29": n29}), ZS)
    got = px(res, "ZSN29")
    for s in range(10):
        assert got[s] == pytest.approx(n29[10] * n28[s] / n28[10], rel=1e-12)
    assert (src(res, "ZSN29")[:10] == "backfilled").all()
    assert (src(res, "ZSN29")[10:] == "actual").all()
    assert (src(res, "ZSN28") == "actual").all()


def test_recursion_chain_equals_product_of_ratios():
    n27 = ramp(900.0, 24)
    n28 = {4 + i: 1000.0 + 3 * i for i in range(20)}
    n29 = {9 + i: 1200.0 + i for i in range(15)}
    res = bf.backfill_history(make_history({"ZSN27": n27, "ZSN28": n28, "ZSN29": n29}), ZS)
    n28_bf = px(res, "ZSN28")
    n29_bf = px(res, "ZSN29")
    for s in range(4):
        assert n28_bf[s] == pytest.approx(n28[4] * n27[s] / n27[4], rel=1e-12)
        expect = n29[9] * (n28[4] * n27[s] / n27[4]) / n28[9]
        assert n29_bf[s] == pytest.approx(expect, rel=1e-12)
    for s in range(4, 9):
        assert n29_bf[s] == pytest.approx(n29[9] * n28[s] / n28[9], rel=1e-12)
    assert (src(res, "ZSN29")[:9] == "backfilled").all()


def test_proxy_missing_leaves_nothing():
    res = bf.backfill_history(make_history({"ZSN29": ramp(1100.0, 10, first=5)}), ZS)
    assert set(res["source"]) == {"actual"}
    assert len(res) == 10
    assert px(res, "ZSN29").index.min() == 5


def test_proxy_without_prices_before_anchor():
    # proxy starts after the anchor: nothing to apply backwards
    res = bf.backfill_history(
        make_history({"ZSN28": ramp(1000.0, 10, first=12), "ZSN29": ramp(1100.0, 12, first=8)}), ZS
    )
    assert (res["source"] == "actual").all()


def test_anchor_tolerance_uses_nearest_earlier_proxy_date():
    n28 = ramp(1000.0, 8)  # proxy ends at index 7
    n29 = ramp(1100.0, 10, first=10)  # anchor at index 10: 3 business days after 7
    res = bf.backfill_history(make_history({"ZSN28": n28, "ZSN29": n29}), ZS)
    got = px(res, "ZSN29")
    for s in range(8):
        assert got[s] == pytest.approx(n29[10] * n28[s] / n28[7], rel=1e-12)
    assert 8 not in got.index
    assert 9 not in got.index


def test_anchor_tolerance_exceeded_gives_nothing():
    n28 = ramp(1000.0, 4)  # ends at index 3
    n29 = ramp(1100.0, 10, first=12)  # 9 business days later
    res = bf.backfill_history(make_history({"ZSN28": n28, "ZSN29": n29}), ZS)
    assert (src(res, "ZSN29") == "actual").all()
    res2 = bf.backfill_history(make_history({"ZSN28": n28, "ZSN29": n29}), ZS, tolerance_bdays=10)
    assert (src(res2, "ZSN29") == "backfilled").sum() == 4


@pytest.mark.parametrize("bad", [0.0, -5.0])
def test_non_positive_anchor_is_skipped(bad):
    n29 = {10: bad, 11: 1100.0, 12: 1101.0}
    res = bf.backfill_history(make_history({"ZSN28": ramp(1000.0, 20), "ZSN29": n29}), ZS)
    assert (src(res, "ZSN29") == "actual").all()
    assert not np.isinf(res["price"]).any()


def test_zero_proxy_base_is_skipped():
    n28 = ramp(1000.0, 20)
    n28[10] = 0.0
    res = bf.backfill_history(make_history({"ZSN28": n28, "ZSN29": ramp(1100.0, 6, first=10)}), ZS)
    assert (src(res, "ZSN29") == "actual").all()


def test_actual_never_overwritten_and_gaps_not_filled():
    n28 = ramp(1000.0, 24)
    n29 = {10: 1100.0, 11: 1101.0, 14: 1105.0}  # gap at 12, 13
    h = make_history({"ZSN28": n28, "ZSN29": n29})
    res = bf.backfill_history(h, ZS)
    got = px(res, "ZSN29")
    assert 12 not in got.index
    assert 13 not in got.index
    for i, p in n29.items():
        assert got[i] == p
        assert src(res, "ZSN29")[i] == "actual"
    actual = res[res["source"] == "actual"]
    assert len(actual) == len(h)
    h = h.assign(base_date=pd.to_datetime(h["base_date"]).astype("datetime64[ns]"))
    merged = actual.merge(h, left_on=["base_date", "contract"], right_on=["base_date", "contract"])
    assert (merged["price"] == merged["last_price"]).all()


def test_positions_rank_across_a_roll():
    dates = pd.DatetimeIndex(["2026-07-13", "2026-07-14", "2026-07-15", "2026-07-16"])
    pts = dict.fromkeys(range(4), 1000.0)
    h = make_history({"ZSN26": pts, "ZSQ26": pts, "ZSU26": pts}, dates)
    res = bf.backfill_history(h, ZS)

    def pos(day: str, code: str) -> str:
        sel = res[(res["base_date"] == pd.Timestamp(day)) & (res["contract"] == code)]
        return sel["position"].iloc[0]

    assert ZS.maturity("ZSN26") == dt.date(2026, 7, 14)
    assert pos("2026-07-14", "ZSN26") == "SB01"
    assert pos("2026-07-14", "ZSQ26") == "SB02"
    assert pos("2026-07-15", "ZSQ26") == "SB01"
    assert pos("2026-07-15", "ZSU26") == "SB02"
    # expired contract is not a position any more
    gone = res[(res["base_date"] >= pd.Timestamp("2026-07-15")) & (res["contract"] == "ZSN26")]
    assert gone.empty


def test_positions_use_true_listing_even_if_contracts_missing_from_input():
    dates = pd.DatetimeIndex(["2026-07-15"])
    res = bf.backfill_history(make_history({"ZSU26": {0: 1000.0}}, dates), ZS)
    # ZSQ26 is live but absent: ZSU26 is still SB02
    assert res["position"].tolist() == ["SB02"]


def test_two_digit_year_codes_and_columns():
    res = bf.backfill_history(make_history({"ZSN28": ramp(1000.0, 20), "ZSN29": ramp(1100.0, 6, first=10)}), ZS)
    assert list(res.columns) == RESULT_COLUMNS
    assert res["contract"].str.fullmatch(r"ZS[FHKNQUX]\d{2}").all()
    assert set(res["source"]) <= {"actual", "backfilled"}
    assert pd.api.types.is_datetime64_any_dtype(res["base_date"])
    assert pd.api.types.is_float_dtype(res["price"])


def test_idempotent_on_own_actual_rows():
    h = make_history({"ZSN27": ramp(900.0, 24), "ZSN28": ramp(1000.0, 18, first=4), "ZSN29": ramp(1100.0, 10, first=9)})
    r1 = bf.backfill_history(h, ZS)
    again = bf.backfill_history(r1[r1["source"] == "actual"], ZS)
    pd.testing.assert_frame_equal(r1.reset_index(drop=True), again.reset_index(drop=True))
    # also accepts the full output (backfilled rows are ignored)
    full = bf.backfill_history(r1, ZS)
    pd.testing.assert_frame_equal(r1.reset_index(drop=True), full.reset_index(drop=True))


def test_shuffled_input_invariance():
    h = make_history({"ZSN27": ramp(900.0, 24), "ZSN28": ramp(1000.0, 18, first=4), "ZSN29": ramp(1100.0, 10, first=9)})
    shuffled = h.sample(frac=1.0, random_state=7).reset_index(drop=True)
    pd.testing.assert_frame_equal(bf.backfill_history(h, ZS), bf.backfill_history(shuffled, ZS))


def test_empty_inputs_return_empty_frame_with_columns():
    for empty in (pd.DataFrame(columns=list(HISTORY_COLUMNS)), pd.DataFrame(), None):
        res = bf.backfill_history(empty, ZS)  # type: ignore[arg-type]
        assert res.empty
        assert list(res.columns) == RESULT_COLUMNS


def test_garbage_rows_do_not_raise():
    good = make_history({"ZSN28": ramp(1000.0, 20), "ZSN29": ramp(1100.0, 6, first=10)})
    junk = pd.DataFrame(
        {
            "base_date": ["not-a-date", None, DATES[3].date(), DATES[3].date(), DATES[4].date(), DATES[4].date()],
            "contract": ["ZSN28", "ZSN28", "XX", "ZSN2028", "ZSM28", None],
            "maturity": [None, "x", None, None, None, None],
            "last_price": [1.0, 2.0, 3.0, 4.0, "abc", 5.0],
        }
    )
    res = bf.backfill_history(pd.concat([good, junk], ignore_index=True), ZS)
    clean = bf.backfill_history(good, ZS)
    pd.testing.assert_frame_equal(res.reset_index(drop=True), clean.reset_index(drop=True))


def test_missing_columns_return_empty():
    res = bf.backfill_history(pd.DataFrame({"foo": [1, 2]}), ZS)
    assert res.empty
    assert list(res.columns) == RESULT_COLUMNS


def test_nan_and_inf_prices_are_ignored():
    n28 = ramp(1000.0, 20)
    h = make_history({"ZSN28": n28, "ZSN29": {10: 1100.0, 11: np.nan, 12: np.inf}})
    res = bf.backfill_history(h, ZS)
    assert set(px(res, "ZSN29").index) == set(range(10, 11)) | set(range(10))


def test_actual_after_expiry_is_dropped():
    dates = pd.DatetimeIndex(["2026-07-14", "2026-07-15"])
    res = bf.backfill_history(make_history({"ZSN26": {0: 1000.0, 1: 1001.0}}, dates), ZS)
    assert len(res) == 1
    assert res["base_date"].iloc[0] == pd.Timestamp("2026-07-14")


def test_stale_row_of_contract_older_than_panel_does_not_empty_the_result():
    # Regression (probe A): a post-expiry ZSX25 row (expired 2025-11-14) dated 2026-01-02 used to raise KeyError in
    # the universe lookup, and the blanket except then returned an EMPTY result for the whole root.
    dates = pd.bdate_range("2026-01-02", periods=5)
    good = make_history({"ZSF27": ramp(1000.0, 5), "ZSH27": ramp(1010.0, 5)}, dates)
    stale = make_history({"ZSX25": {0: 1000.0}}, dates)
    res = bf.backfill_history(pd.concat([good, stale], ignore_index=True), ZS)
    pd.testing.assert_frame_equal(res, bf.backfill_history(good, ZS))
    assert len(res) == 10
    assert "ZSX25" not in set(res["contract"])


def test_stale_post_expiry_proxy_price_is_never_used():
    # Regression (probe B): ZSN26 expires 2026-07-14; a stale 500.0 dated 2026-07-17 used to become the proxy base
    # of ZSN27 (anchor 2026-07-20), doubling every backfilled price, and created a 'backfilled' row on 07-17.
    dates = pd.bdate_range("2026-07-01", "2026-07-24")
    n26 = {i: 1000.0 + i for i, d in enumerate(dates) if d <= pd.Timestamp("2026-07-14")}
    i17 = list(dates).index(pd.Timestamp("2026-07-17"))
    i20 = list(dates).index(pd.Timestamp("2026-07-20"))
    h = make_history({"ZSN26": {**n26, i17: 500.0}, "ZSN27": dict.fromkeys(range(i20, len(dates)), 1100.0)}, dates)
    res = bf.backfill_history(h, ZS)
    n27 = res[res["contract"] == "ZSN27"].set_index("base_date")
    base = n26[max(n26)]  # last live ZSN26 price (2026-07-14), within tolerance of the anchor
    assert n27.loc[pd.Timestamp("2026-07-01"), "price"] == pytest.approx(1100.0 * 1000.0 / base)
    assert n27["price"].max() < 1200.0
    assert pd.Timestamp("2026-07-17") not in n27.index
    assert not ((res["contract"] == "ZSN26") & (res["base_date"] > pd.Timestamp("2026-07-14"))).any()


def _b3_frame(root: str, mats: dict[str, str]) -> pd.DataFrame:
    days = pd.bdate_range("2025-10-15", periods=5)
    return pd.DataFrame(
        {
            "base_date": [d for d in days for _ in mats],
            "contract": [c for _ in days for c in mats],
            "maturity": [pd.Timestamp(m) for _ in days for m in mats.values()],
            "last_price": [400.0 + i for i in range(len(days) * len(mats))],
        }
    ).assign(contract=lambda df: df["contract"].str.replace("XXX", root))


@pytest.mark.parametrize("root", ["SOY", "SJC"])
def test_rows_of_other_roots_are_dropped(root, caplog):
    # Regression: SOY/SJC have their own listings and expiries (docs/data-sources-b3.md); the ZS calendar gave
    # wrong maturities (SOYH26 -> 2026-03-13 instead of 2026-02-18) and wrong positions.
    frame = _b3_frame(root, {"XXXH26": "2026-02-18", "XXXK26": "2026-04-16"})
    with caplog.at_level("INFO"):
        res = bf.backfill_history(frame, ZS)
    assert res.empty
    assert list(res.columns) == RESULT_COLUMNS
    assert "other roots" in caplog.text


def test_mixed_roots_only_backfill_zs_and_pivot():
    # Regression: concatenated ZS + SJC files gave duplicated (base_date, position) rows and to_wide raised.
    zs = make_history({"ZSF26": ramp(1000.0, 5), "ZSH26": ramp(1010.0, 5)}, pd.bdate_range("2025-10-15", periods=5))
    sjc = _b3_frame("SJC", {"XXXF26": "2025-12-29", "XXXH26": "2026-02-26"})
    res = bf.backfill_history(pd.concat([zs, sjc], ignore_index=True), ZS)
    assert set(res["contract"]) == {"ZSF26", "ZSH26"}
    assert not res.duplicated(["base_date", "position"]).any()
    wide = bf.to_wide(res)
    assert wide.shape == (5, 2)


def test_duplicates_are_averaged_deterministically():
    h = make_history({"ZSN28": {0: 1000.0}})
    dup = pd.concat([h, h.assign(last_price=1010.0)], ignore_index=True)
    res = bf.backfill_history(dup, ZS)
    assert res["price"].tolist() == [1005.0]
    assert res["price"].tolist() == bf.backfill_history(dup.iloc[::-1], ZS)["price"].tolist()


def test_n_positions_caps_output():
    h = make_history({"ZSN28": ramp(1000.0, 5), "ZSQ28": ramp(1001.0, 5), "ZSU28": ramp(1002.0, 5)})
    full = bf.backfill_history(h, ZS)
    lowest = int(full["position"].min()[2:])
    capped = bf.backfill_history(h, ZS, n_positions=lowest + 1)
    assert full["position"].nunique() == 3
    assert capped["position"].nunique() == 2
    assert capped["position"].max() == f"SB{lowest + 1:02d}"
    assert bf.backfill_history(h, ZS, n_positions=0).empty


def test_root_filter():
    h = make_history({"ZSN28": ramp(1000.0, 5)})
    other = h.assign(contract="ZCN28")
    mixed = pd.concat([h, other], ignore_index=True)
    res = bf.backfill_history(mixed, ZS)
    assert set(res["contract"]) == {"ZSN28"}


def test_to_wide():
    res = bf.backfill_history(make_history({"ZSN28": ramp(1000.0, 20), "ZSN29": ramp(1100.0, 6, first=10)}), ZS)
    wide = bf.to_wide(res)
    assert wide.index.name == "base_date"
    assert list(wide.columns) == sorted(wide.columns)
    assert all(c.startswith("SB") for c in wide.columns)
    first = res[res["base_date"] == DATES[0]].sort_values("position").iloc[0]
    assert wide.loc[DATES[0], first["position"]] == first["price"]
    srcs = bf.to_wide(res, value="source")
    assert srcs.loc[DATES[0], first["position"]] == "actual"
    assert (srcs.loc[DATES[0]].dropna() == "actual").sum() == 1
    assert bf.to_wide(bf.backfill_history(None, ZS)).empty  # type: ignore[arg-type]


def typed(h: pd.DataFrame) -> pd.DataFrame:
    """History frame with the storage schema dtypes."""
    return h.astype({"base_date": "datetime64[ns]", "maturity": "datetime64[ns]", "last_price": "float64"})


def test_backfill_files_roundtrip(tmp_path: Path):
    h = make_history({"ZSN28": ramp(1000.0, 20), "ZSN29": ramp(1100.0, 6, first=10)})
    src_path = tmp_path / "history.parquet"
    out_path = tmp_path / "sub" / "backfilled.parquet"
    assert save_history(typed(h), src_path)
    res = bf.backfill_files(src_path, out_path, ZS, n_positions=40)
    assert out_path.exists()
    stored = load_frame(out_path, columns=bf.RESULT_COLUMNS)
    pd.testing.assert_frame_equal(stored.reset_index(drop=True), res.reset_index(drop=True))
    assert (res["source"] == "backfilled").any()
    assert [p.name for p in out_path.parent.iterdir()] == ["backfilled.parquet"]


def test_backfill_files_passes_root_and_skips_empty_result(tmp_path: Path):
    src_path = tmp_path / "soy.parquet"
    soy = _b3_frame("SOY", {"XXXH26": "2026-02-18"})
    assert save_history(typed(soy), src_path)
    out_path = tmp_path / "out.parquet"
    assert bf.backfill_files(src_path, out_path, ZS).empty  # SOY rows only: nothing to backfill, nothing written
    assert not out_path.exists()
    zs = make_history({"ZSN28": ramp(1000.0, 3)})
    assert save_history(typed(zs), src_path)
    assert bf.backfill_files(src_path, out_path, make_spec(root="ZC")).empty
    assert len(bf.backfill_files(src_path, out_path, ZS)) == 3


def test_backfill_files_missing_input_is_sentinel(tmp_path: Path):
    res = bf.backfill_files(tmp_path / "nope.parquet", tmp_path / "out.parquet", ZS)
    assert res.empty
    assert list(res.columns) == RESULT_COLUMNS
    assert not (tmp_path / "out.parquet").exists()


def test_backfill_files_invalid_schema_is_sentinel(tmp_path: Path):
    src_path = tmp_path / "history.parquet"
    pd.DataFrame({"foo": [1.0]}).to_parquet(src_path)
    assert bf.backfill_files(src_path, tmp_path / "out.parquet", ZS).empty
    assert not (tmp_path / "out.parquet").exists()


def test_backfill_files_write_failure_is_sentinel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src_path = tmp_path / "history.parquet"
    assert save_history(typed(make_history({"ZSN28": ramp(1000.0, 3)})), src_path)
    monkeypatch.setattr(bf, "save_frame", lambda *_a, **_k: False)
    res = bf.backfill_files(src_path, tmp_path / "out.parquet", ZS)
    assert res.empty
    assert list(res.columns) == RESULT_COLUMNS


def test_unparseable_date_column_is_sentinel(monkeypatch: pytest.MonkeyPatch):
    def boom(*_args: object, **_kwargs: object) -> None:
        raise ValueError("boom")

    monkeypatch.setattr(bf.pd, "to_datetime", boom)
    assert bf.backfill_history(make_history({"ZSN28": {0: 1000.0}}), ZS).empty


def test_tz_aware_dates_are_made_naive():
    h = make_history({"ZSN28": ramp(1000.0, 3)})
    h["base_date"] = pd.to_datetime(h["base_date"]).dt.tz_localize("UTC")
    res = bf.backfill_history(h, ZS)
    assert len(res) == 3
    assert res["base_date"].dt.tz is None


def test_unexpected_failure_returns_empty(monkeypatch: pytest.MonkeyPatch):
    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(bf, "_backfill_root", boom)
    assert bf.backfill_history(make_history({"ZSN28": {0: 1000.0}}), ZS).empty


def test_proxy_that_ends_before_anchor_window_has_nothing_to_fill():
    # proxy exists only AFTER the anchor date, so no target dates remain
    h = make_history({"ZSN28": {12: 1000.0, 13: 1001.0}, "ZSN29": {10: 1100.0, 12: 1101.0}})
    res = bf.backfill_history(h, ZS)
    assert (res["source"] == "actual").all()


# --- genericity -----------------------------------------------------------------------------------------------------


def test_backfill_non_backfill_spec_raises(instruments):
    with pytest.raises(ContractError, match="backfill"):
        bf.backfill_history(make_history({}), instruments["SOY"])
    with pytest.raises(ContractError, match="backfill"):
        bf.backfill_files("in.parquet", "out.parquet", instruments["SOY"])


def test_position_labels_use_the_prefix():
    h = make_history({"ZSN28": ramp(1000.0, 3)})
    labels = set(bf.backfill_history(h, make_spec(position_prefix="")).loc[:, "position"])
    assert all(label.startswith("ZS") for label in labels)


def test_backfill_year_boundary_product():
    # Expiry in the previous month (last session of the month before delivery): XXF26 expires 2025-12-31.
    spec = make_spec(
        root="XX",
        months="FG",
        expiry_rule=ExpiryRule("business_days_before_month_end", n=0, month_offset=-1),
        position_prefix="",
    )
    days = pd.bdate_range("2025-01-02", "2026-12-15")
    rows = []
    for code, listed in (
        ("XXF26", "2025-01-02"),
        ("XXG26", "2025-01-02"),
        ("XXF27", "2025-10-01"),
        ("XXG27", "2025-10-01"),
    ):
        mat = pd.Timestamp(spec.maturity(code))
        for i, day in enumerate(days):
            if pd.Timestamp(listed) <= day <= mat:
                rows.append({"base_date": day, "contract": code, "maturity": mat, "last_price": 100.0 + i * 0.1})
    out = bf.backfill_history(pd.DataFrame(rows, columns=list(HISTORY_COLUMNS)), spec)
    # January 2025: XXG25 (absent from the input, expires 2025-01-31) is XX01, so the four inputs rank XX02..XX05
    assert set(out["position"]) == {"XX01", "XX02", "XX03", "XX04", "XX05"}
    jan = out.loc[out["base_date"] == pd.Timestamp("2025-01-15")].set_index("position")["contract"]
    assert jan.to_dict() == {"XX02": "XXF26", "XX03": "XXG26", "XX04": "XXF27", "XX05": "XXG27"}
    filled = out.loc[out["source"] == "backfilled"]
    assert set(filled["contract"]) == {"XXF27", "XXG27"}
    assert (filled["price"] > 0).all()
    front = out.loc[out["position"] == "XX01"].set_index("base_date")["contract"]
    assert front.loc[pd.Timestamp("2025-12-31")] == "XXF26"
    assert front.loc[pd.Timestamp("2026-01-02")] == "XXG26"
    assert front.loc[pd.Timestamp("2026-02-02")] == "XXF27"


def test_seed_backfill_reproduces(instruments):
    root = Path(__file__).resolve().parents[1] / "data"
    if not (root / "curves" / "zs_curve_history.parquet").exists():
        pytest.skip("seed data not present")
    history = load_frame(root / "curves" / "zs_curve_history.parquet")
    out = bf.backfill_history(history, instruments["ZS"], n_positions=18)
    expected = load_frame(root / "backfill" / "zs_backfilled.parquet")
    pd.testing.assert_frame_equal(out.reset_index(drop=True), expected, check_dtype=False)

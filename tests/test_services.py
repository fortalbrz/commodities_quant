"""Orchestration shared by the CLI and the HTTP API."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import DataNotFoundError, services
from commodities_quant.carry import roll_yield
from commodities_quant.continuous import continuous_series
from commodities_quant.seasonality import seasonal_profile
from commodities_quant.spreads import spread_series
from commodities_quant.storage import load_history, save_frame


def test_stored_history_missing_raises(seeded) -> None:
    with pytest.raises(DataNotFoundError, match="CL") as info:
        services.stored_history(seeded, "CL")
    assert str(seeded.data_dir) not in str(info.value)
    assert services.stored_history(seeded, "zs").equals(load_history(seeded.history_path("ZS")))


def test_continuous_and_carry_equal_library(seeded) -> None:
    spec = seeded.spec("ZS")
    hist = load_history(seeded.history_path("ZS"))
    pd.testing.assert_frame_equal(services.continuous(seeded, "ZS"), continuous_series(hist, spec))
    pd.testing.assert_frame_equal(services.carry(seeded, "ZS", near=1, far=2), roll_yield(hist, spec, near=1, far=2))
    pd.testing.assert_frame_equal(services.continuous(seeded, "ZS", frame=hist.head(30)),
                                  continuous_series(hist.head(30), spec))  # fmt: skip


def test_slice_after_compute(seeded) -> None:
    full = services.continuous(seeded, "ZS")
    cut = pd.Timestamp("2026-10-01")
    part = services.continuous(seeded, "ZS", start=cut, end="2026-11-30")
    expected = full[(full["base_date"] >= cut) & (full["base_date"] <= pd.Timestamp("2026-11-30"))]
    pd.testing.assert_frame_equal(part, expected.reset_index(drop=True))
    assert np.isfinite(part["ret"].iloc[0])  # computed on the full history, then sliced
    assert services.continuous(seeded, "ZS", start="2027-01-01").empty


def test_curve_exact_date(seeded) -> None:
    latest = services.curve(seeded, "ZS")
    assert latest.base_date == pd.Timestamp("2026-12-08")
    assert list(latest.rows.columns) == ["contract", "maturity", "last_price"]
    assert len(latest.rows) == 3
    assert (latest.unit, latest.currency) == ("USc/bu", "USD")
    with pytest.raises(DataNotFoundError, match="2026-12-05"):
        services.curve(seeded, "ZS", date="2026-12-05")  # a Saturday: exact match only
    assert services.curve(seeded, "ZS", date="2026-12-04").base_date == pd.Timestamp("2026-12-04")


def test_curve_backfilled(seeded) -> None:
    with pytest.raises(DataNotFoundError, match="backfill"):
        services.curve(seeded, "ZS", backfilled=True)
    frame = pd.DataFrame({"base_date": pd.to_datetime(["2026-12-08"] * 2), "position": ["SB01", "SB02"],
                          "contract": ["ZSF27", "ZSH27"], "maturity": pd.to_datetime(["2027-01-14", "2027-03-12"]),
                          "price": [1000.0, 1010.0], "source": ["actual", "actual"]})  # fmt: skip
    assert save_frame(frame, seeded.backfill_path("ZS"))
    view = services.curve(seeded, "ZS", backfilled=True)
    assert list(view.rows["position"]) == ["SB01", "SB02"]


def test_spread_and_legs(seeded) -> None:
    spec = seeded.spread("crush")
    legs = {r: load_history(seeded.history_path(r)) for r in ("ZS", "ZM", "ZL")}
    pd.testing.assert_frame_equal(services.spread(seeded, "crush"), spread_series(legs, spec, depth=1))
    seeded.history_path("ZL").unlink()
    with pytest.raises(DataNotFoundError, match="ZL"):
        services.spread(seeded, "crush")


def test_seasonal_root_and_spread(seeded) -> None:
    view = services.seasonal(seeded, "ZS", by="month")
    rets = continuous_series(load_history(seeded.history_path("ZS")), seeded.spec("ZS")).set_index("base_date")["ret"]
    expected = seasonal_profile(pd.Series(np.log1p(rets.to_numpy(dtype=float)), index=rets.index), by="month")
    pd.testing.assert_frame_equal(view.profile, expected)
    assert view.unit == "log"
    crush = services.seasonal(seeded, "crush", by="week")
    assert crush.unit == seeded.spread("crush").unit

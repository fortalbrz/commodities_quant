"""Offline tests for the B3 mirror provider (a product recovered from its B3 cross-listing, e.g. ZS from SJC)."""

from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from commodities_quant.contracts import Mirror
from commodities_quant.curves import CurveService
from commodities_quant.models import HISTORY_COLUMNS
from commodities_quant.providers.b3 import B3Provider, parse_settlement
from commodities_quant.providers.b3_mirror import B3MirrorProvider, mirror_to_spec
from tests.test_b3 import FakeSession

FIXTURE = Path(__file__).parent / "fixtures" / "b3_trade_information_20261204.csv"
D = dt.date
#: bshare's US$/bag per CME cent/bushel; the metadata factor 45.36 is its inverse.
BAG_PER_CENT_BUSHEL = 60 / 27.216 / 100


@pytest.fixture
def raw() -> bytes:
    return FIXTURE.read_bytes()


@pytest.fixture
def zs(instruments):
    return instruments["ZS"]


@pytest.fixture
def sjc(raw, instruments) -> pd.DataFrame:
    return parse_settlement(raw, instruments["SJC"])


def _provider(raw: bytes) -> B3MirrorProvider:
    return B3MirrorProvider(b3=B3Provider(session=FakeSession({"2026-12-04": raw}), pause=0))


def test_factor_is_the_inverse_of_the_bag_conversion(zs):
    assert zs.mirror.factor == pytest.approx(1 / BAG_PER_CENT_BUSHEL, rel=1e-12)


def test_mirror_inverts_the_bag_conversion(sjc, zs):
    out = mirror_to_spec(sjc, zs)
    assert list(out.columns) == list(HISTORY_COLUMNS)
    row = out.set_index("contract").loc["ZSF27"]
    assert row["last_price"] == pytest.approx(1258.0)  # 27.7337 * 45.36, snapped to the 0.25 tick
    assert row["maturity"] == pd.Timestamp(zs.maturity("ZSF27"))
    assert str(out["maturity"].dtype) == "datetime64[ns]"
    assert out["contract"].str.startswith("ZS").all()
    back = out.set_index("contract")["last_price"] * BAG_PER_CENT_BUSHEL
    original = sjc.set_index("contract").rename(index=lambda c: "ZS" + c[3:])["last_price"]
    assert (back - original).abs().max() < 1e-3


def test_raw_inversion_without_tick(sjc, zs):
    untick = dataclasses.replace(zs, mirror=Mirror(zs.mirror.spec, zs.mirror.factor, None))
    out = mirror_to_spec(sjc, untick).set_index("contract")
    assert out.loc["ZSF27", "last_price"] == pytest.approx(27.7337 * 45.36)


def test_empty_and_calendar_filters(sjc, zs):
    assert mirror_to_spec(sjc.iloc[0:0], zs).empty
    bad = sjc.iloc[:2].copy()
    bad["contract"] = ["SJCG27", "SJCF27"]  # Feb is not a ZS month
    bad["base_date"] = [pd.Timestamp("2026-12-04"), pd.Timestamp("2027-02-01")]  # after ZSF27 expiry
    assert mirror_to_spec(bad, zs).empty


def test_rows_of_another_root_are_dropped(sjc, zs):
    other = sjc.assign(contract="SOYH27")
    assert mirror_to_spec(other, zs).empty


def test_drops_rows_on_target_holidays(sjc, zs, caplog):
    # B3 is open on US holidays and repeats the last CME settlement for SJC; those stale rows must not reach ZS.
    holiday = sjc.assign(base_date=pd.Timestamp("2026-11-26"))  # Thanksgiving
    with caplog.at_level("INFO"):
        out = mirror_to_spec(pd.concat([sjc, holiday], ignore_index=True), zs)
    assert set(out["base_date"]) == {pd.Timestamp("2026-12-04")}
    assert len(out) == len(mirror_to_spec(sjc, zs))
    assert "holiday" in caplog.text


def test_provider_curve_history(raw, zs):
    df = _provider(raw).curve_history(zs, D(2026, 12, 4), D(2026, 12, 4))
    assert df.set_index("contract").loc["ZSF27", "last_price"] == pytest.approx(1258.0)
    assert len(df) == 9


def test_provider_without_mirror_returns_empty(raw, instruments, caplog):
    session = FakeSession({"2026-12-04": raw})
    provider = B3MirrorProvider(b3=B3Provider(session=session, pause=0))
    with caplog.at_level("WARNING"):
        assert provider.curve_history(instruments["SJC"], D(2026, 12, 4), D(2026, 12, 4)).empty
    assert "no mirror" in caplog.text
    assert session.calls == []


def test_failed_dates_come_from_the_b3_provider(zs):
    b3 = B3Provider(session=FakeSession({"2026-12-04": RuntimeError("boom")}), pause=0)
    provider = B3MirrorProvider(b3=b3)
    assert provider.curve_history(zs, D(2026, 12, 4), D(2026, 12, 4)).empty
    assert provider.failed_dates == [D(2026, 12, 4)]


def test_options_build_the_default_b3_provider():
    provider = B3MirrorProvider(pause=0.0, timeout=5.0)
    assert provider.b3.pause == 0.0
    assert provider.b3.timeout == 5.0
    assert provider.name == "b3_mirror"


class _Frame:
    """Per-contract view over a history frame, to check the mirrored rows plug into CurveService."""

    def __init__(self, frame: pd.DataFrame):
        self.frame = frame

    def history(self, code, spec):
        sub = self.frame.loc[self.frame["contract"] == code]
        return pd.Series(sub["last_price"].to_numpy(), index=pd.DatetimeIndex(sub["base_date"]), dtype="float64")


def test_mirrored_rows_build_a_curve(raw, zs):
    frame = _provider(raw).curve_history(zs, D(2026, 12, 4), D(2026, 12, 4))
    result = CurveService(_Frame(frame), zs).get_curve(D(2026, 12, 4), n=3)
    assert result.ok
    assert result.curve["contract"].iloc[0] == "ZSF27"

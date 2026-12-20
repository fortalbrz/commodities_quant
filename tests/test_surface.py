"""Volatility surface: interpolation in log-moneyness and total variance; arbitrage diagnostics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.surface import VolSurface, vol_surface

DATE = pd.Timestamp("2026-12-01")
K3 = np.array([-0.1, 0.0, 0.1])


def surface(t, vols, ks=(K3, K3)) -> VolSurface:
    expiries = tuple(DATE + pd.Timedelta(days=round(x * 365)) for x in t)
    return VolSurface("ZS", DATE, expiries, np.array(t), np.full(len(t), 100.0), tuple(ks), tuple(map(np.array, vols)))


def test_interpolation_hand_numbers() -> None:
    s = surface([0.25, 1.0], [[0.30, 0.25, 0.28], [0.26, 0.22, 0.24]])
    assert s.vol(0.05, 0.25) == pytest.approx(0.265)
    assert s.vol(0.2, 0.25) == pytest.approx(0.28)
    w = 0.25**2 * 0.25 + (0.5 - 0.25) / 0.75 * (0.22**2 - 0.25**2 * 0.25)
    assert s.vol(0.0, 0.5) == pytest.approx(math.sqrt(w / 0.5))
    assert s.vol(0.0, 0.1) == pytest.approx(0.25)
    assert s.vol(0.0, 2.0) == pytest.approx(0.22)
    np.testing.assert_allclose(s.vol(np.array([0.05, 0.0]), np.array([0.25, 2.0])), [0.265, 0.22])
    assert s.vol_at_strike(100 * math.exp(0.05), 0.25, 100.0) == pytest.approx(0.265)


def test_calendar_violation_found(caplog) -> None:
    s = surface([0.25, 0.5], [[0.25, 0.25, 0.25], [0.2, 0.15, 0.2]])
    arb = s.arbitrage()
    cal = arb[arb["kind"] == "calendar"]
    assert cal["k"].tolist() == [0.0]
    assert cal["amount"].iloc[0] == pytest.approx(0.25**2 * 0.25 - 0.15**2 * 0.5)
    assert "arbitrage" in caplog.text


def test_butterfly_violation_found() -> None:
    ks = np.log(np.array([95.0, 100.0, 105.0]) / 100.0)
    s = surface([0.25], [[0.2, 0.6, 0.2]], ks=(ks,))
    assert (s.arbitrage()["kind"] == "butterfly").any()


def test_clean_surface() -> None:
    s = surface([0.25, 1.0], [[0.2, 0.2, 0.2], [0.2, 0.2, 0.2]])
    assert s.arbitrage().empty


def _ivs(rows) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["strike", "kind", "iv"])
    frame["base_date"] = DATE
    frame["underlying"] = "ZS"
    frame["expiry"] = DATE + pd.Timedelta(days=73)
    frame["T"] = 0.2
    frame["forward"] = 100.0
    frame["k"] = np.log(frame["strike"] / 100.0)
    frame["otm"] = np.where(frame["kind"] == "C", frame["strike"] >= 100.0, frame["strike"] < 100.0)
    return frame


def test_duplicate_strikes() -> None:  # Review Focus 5
    ivs = _ivs([(90.0, "P", 0.2), (90.0, "P", 0.3), (110.0, "C", 0.24), (110.0, "P", 0.9), (100.0, "C", 0.22)])
    s = vol_surface(ivs)
    np.testing.assert_allclose(s.ks[0], np.log([0.9, 1.0, 1.1]))
    np.testing.assert_allclose(s.vols[0], [0.25, 0.22, 0.24])
    assert s.t.tolist() == [0.2]


def test_vol_surface_errors(caplog) -> None:
    ivs = _ivs([(90.0, "P", 0.2), (110.0, "C", 0.24)])
    two = pd.concat([ivs, ivs.assign(base_date=DATE + pd.Timedelta(days=1))])
    with pytest.raises(ConfigError, match="one"):
        vol_surface(two)
    with pytest.raises(ConfigError, match="no usable"):
        vol_surface(ivs.assign(iv=np.nan))
    late = ivs.assign(expiry=DATE + pd.Timedelta(days=200), T=200 / 365, iv=np.nan)
    s = vol_surface(pd.concat([ivs, late]))
    assert len(s.expiries) == 1  # the expiry without a finite vol is dropped
    assert "dropped" in caplog.text

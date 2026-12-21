"""Opus review of the option-models branch: each finding reproduced first."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from commodities_quant import ConfigError, api
from commodities_quant.option_models import (
    SviParams,
    bachelier_greeks,
    bachelier_implied_vol,
    bachelier_price,
    baw_price,
    delta_hedged_pnl,
    iv_minus_rv,
    svi_butterfly,
    svi_calendar_violations,
    svi_fit,
    svi_skew,
)
from commodities_quant.options import black76_price


def test_bachelier_iv_round_trips_when_the_vol_is_large_against_the_gap() -> None:
    for f, k, t, s in [(450.0, 460.0, 0.5, 90.0), (70.0, 80.0, 0.5, 200.0), (1400.0, 1500.0, 1.0, 600.0)]:
        p = bachelier_price(f, k, t, s)
        assert bachelier_implied_vol(p, f, k, t) == pytest.approx(s, rel=1e-9)
    rng = np.random.default_rng(0)
    f, k = rng.uniform(50, 500, 2000), rng.uniform(50, 500, 2000)
    t, s = rng.uniform(0.05, 2, 2000), rng.uniform(1, 300, 2000)
    near = np.abs(f - k) < 4 * s * np.sqrt(t)  # beyond that the premium underflows and no vol can be recovered
    out = bachelier_implied_vol(bachelier_price(f, k, t, s), f, k, t)
    assert near.sum() > 500
    assert np.nanmax(np.abs(out / s - 1)[near]) < 1e-6


def test_nan_inputs_give_nan_not_intrinsic() -> None:
    assert np.isnan(bachelier_price(100.0, 90.0, 1.0, np.nan))
    assert np.isnan(bachelier_price(100.0, 90.0, np.nan, 10.0))
    assert np.isnan(bachelier_greeks(100.0, 90.0, 1.0, np.nan)["delta"])
    assert np.isnan(baw_price(100.0, 90.0, 1.0, np.nan, 0.05))
    assert np.isnan(baw_price(np.nan, 90.0, 1.0, 0.2, 0.05))


def test_bad_rows_are_nan_with_a_warning_not_an_exception(caplog) -> None:
    out = bachelier_price(np.array([100.0, 100.0]), 100.0, np.array([1.0, -0.1]), 10.0)
    assert np.isfinite(out[0])
    assert np.isnan(out[1])
    assert np.isnan(bachelier_price(100.0, 100.0, 1.0, -1.0))
    out = baw_price(np.array([100.0, -1.0]), 95.0, 1.0, 0.2, 0.05)
    assert np.isfinite(out[0])
    assert np.isnan(out[1])
    assert "invalid" in caplog.text


def test_api_one_bad_row_does_not_fail_the_batch(seeded) -> None:
    client = TestClient(api.create_app(seeded), raise_server_exceptions=False)
    for model in ("bachelier", "baw"):
        r = client.post(
            "/v1/options/price",
            json={"f": [100, 100], "k": 100, "t": [1, -0.1], "sigma": 0.2 if model == "baw" else 10.0, "model": model},
        )
        assert r.status_code == 200
        assert r.json()["price"][1] is None
    b76 = client.post("/v1/options/price", json={"f": [100, 100], "k": 100, "t": [1, -0.1], "sigma": 0.2}).json()
    assert b76["price"][1] is not None  # Black-76: an expired/invalid row is its own business; the point is no 400
    many = client.post(
        "/v1/options/price", json={"f": [100.0] * 100_001, "k": 100, "t": 1, "sigma": 0.2, "model": "baw"}
    )
    assert many.status_code == 422  # BAW is a root find per element: capped lower than the other models


def test_baw_is_pure_cpu_and_batch_invariant() -> None:
    f = np.linspace(60, 140, 5000)
    full = baw_price(f, 100.0, 1.0, 0.3, 0.05, False)
    parts = np.concatenate([baw_price(f[i : i + 1000], 100.0, 1.0, 0.3, 0.05, False) for i in range(0, 5000, 1000)])
    np.testing.assert_array_equal(full, parts)


def test_baw_tiny_rates_fall_back_to_european() -> None:
    p = baw_price(100.0, 100.0, 1.0, 0.3, 1e-17, False)
    assert p == pytest.approx(float(black76_price(100.0, 100.0, 1.0, 0.3, 0.0, False)), rel=1e-6)


def test_bachelier_greeks_have_rho_like_black76() -> None:
    g = bachelier_greeks(100.0, 95.0, 0.5, 12.0, 0.03, True)
    assert g["rho"] == pytest.approx(-0.5 * bachelier_price(100.0, 95.0, 0.5, 12.0, 0.03, True))


def test_hedged_pnl_length_checks_and_length_one_sigma() -> None:
    f = np.array([100.0, 101.0, 99.0, 100.0, 102.0])
    t = np.linspace(0.5, 0.4, 5)
    with pytest.raises(ConfigError, match="length"):
        delta_hedged_pnl(f, 100.0, t, np.ones(4) * 0.2)
    a = delta_hedged_pnl(f, 100.0, t, [0.3])
    b = delta_hedged_pnl(f, 100.0, t, 0.3)
    np.testing.assert_array_equal(a["pnl"], b["pnl"])


def test_duplicate_return_dates_are_a_config_error() -> None:
    idx = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-02", "2020-01-03"])
    with pytest.raises(ConfigError, match="duplicate"):
        iv_minus_rv(pd.Series(0.2, index=idx[[0, 1, 3]]), pd.Series([0.01, 0.02, 0.01, 0.0], index=idx), window=2)


def test_a_failed_fit_flows_through_the_checks_as_nan_not_an_error() -> None:
    bad = svi_fit(np.array([0.0, 0.1]), np.array([0.04, 0.05]))
    good = SviParams(0.01, 0.12, -0.4, 0.02, 0.15)
    assert np.isnan(svi_butterfly(bad.params))
    assert np.isnan(svi_skew(bad.params, 0.5))
    assert svi_calendar_violations([good, bad.params, good]) == 0.0  # the failed expiry is skipped

"""``POST /v1/options/price`` with the model field."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from commodities_quant import api
from commodities_quant.option_models import bachelier_greeks, bachelier_price, baw_price
from commodities_quant.options import black76_price


@pytest.fixture
def client(seeded) -> TestClient:
    return TestClient(api.create_app(seeded), raise_server_exceptions=False)


BASE = {"f": [100.0, 110.0], "k": 100.0, "t": 0.5, "sigma": [0.2, 0.3], "r": 0.05, "is_call": [True, False]}


def test_default_model_is_black76_and_unchanged(client) -> None:
    out = client.post("/v1/options/price", json=BASE).json()
    np.testing.assert_allclose(
        out["price"],
        black76_price(np.array([100.0, 110.0]), 100.0, 0.5, np.array([0.2, 0.3]), 0.05, np.array([True, False])),
    )


def test_bachelier_prices_and_greeks_include_negative_forwards(client) -> None:
    body = {
        "f": [-20.0, 55.0],
        "k": [-15.0, 60.0],
        "t": 0.25,
        "sigma": 12.0,
        "r": 0.02,
        "is_call": False,
        "model": "bachelier",
        "greeks": True,
    }
    out = client.post("/v1/options/price", json=body).json()
    f, k = np.array([-20.0, 55.0]), np.array([-15.0, 60.0])
    np.testing.assert_allclose(out["price"], bachelier_price(f, k, 0.25, 12.0, 0.02, False))
    np.testing.assert_allclose(out["greeks"]["delta"], bachelier_greeks(f, k, 0.25, 12.0, 0.02, False)["delta"])


def test_baw_prices_american_options_and_rejects_greeks(client) -> None:
    body = {**BASE, "model": "baw", "is_call": False}
    out = client.post("/v1/options/price", json=body).json()
    np.testing.assert_allclose(
        out["price"], baw_price(np.array([100.0, 110.0]), 100.0, 0.5, np.array([0.2, 0.3]), 0.05, False)
    )
    bad = client.post("/v1/options/price", json={**body, "greeks": True})
    assert bad.status_code == 422
    assert client.post("/v1/options/price", json={**BASE, "model": "heston"}).status_code == 422
    neg = client.post("/v1/options/price", json={"f": -5.0, "k": 10.0, "t": 1.0, "sigma": 0.2, "model": "baw"})
    assert neg.status_code == 200
    assert neg.json()["price"] is None  # a negative forward needs the normal model: NaN, not an error

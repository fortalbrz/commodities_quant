"""``POST /v1/options/price`` with the model and style fields."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from commodities_quant import api
from commodities_quant.config import load_settings
from commodities_quant.option_models import (
    american_greeks,
    american_tree,
    bachelier_greeks,
    bachelier_price,
    baw_price,
    bjs_price,
)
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


def test_american_models_price_with_greeks(client) -> None:
    f, sigma = np.array([100.0, 110.0]), np.array([0.2, 0.3])
    for model, price in (("baw", baw_price), ("bjs", bjs_price)):
        body = {**BASE, "model": model, "is_call": False, "greeks": True}
        out = client.post("/v1/options/price", json=body).json()
        np.testing.assert_allclose(out["price"], price(f, 100.0, 0.5, sigma, 0.05, False))
        greeks = american_greeks(f, 100.0, 0.5, sigma, 0.05, False, model)
        assert set(out["greeks"]) == set(greeks)
        np.testing.assert_allclose(out["greeks"]["gamma"], greeks["gamma"])
        assert (out["model"], out["style"]) == (model, "american")
    out = client.post("/v1/options/price", json={**BASE, "model": "tree", "steps": 50}).json()
    assert out["price"][1] == pytest.approx(american_tree(110.0, 100.0, 0.5, 0.3, 0.05, False, 50))
    neg = client.post("/v1/options/price", json={"f": -5.0, "k": 10.0, "t": 1.0, "sigma": 0.2, "model": "baw"})
    assert neg.status_code == 200
    assert neg.json()["price"] is None  # a negative forward needs the normal model: NaN, not an error


def test_style_chooses_the_model(client) -> None:
    plain = client.post("/v1/options/price", json=BASE).json()
    assert (plain["model"], plain["style"]) == ("black76", "european")
    assert client.post("/v1/options/price", json={**BASE, "style": "european"}).json() == plain
    american = client.post("/v1/options/price", json={**BASE, "style": "american"}).json()
    assert american == client.post("/v1/options/price", json={**BASE, "model": "baw"}).json()
    assert american["price"][0] > plain["price"][0]


def test_a_model_that_does_not_price_the_style_is_refused(client) -> None:
    for model in ("black76", "bachelier"):
        bad = client.post("/v1/options/price", json={**BASE, "model": model, "style": "american"})
        assert bad.status_code == 422
        assert f"{model} prices european options; for american use baw, bjs or tree" in bad.json()["detail"]
    bad = client.post("/v1/options/price", json={**BASE, "model": "bjs", "style": "european"})
    assert bad.status_code == 422
    assert "bjs prices american options" in bad.json()["detail"]
    assert client.post("/v1/options/price", json={**BASE, "model": "heston"}).status_code == 422
    assert client.post("/v1/options/price", json={**BASE, "style": "bermudan"}).status_code == 422


def test_work_limits_of_the_american_models(client) -> None:
    def status(n: int, **extra: object) -> int:
        body = {"f": [100.0] * n, "k": 100, "t": 1, "sigma": 0.2, **extra}
        return client.post("/v1/options/price", json=body).status_code

    assert status(100_001, model="bjs") == 422
    assert status(100_001, style="american") == 422  # the default American model has the same limit
    assert status(12_501, model="baw", greeks=True) == 422  # eight prices per element
    assert status(1_001, model="tree") == 422
    assert status(200, model="tree", greeks=True) == 422
    assert status(1, model="tree", steps=2_001) == 422
    assert status(1, model="tree", steps=2, greeks=True) == 422
    assert status(2, model="tree", steps=20, greeks=True) == 200


def test_the_configuration_chooses_what_the_request_leaves_out(seeded, tmp_path) -> None:
    path = tmp_path / "own.toml"
    path.write_text(
        '[parameters.price_option]\nrate = 0.05\nsteps = 50\ndefault_style = "american"\namerican_model = "tree"\n',
        encoding="utf-8",
    )
    own = TestClient(api.create_app(load_settings(path)), raise_server_exceptions=False)
    body = {"f": 100.0, "k": 100.0, "t": 0.5, "sigma": 0.2}
    out = own.post("/v1/options/price", json=body).json()
    assert (out["model"], out["style"]) == ("tree", "american")
    assert out["price"] == pytest.approx(american_tree(100.0, 100.0, 0.5, 0.2, 0.05, True, steps=50))
    assert own.post("/v1/options/price", json={**body, "style": "european"}).json()["model"] == "black76"
    assert own.post("/v1/options/price", json={**body, "model": "black76", "r": 0.0}).json()["price"] == pytest.approx(
        float(black76_price(100.0, 100.0, 0.5, 0.2, 0.0))
    )

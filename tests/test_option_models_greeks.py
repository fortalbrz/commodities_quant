"""Greeks and implied vols of the American models, and the choice of a model by exercise style."""

from __future__ import annotations

import numpy as np
import pytest

from commodities_quant import ConfigError
from commodities_quant.option_models import (
    AMERICAN_MODELS,
    american_greeks,
    american_implied_vol,
    american_tree,
    bachelier_greeks,
    bachelier_price,
    baw_price,
    bjs_price,
    option_vol,
    price_option,
    resolve_model,
)
from commodities_quant.options import GREEKS, black76_greeks, black76_price, implied_vol

F = np.array([80.0, 95.0, 100.0, 105.0, 125.0])
K, T, S = 100.0, 0.75, 0.30


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize(("model", "tol"), [("baw", 1e-4), ("bjs", 1e-4), ("tree", 4e-3)])
def test_without_discounting_the_greeks_are_those_of_black76(model, tol, is_call) -> None:
    ours = american_greeks(F, K, T, S, 0.0, is_call, model)
    black = black76_greeks(F, K, T, S, 0.0, is_call)
    for name in ("delta", "gamma", "vega", "theta"):
        scale = np.abs(black[name]).max()
        np.testing.assert_allclose(ours[name], black[name], atol=tol * scale, err_msg=name)
    # any positive rate brings a premium, so rho is the slope for rising rates: not below the European one
    assert np.all(ours["rho"] >= black["rho"] - 0.05)


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("model", ["baw", "bjs"])
def test_formula_greeks_are_close_to_the_tree(model, is_call) -> None:
    ours, tree = (american_greeks(F, K, T, S, 0.06, is_call, m, steps=1000) for m in (model, "tree"))
    # the largest gaps sit next to the exercise trigger, where the rule of the approximation differs from the best one
    for name, tol in (("delta", 0.015), ("gamma", 0.10), ("vega", 0.03), ("theta", 0.03), ("rho", 0.10)):
        scale = np.abs(tree[name]).max()
        np.testing.assert_allclose(ours[name], tree[name], atol=tol * scale, err_msg=f"{model} {name}")


@pytest.mark.parametrize("price", [baw_price, bjs_price])
def test_vega_and_theta_are_the_slopes_of_the_price(price) -> None:
    model = "baw" if price is baw_price else "bjs"
    g = american_greeks(F, K, T, S, 0.06, False, model)
    vega = (price(F, K, T, S + 1e-4, 0.06, False) - price(F, K, T, S - 1e-4, 0.06, False)) / 2e-4
    theta = -(price(F, K, T + 1e-4, S, 0.06, False) - price(F, K, T - 1e-4, S, 0.06, False)) / 2e-4
    np.testing.assert_allclose(g["vega"], vega, rtol=1e-4)
    np.testing.assert_allclose(g["theta"], theta, rtol=1e-4)


@pytest.mark.parametrize("model", AMERICAN_MODELS)
def test_an_exercised_option_has_only_a_delta(model) -> None:
    g = american_greeks(40.0, 100.0, 1.0, 0.3, 0.08, False, model)
    assert g["delta"] == pytest.approx(-1.0, abs=1e-9)
    for name in ("gamma", "vega", "theta", "rho"):
        assert g[name] == pytest.approx(0.0, abs=1e-6), name


@pytest.mark.parametrize("model", AMERICAN_MODELS)
def test_greeks_broadcast_and_handle_dead_and_bad_rows(model, caplog) -> None:
    t = np.array([[0.5], [0.0]])
    g = american_greeks(np.array([90.0, 110.0, np.nan]), K, t, 0.3, 0.05, True, model, steps=50)
    assert tuple(g) == GREEKS
    for name, values in g.items():
        assert values.shape == (2, 3)
        assert np.isnan(values[:, 2]).all()
        assert np.isfinite(values[:, :2]).all()
        np.testing.assert_array_equal(values[1, :2], [0.0, 1.0] if name == "delta" else [0.0, 0.0])  # expired
    assert "invalid" in caplog.text
    assert isinstance(american_greeks(100.0, K, 0.5, 0.3, 0.05, True, model, steps=50)["delta"], float)
    assert american_greeks(110.0, K, 0.5, 0.0, 0.05, True, model, steps=50)["delta"] == 1.0  # no vol


def test_greeks_arguments() -> None:
    with pytest.raises(ConfigError, match="model"):
        american_greeks(100.0, K, 0.5, 0.3, 0.05, True, "black76")
    with pytest.raises(ConfigError, match="steps"):
        american_greeks(100.0, K, 0.5, 0.3, 0.05, True, "tree", steps=2)


@pytest.mark.parametrize("model", AMERICAN_MODELS)
@pytest.mark.parametrize("is_call", [True, False])
def test_implied_vol_round_trip(model, is_call) -> None:
    f, vols = np.array([85.0, 100.0, 115.0]), np.array([0.25, 0.4, 0.8])
    price = price_option(f, K, 0.5, vols, 0.05, is_call, model=model, steps=60).price
    np.testing.assert_allclose(american_implied_vol(price, f, K, 0.5, 0.05, is_call, model, steps=60), vols, rtol=1e-6)


def test_implied_vol_without_an_answer_is_nan(caplog) -> None:
    # at intrinsic (every low vol gives it), below it, above the forward, bad inputs, expired
    price = np.array([20.0, 15.0, 120.0, np.nan, 5.0, 5.0])
    f = np.array([120.0, 120.0, 110.0, 100.0, -5.0, 100.0])
    t = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    out = american_implied_vol(price, f, K, t, 0.05, True)
    assert np.isnan(out).all()
    assert "implied" in caplog.text
    assert isinstance(american_implied_vol(9.0, 100.0, K, 1.0, 0.05), float)


def test_resolve_model() -> None:
    assert resolve_model(None, None) == ("black76", "european")
    assert resolve_model(None, "european") == ("black76", "european")
    assert resolve_model(None, "american") == ("baw", "american")
    assert resolve_model("bachelier", None) == ("bachelier", "european")
    for model in AMERICAN_MODELS:
        assert resolve_model(model, None) == (model, "american")
        assert resolve_model(model, "american") == (model, "american")
        with pytest.raises(ConfigError, match=f"{model} prices american"):
            resolve_model(model, "european")
    with pytest.raises(ConfigError, match="black76 prices european options; for american use baw, bjs or tree"):
        resolve_model("black76", "american")
    with pytest.raises(ConfigError, match="model must be"):
        resolve_model("heston", None)
    with pytest.raises(ConfigError, match="style must be"):
        resolve_model(None, "bermudan")


def test_price_option_dispatches_to_every_model() -> None:
    args = (np.array([95.0, 105.0]), K, 0.5, 0.3, 0.05, False)
    np.testing.assert_array_equal(price_option(*args).price, black76_price(*args))
    np.testing.assert_array_equal(price_option(*args, style="american").price, baw_price(*args))
    np.testing.assert_array_equal(price_option(*args, model="bjs").price, bjs_price(*args))
    tree = price_option(*args, model="tree", steps=80)
    assert tree.price[1] == american_tree(105.0, K, 0.5, 0.3, 0.05, False, 80)
    assert (tree.model, tree.style, tree.greeks) == ("tree", "american", None)
    normal = price_option(-5.0, -4.0, 0.5, 8.0, 0.05, False, model="bachelier", greeks=True)
    assert normal.price == bachelier_price(-5.0, -4.0, 0.5, 8.0, 0.05, False)
    assert normal.greeks == bachelier_greeks(-5.0, -4.0, 0.5, 8.0, 0.05, False)
    full = price_option(*args, greeks=True)
    assert full.greeks is not None
    np.testing.assert_array_equal(full.greeks["delta"], black76_greeks(*args)["delta"])
    early = price_option(*args, model="baw", greeks=True)
    assert early.greeks is not None
    np.testing.assert_array_equal(early.greeks["vega"], american_greeks(*args, "baw")["vega"])
    bad = price_option(np.array([100.0, np.nan, -1.0]), K, 0.5, 0.3, model="tree", steps=20).price
    assert np.isfinite(bad[0])
    assert np.isnan(bad[1:]).all()
    with pytest.raises(ConfigError, match="steps"):
        price_option(100.0, K, 0.5, 0.3, model="tree", steps=0)


def test_option_vol_dispatches_to_every_model() -> None:
    assert option_vol(8.0, 100.0, K, 0.5, 0.05) == implied_vol(8.0, 100.0, K, 0.5, 0.05)
    assert option_vol(2.0, -5.0, -5.0, 0.5, model="bachelier") == pytest.approx(2.0 * np.sqrt(2 * np.pi / 0.5))
    assert option_vol(8.0, 100.0, K, 0.5, 0.05, style="american") == american_implied_vol(8.0, 100.0, K, 0.5, 0.05)

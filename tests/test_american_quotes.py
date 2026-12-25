"""American models on the quote path: implied vols, surfaces, the command and the API routes; two small limits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from commodities_quant import api, cli, services
from commodities_quant.config import load_settings
from commodities_quant.errors import ConfigError
from commodities_quant.option_models import price_option
from commodities_quant.options import implied_vols
from commodities_quant.risk_models import factor_attribution
from commodities_quant.universe import load_universe, survivorship_bias

runner = CliRunner()
RATE = 0.08
FORWARD = 1000.0


def _chain(model: str, vol: float = 0.25, steps: int = 60) -> pd.DataFrame:
    expiry, base = pd.Timestamp("2027-06-25"), pd.Timestamp("2026-12-08")
    strikes = np.tile([850.0, 950.0, 1000.0, 1050.0, 1150.0], 2)
    kinds = np.repeat(["C", "P"], 5)
    t = (expiry - base).days / 365
    price = price_option(FORWARD, strikes, t, vol, RATE, kinds == "C", model=model, steps=steps).price
    return pd.DataFrame({"base_date": base, "underlying": "ZS", "contract": "ZSN27", "expiry": expiry,
                         "strike": strikes, "kind": kinds, "price": price, "forward": FORWARD})  # fmt: skip


@pytest.mark.parametrize("model", ["baw", "bjs", "tree"])
def test_a_planted_american_vol_comes_back(model) -> None:
    quotes = _chain(model)
    out = implied_vols(quotes, rate=RATE, model=model, steps=60)
    np.testing.assert_allclose(out["iv"], 0.25, atol=1e-6)
    european = implied_vols(quotes, rate=RATE)  # the default reads the early-exercise value as volatility
    assert european["iv"].mean() > 0.2505
    if model != "tree":  # 60 steps are coarse: not true of each quote
        assert (european["iv"] > out["iv"] + 1e-5).all()
    pd.testing.assert_frame_equal(out.drop(columns="iv"), european.drop(columns="iv"))


def test_the_rate_column_wins_for_american_quotes_too() -> None:
    quotes = _chain("baw").assign(rate=[RATE] * 5 + [np.nan] * 5)
    np.testing.assert_allclose(implied_vols(quotes, rate=RATE, model="baw")["iv"], 0.25, atol=1e-6)


@pytest.mark.parametrize(
    ("given", "match"),
    [({"model": "bachelier"}, "price units"), ({"model": "heston"}, "model"), ({"model": "tree", "steps": 0}, "steps")],
)
def test_a_bad_quote_model_is_a_config_error(given, match) -> None:
    with pytest.raises(ConfigError, match=match):
        implied_vols(_chain("baw"), **given)


def test_quotes_without_a_forward_stay_nan() -> None:
    quotes = _chain("baw")
    quotes.loc[0, "forward"] = np.nan
    out = implied_vols(quotes, rate=RATE, model="baw")
    assert out["iv"].isna().tolist() == [True] + [False] * 9


def test_the_surface_goes_through_american_vols(seeded) -> None:
    surface = services.surface_from_quotes(seeded, _chain("baw"), rate=RATE, model="baw")
    np.testing.assert_allclose(surface.vols[0], 0.25, atol=1e-6)


def test_the_model_can_come_from_the_file(seeded) -> None:
    text = seeded.source.read_text(encoding="utf-8")
    seeded.source.write_text(text + f'[parameters.iv]\nmodel = "baw"\nrate = {RATE}\n', encoding="utf-8")
    settings = load_settings(seeded.source)
    np.testing.assert_allclose(services.quotes_with_vols(settings, _chain("baw"))["iv"], 0.25, atol=1e-6)
    client = TestClient(api.create_app(settings), raise_server_exceptions=False)
    rows = client.post("/v1/options/iv", json={"quotes": api.to_records(_chain("baw"))}).json()["rows"]
    np.testing.assert_allclose([r["iv"] for r in rows], 0.25, atol=1e-6)


def test_the_iv_command_takes_a_model(seeded, tmp_path) -> None:
    path = tmp_path / "chain.csv"
    _chain("baw").to_csv(path, index=False)
    args = ["iv", str(path), "--rate", str(RATE), "--config", str(seeded.source)]
    good = runner.invoke(cli.app, [*args, "--model", "baw"])
    assert good.exit_code == 0, good.output
    assert "0.2500" in good.output
    assert "baw" in good.output
    assert "0.2500" not in runner.invoke(cli.app, args).output
    assert runner.invoke(cli.app, [*args, "--model", "bachelier"]).exit_code == 2


@pytest.mark.parametrize("route", ["iv", "surface"])
def test_the_routes_take_a_model_and_bound_its_work(seeded, monkeypatch, route) -> None:
    client = TestClient(api.create_app(seeded), raise_server_exceptions=False)
    body = {"quotes": api.to_records(_chain("baw")), "rate": RATE, "model": "baw"}
    out = client.post(f"/v1/options/{route}", json=body)
    assert out.status_code == 200, out.text
    vols = [r["iv"] for r in out.json()["rows"]] if route == "iv" else [p["vol"] for p in out.json()["points"]]
    np.testing.assert_allclose(vols, 0.25, atol=1e-6)
    assert client.post(f"/v1/options/{route}", json=body | {"model": "bachelier"}).status_code == 422
    assert client.post(f"/v1/options/{route}", json=body | {"model": "tree", "steps": 10**6}).status_code == 422
    monkeypatch.setattr(api, "MAX_TREE_WORK", 10 * api.AMERICAN_VOL_PRICES * 60 - 1)
    assert client.post(f"/v1/options/{route}", json=body | {"model": "tree", "steps": 60}).status_code == 422
    monkeypatch.setattr(api, "MAX_AMERICAN_PRICES", 10 * api.AMERICAN_VOL_PRICES - 1)
    assert client.post(f"/v1/options/{route}", json=body).status_code == 422
    assert client.post(f"/v1/options/{route}", json=body | {"model": "black76"}).status_code == 200


def test_a_constant_factor_does_not_take_the_intercept(caplog) -> None:
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2020-01-01", periods=400)
    f = pd.DataFrame({"energy": rng.normal(0, 0.01, 400)}, index=idx)
    a = pd.DataFrame({"CL": 0.002 + 1.5 * f["energy"] + rng.normal(0, 0.001, 400)})
    w = pd.Series({"CL": 1.0})
    alone = factor_attribution(a, w, f)
    both = factor_attribution(a, w, f.assign(cash=0.7))
    assert both.alpha == pytest.approx(alone.alpha, rel=1e-9)
    assert both.betas["energy"] == pytest.approx(alone.betas["energy"], rel=1e-9)
    assert np.isnan(both.betas["cash"])
    assert both.shares["cash"] == 0.0
    assert both.r2 == pytest.approx(alone.r2)
    assert "cash" in caplog.text


def test_a_partial_year_weighs_by_its_sessions() -> None:
    idx = pd.bdate_range("2023-01-02", "2024-01-31")  # one full year and one month
    r = pd.DataFrame({"A": 0.001, "B": -0.001}, index=idx)
    u = load_universe(pd.DataFrame({"root": ["A", "B"], "listed": [None, None], "delisted": [None, "2024-01-31"]}))
    bias = survivorship_bias(r, u, lag=0)
    assert bias.table["bias"].tolist() == pytest.approx([0.001 * n for n in idx.year.value_counts().sort_index()])
    assert bias.mean_bias == pytest.approx(0.001 * 252)  # one thousandth a session, whatever the length of each year

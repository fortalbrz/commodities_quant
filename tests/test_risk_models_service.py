"""The tail-risk service, command and route on stored histories."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from commodities_quant import ConfigError, api, services
from commodities_quant.cli import app
from commodities_quant.config import load_settings
from commodities_quant.continuous import held_contracts
from commodities_quant.instruments import load_instruments
from commodities_quant.risk_models import historical_tail, normal_tail
from commodities_quant.storage import save_history

runner = CliRunner()


@pytest.fixture
def cfg(seeded, tmp_path):
    return tmp_path / "config.toml"


@pytest.fixture
def client(seeded) -> TestClient:
    return TestClient(api.create_app(seeded), raise_server_exceptions=False)


@pytest.fixture
def long_settings(tmp_path):
    """Four stored roots with 900 weekdays of history (the seeded fixture has about 90 rows)."""
    path = tmp_path / "config.toml"
    path.write_text('data_dir = "data"\n', encoding="utf-8")
    specs = load_instruments()
    rng = np.random.default_rng(11)
    days = pd.bdate_range("2023-01-02", periods=900)
    for root in ("ZS", "ZC"):
        vol = 0.008 * np.exp(0.5 * np.sin(np.arange(900) / 90.0))
        level = 1000 * np.cumprod(1 + rng.standard_normal(900) * vol)
        held = held_contracts(specs[root], [d.date() for d in days], 1)  # the contract the roll rule holds each day
        rows = [
            (d, c, float(level[i]) + k)
            for i, d in enumerate(days)
            for k, c in enumerate(dict.fromkeys([held[max(i - 1, 0)], held[i]]))
        ]
        frame = pd.DataFrame(
            {
                "base_date": [d for d, _, _ in rows],
                "contract": [c for _, c, _ in rows],
                "maturity": [pd.Timestamp(specs[root].maturity(c)) for _, c, _ in rows],
                "last_price": [p for _, _, p in rows],
            }
        ).astype({"base_date": "datetime64[ns]", "maturity": "datetime64[ns]", "last_price": "float64"})
        assert save_history(frame, tmp_path / "data" / "curves" / f"{root.lower()}_curve_history.parquet")
    return load_settings(path)


def test_historical_and_normal_tails_scale_with_the_horizon() -> None:
    r = np.random.default_rng(0).normal(0.0, 0.01, 2000)
    h1, h5 = historical_tail(r, 0.99, 1), historical_tail(r, 0.99, 5)
    assert h5.var > 1.6 * h1.var
    n1, n5 = normal_tail(r, 0.99, 1), normal_tail(r, 0.99, 5)
    assert n5.var == pytest.approx(n1.var * math.sqrt(5), rel=0.05)
    assert n1.var == pytest.approx(0.01 * 2.326, rel=0.1)
    assert h1.method == "historical"
    assert np.isnan(historical_tail(r[:3], 0.99, 5).var)
    assert np.isnan(normal_tail(np.zeros(5), 0.99).var)


def test_short_history_gives_notes_not_exceptions(seeded) -> None:
    run = services.tail_risk_run(seeded, ["ZS", "ZC"])
    by = {r.method: r for r in run.results}
    assert set(by) == {"historical", "normal", "fhs", "evt"}
    assert by["historical"].var > 0
    assert np.isnan(by["fhs"].var)
    assert by["fhs"].note
    assert run.backtests == {}  # too short to backtest
    assert run.n_returns > 30


def test_full_run_on_long_history(long_settings) -> None:
    run = services.tail_risk_run(long_settings, ["ZS", "ZC"], level=0.99, window=900, sims=2000)
    by = {r.method: r for r in run.results}
    assert all(np.isfinite(r.var) and r.var > 0 for r in run.results), run.results
    assert by["fhs"].es >= by["fhs"].var
    assert set(run.backtests) == {"historical", "normal", "fhs"}
    for stats in run.backtests.values():
        assert stats["n"] > 300
        assert 0.0 <= stats["kupiec_p"] <= 1.0
        assert stats["exceptions"] >= 0
    again = services.tail_risk_run(long_settings, ["ZS", "ZC"], level=0.99, window=900, sims=2000)
    np.testing.assert_equal([asdict(r) for r in again.results], [asdict(r) for r in run.results])  # xi is NaN
    short = services.tail_risk_run(long_settings, ["ZS", "ZC"], methods="fhs", window=900, sims=500, backtest=False)
    assert [r.method for r in short.results] == ["fhs"]
    assert short.backtests == {}


def test_weights_and_errors(seeded) -> None:
    eq = services.tail_risk_run(seeded, ["ZS", "ZC"], methods="historical")
    one = services.tail_risk_run(seeded, ["ZS", "ZC"], weights={"ZS": 1.0, "ZC": 0.0}, methods="historical")
    assert one.weights == {"ZS": 1.0, "ZC": 0.0}
    assert eq.weights == {"ZS": 0.5, "ZC": 0.5}
    assert one.results[0].var != eq.results[0].var
    cases: list[tuple[dict[str, Any], str]] = [
        ({"methods": "magic"}, "method"),
        ({"level": 1.0}, "level"),
        ({"horizon": 0}, "horizon"),
        ({"window": 1}, "window"),
        ({"sims": 0}, "sims"),
        ({"weights": {"XX": 1.0}}, "unknown"),
    ]
    for kwargs, match in cases:
        with pytest.raises(ConfigError, match=match):
            services.tail_risk_run(seeded, ["ZS", "ZC"], **kwargs)
    with pytest.raises(ConfigError, match="root"):
        services.tail_risk_run(seeded, [])


def test_cli_and_api(seeded, cfg, client) -> None:
    out = runner.invoke(app, ["tail-risk", "ZS", "ZC", "--method", "historical", "--config", str(cfg)])
    assert out.exit_code == 0, out.output
    assert "historical" in out.output
    bad = runner.invoke(app, ["tail-risk", "ZS", "--method", "magic", "--config", str(cfg)])
    assert bad.exit_code == 2
    weighted = runner.invoke(
        app, ["tail-risk", "ZS", "ZC", "--weights", "ZS=0.7,ZC=0.3", "--method", "normal", "--config", str(cfg)]
    )
    assert weighted.exit_code == 0, weighted.output
    ok = client.post("/v1/risk/tail", json={"roots": ["ZS", "ZC"], "method": "historical"})
    assert ok.status_code == 200, ok.text
    body = ok.json()
    assert body["results"][0]["method"] == "historical"
    assert body["results"][0]["var"] > 0
    assert client.post("/v1/risk/tail", json={"roots": ["ZS"], "level": 1.5}).status_code == 422
    assert client.post("/v1/risk/tail", json={"roots": ["ZS"], "weights": {"XX": 1}}).status_code == 400
    assert client.post("/v1/risk/tail", json={"roots": []}).status_code == 422


def test_api_rejects_paths_times_horizon_beyond_the_cap(client) -> None:
    big = client.post("/v1/risk/tail", json={"roots": ["ZS"], "method": "fhs", "sims": 100_000, "horizon": 1000})
    assert big.status_code == 422
    assert "cells" in big.text


def test_dist_t_adds_the_parametric_tail_and_its_backtest(long_settings) -> None:
    def run(**kwargs: Any) -> services.TailRiskRun:
        return services.tail_risk_run(long_settings, ["ZS", "ZC"], window=900, sims=1000, **kwargs)

    normal, t = run(), run(dist="t")
    assert run(dist="normal").backtests == normal.backtests
    assert [r.method for r in normal.results] == ["historical", "normal", "fhs", "evt"]
    assert [r.method for r in t.results] == ["historical", "normal", "fhs", "evt", "garch_t"]
    assert set(t.backtests) == {"historical", "normal", "fhs", "garch_t"}
    by_n, by_t = {r.method: r for r in normal.results}, {r.method: r for r in t.results}
    assert by_t["fhs"].var != by_n["fhs"].var  # the t filter
    assert by_t["evt"] == by_n["evt"]
    assert by_t["garch_t"].es > by_t["garch_t"].var > 0
    only = run(methods="garch_t", backtest=False)  # always Student-t, whatever `dist` says
    assert [r.method for r in only.results] == ["garch_t"]
    assert only.results[0].var == by_t["garch_t"].var
    with pytest.raises(ConfigError, match="dist"):
        run(dist="cauchy")


def test_dist_on_the_command_and_the_route(seeded, cfg, client) -> None:
    out = runner.invoke(app, ["tail-risk", "ZS", "ZC", "--dist", "t", "--config", str(cfg)])
    assert out.exit_code == 0, out.output
    assert "garch_t" in out.output  # too short to fit: named with its note
    plain = runner.invoke(app, ["tail-risk", "ZS", "ZC", "--config", str(cfg)])
    assert "garch_t" not in plain.output
    bad = runner.invoke(app, ["tail-risk", "ZS", "--dist", "cauchy", "--config", str(cfg)])
    assert bad.exit_code == 2
    ok = client.post("/v1/risk/tail", json={"roots": ["ZS", "ZC"], "dist": "t"})
    assert ok.status_code == 200, ok.text
    assert [r["method"] for r in ok.json()["results"]] == ["historical", "normal", "fhs", "evt", "garch_t"]
    assert client.post("/v1/risk/tail", json={"roots": ["ZS"], "dist": "cauchy"}).status_code == 422
    big = {"roots": ["ZS"], "method": "garch_t", "sims": 100_000, "horizon": 1000}
    assert client.post("/v1/risk/tail", json=big).status_code == 422

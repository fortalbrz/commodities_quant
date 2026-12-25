"""The local HTTP API (in-process through FastAPI's TestClient)."""

from __future__ import annotations

import importlib
import json
import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from commodities_quant import (
    BackendError,
    ConfigError,
    ContractError,
    DataNotFoundError,
    DependencyError,
    UnitError,
    __version__,
    api,
    cli,
    services,
)
from commodities_quant.parameters import builtin_parameters


@pytest.fixture
def client(seeded) -> TestClient:
    return TestClient(api.create_app(seeded), raise_server_exceptions=False)


def test_health(client) -> None:
    body = client.get("/v1/health").json()
    assert body["status"] == "ok"
    assert body["version"] == __version__
    assert body["device"] in {"cpu", "gpu"}


def test_instruments_and_spreads(client, seeded) -> None:
    roots = [row["root"] for row in client.get("/v1/instruments").json()["instruments"]]
    assert roots == sorted(seeded.instruments)
    zs = next(r for r in client.get("/v1/instruments").json()["instruments"] if r["root"] == "ZS")
    assert set(zs) == {"root", "name", "exchange", "months", "unit", "currency", "providers", "backfill"}
    names = [row["name"] for row in client.get("/v1/spreads").json()["spreads"]]
    assert names == sorted(seeded.spreads)


@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (ConfigError("bad config"), 400),
        (UnitError("bad unit"), 400),
        (ContractError("bad contract"), 400),
        (BackendError("no gpu"), 400),
        (DataNotFoundError("no stored history for ZS"), 404),
        (DependencyError("needs [stats]"), 501),
    ],
)
def test_error_mapping(seeded, exc, status) -> None:
    app = api.create_app(seeded)

    def boom() -> None:
        raise exc

    app.add_api_route("/v1/boom", boom)
    response = TestClient(app, raise_server_exceptions=False).get("/v1/boom")
    assert response.status_code == status
    assert response.json() == {"error": type(exc).__name__, "detail": str(exc)}


def test_unexpected_error_is_500_without_detail(seeded, caplog) -> None:
    app = api.create_app(seeded)

    def boom() -> None:
        raise RuntimeError("secret path C:/somewhere")

    app.add_api_route("/v1/boom", boom)
    response = TestClient(app, raise_server_exceptions=False).get("/v1/boom")
    assert response.status_code == 500
    assert response.json() == {"error": "InternalError", "detail": "internal error"}
    assert "secret" not in response.text
    assert "RuntimeError" in caplog.text  # logged for the operator


def test_unknown_route_404_body(client) -> None:
    response = client.get("/v1/nope")
    assert response.status_code == 404
    assert set(response.json()) == {"error", "detail"}


def test_to_records_and_jsonable() -> None:
    frame = pd.DataFrame(
        {
            "base_date": pd.to_datetime(["2026-12-07", "2026-12-08"]),
            "x": [np.nan, np.inf],
            "y": [1.5, -np.inf],
            "s": ["a", None],
            "n": np.array([1, 2], dtype=np.int64),
        }
    )
    records = api.to_records(frame)
    assert records == [
        {"base_date": "2026-12-07", "x": None, "y": 1.5, "s": "a", "n": 1},
        {"base_date": "2026-12-08", "x": None, "y": None, "s": None, "n": 2},
    ]
    json.dumps(records, allow_nan=False)
    assert api.jsonable(
        {"a": np.float64("nan"), "b": [pd.Timestamp("2026-01-02 10:30"), pd.NaT], "c": np.arange(2)}
    ) == {
        "a": None,
        "b": ["2026-01-02T10:30:00", None],
        "c": [0, 1],
    }
    assert api.jsonable(math.inf) is None


def test_serve_binds_loopback(monkeypatch, seeded) -> None:
    calls = {}
    monkeypatch.setattr(api.uvicorn, "run", lambda app, **kw: calls.update(kw))
    api.serve(port=9999, settings=seeded)
    assert calls["host"] == "127.0.0.1"
    assert calls["port"] == 9999
    assert api.HOST == "127.0.0.1"
    assert builtin_parameters()["serve"]["port"] == 8765


def test_import_does_not_load_fastapi() -> None:
    code = "import sys, commodities_quant, commodities_quant.cli, commodities_quant.services; print('fastapi' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # ruff: ignore[subprocess-without-shell-equals-true]
    assert out.stdout.strip() == "False"


def test_missing_extra(monkeypatch, tmp_path) -> None:
    import commodities_quant

    def never(app, **kw):  # a regression must fail here, not start a real server
        raise AssertionError("uvicorn.run reached without the api extra")

    monkeypatch.setattr(api.uvicorn, "run", never)
    monkeypatch.setitem(sys.modules, "fastapi", None)
    monkeypatch.delitem(sys.modules, "commodities_quant.api")
    monkeypatch.delattr(commodities_quant, "api")
    with pytest.raises(DependencyError, match=r"\[api\]"):
        importlib.import_module("commodities_quant.api")
    cfg = tmp_path / "config.toml"
    cfg.write_text('data_dir = "data"\n', encoding="utf-8")
    result = CliRunner().invoke(cli.app, ["serve", "--config", str(cfg)])
    assert result.exit_code == 2
    assert "[api]" in result.output


@pytest.mark.parametrize("error", [OSError(10048, "address in use"), SystemExit(1)])
def test_serve_port_in_use(monkeypatch, tmp_path, error) -> None:
    def fail(app, **kw):
        raise error

    monkeypatch.setattr(api.uvicorn, "run", fail)
    cfg = tmp_path / "config.toml"
    cfg.write_text('data_dir = "data"\n', encoding="utf-8")
    result = CliRunner().invoke(cli.app, ["serve", "--port", "8800", "--config", str(cfg)])
    assert result.exit_code == 1
    lines = result.output.strip().splitlines()
    assert lines[0].startswith("serving http://127.0.0.1:8800")
    assert lines[1:] == ["could not serve on 127.0.0.1:8800 (port in use? see the log)"]


def test_serve_command_runs(monkeypatch, tmp_path) -> None:
    calls = {}
    monkeypatch.setattr(api.uvicorn, "run", lambda app, **kw: calls.update(kw))
    cfg = tmp_path / "config.toml"
    cfg.write_text('data_dir = "data"\n', encoding="utf-8")
    result = CliRunner().invoke(cli.app, ["serve", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert (calls["host"], calls["port"]) == ("127.0.0.1", 8765)
    assert "http://127.0.0.1:8765" in result.output


def test_services_tables_match_cli(seeded) -> None:
    assert list(services.instruments_table(seeded)["root"]) == sorted(seeded.instruments)
    assert list(services.spreads_table(seeded)["name"]) == sorted(seeded.spreads)


# --- data routes --------------------------------------------------------------------------------------------------


def test_routes_equal_services(client, seeded) -> None:
    body = client.get("/v1/continuous/ZS", params={"depth": 2, "start": "2026-10-01"}).json()
    assert (body["root"], body["unit"]) == ("ZS", "USc/bu")
    assert body["rows"] == api.to_records(services.continuous(seeded, "ZS", depth=2, start="2026-10-01"))
    carry = client.get("/v1/carry/ZS", params={"near": 1, "far": 3}).json()
    assert carry["rows"] == api.to_records(services.carry(seeded, "ZS", near=1, far=3))
    history = client.get("/v1/history/ZS", params={"start": "2026-12-01", "end": "2026-12-04"}).json()
    assert history["rows"] == api.to_records(services.history(seeded, "ZS", start="2026-12-01", end="2026-12-04"))
    assert {r["base_date"] for r in history["rows"]} == {"2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"}
    curve = client.get("/v1/curves/ZS", params={"date": "2026-12-04"}).json()
    assert curve["base_date"] == "2026-12-04"
    assert curve["rows"] == api.to_records(services.curve(seeded, "ZS", date="2026-12-04").rows)
    spread = client.get("/v1/spreads/crush/series").json()
    assert (spread["name"], spread["unit"]) == ("crush", seeded.spread("crush").unit)
    assert spread["rows"] == api.to_records(services.spread(seeded, "crush"))
    seasonal = client.get("/v1/seasonal/ZS", params={"by": "week"}).json()
    view = services.seasonal(seeded, "ZS", by="week")
    assert (seasonal["target"], seasonal["series"], seasonal["unit"]) == ("ZS", view.label, "log")
    assert seasonal["rows"] == api.to_records(view.profile.reset_index())


def test_missing_history_404(client, seeded) -> None:
    seeded.history_path("ZC").unlink()
    for path in ("/v1/continuous/ZC", "/v1/history/ZC", "/v1/curves/ZC", "/v1/spreads/zc_cal/series"):
        response = client.get(path)
        if path.startswith("/v1/spreads") and response.status_code == 400:
            continue  # no such built-in spread: unknown name is a 400, covered below
        assert response.status_code == 404, path
        assert response.json()["error"] == "DataNotFoundError"
        assert str(seeded.data_dir) not in response.text
        assert "data" + "/" not in response.json()["detail"]
    assert client.get("/v1/curves/ZS", params={"date": "2026-12-05"}).status_code == 404  # a Saturday


def test_unknown_names_400(client) -> None:
    for path in ("/v1/continuous/QQ", "/v1/spreads/nope/series", "/v1/seasonal/nope"):
        response = client.get(path)
        assert response.status_code == 400, path
        assert response.json()["error"] in {"ContractError", "ConfigError"}


def test_empty_window_200(client) -> None:
    response = client.get("/v1/continuous/ZS", params={"start": "2027-06-01"})
    assert response.status_code == 200
    assert response.json()["rows"] == []


@pytest.mark.parametrize(
    ("path", "params"),
    [
        ("/v1/curves/ZS", {"date": "2026-13-01"}),
        ("/v1/continuous/ZS", {"depth": 0}),
        ("/v1/continuous/ZS", {"depth": "abc"}),
        ("/v1/carry/ZS", {"near": 0}),
        ("/v1/seasonal/ZS", {"by": "decade"}),
        ("/v1/history/ZS", {"start": "yesterday"}),
    ],
)
def test_bad_query_422(client, path, params) -> None:
    response = client.get(path, params=params)
    assert response.status_code == 422
    assert response.json()["error"] == "ValidationError"


def test_root_case_insensitive(client) -> None:
    upper = client.get("/v1/continuous/ZS").json()
    assert client.get("/v1/continuous/zs").json() == upper
    assert client.get("/v1/continuous/%20zs").json() == upper


# --- compute routes -----------------------------------------------------------------------------------------------


def test_backtest_route_equals_service(client, seeded) -> None:
    body = {"signal": "momentum", "assets": ["ZS", "ZC", "crush"], "lookback": 21, "skip": 5, "vol_window": 20}
    out = client.post("/v1/backtest", json=body).json()
    run = services.backtest_run(seeded, "momentum", ["ZS", "ZC", "crush"], lookback=21, skip=5, vol_window=20)
    assert run.stats is not None
    assert run.result is not None
    from dataclasses import asdict

    assert out["stats"] == api.jsonable(asdict(run.stats))
    assert (out["assets"], out["skipped"], "daily" in out) == (["ZS", "ZC", "crush"], {}, False)
    daily = client.post("/v1/backtest", json=body | {"include_daily": True}).json()["daily"]
    assert daily == api.to_records(run.result.frame)
    seeded.history_path("ZS").unlink()
    none = client.post("/v1/backtest", json=body | {"assets": ["ZS"]})
    assert none.status_code == 200  # every asset skipped: empty, not 404 (spec call 1)
    assert none.json()["stats"] is None
    assert set(none.json()["skipped"]) == {"ZS"}
    assert client.post("/v1/backtest", json=body | {"signal": "nope"}).status_code == 400


def test_sweep_route(client, seeded) -> None:
    body = {"assets": ["ZS", "ZC"], "lookbacks": [21, 42], "skips": [0, 5], "vol_windows": [20], "device": "cpu"}
    out = client.post("/v1/sweep", json=body).json()
    run = services.sweep_run(seeded, ["ZS", "ZC"], [21, 42], [0, 5], [20], device="cpu")
    assert out["rows"] == api.to_records(run.table)
    assert out["assets"] == ["ZS", "ZC"]


def test_price_scalar_and_list(client) -> None:
    from commodities_quant.options import GREEKS, black76_greeks, black76_price

    haug = client.post(
        "/v1/options/price", json={"f": 19, "k": 19, "t": 0.75, "sigma": 0.28, "r": 0.1, "is_call": False}
    )
    assert round(haug.json()["price"], 4) == 1.7011
    lists = {"f": [100, 110], "k": 100, "t": 0.5, "sigma": [0.2, 0.3], "is_call": [True, False], "greeks": True}
    out = client.post("/v1/options/price", json=lists).json()
    expected = black76_price(np.array([100, 110.0]), 100.0, 0.5, np.array([0.2, 0.3]), is_call=np.array([True, False]))
    np.testing.assert_allclose(out["price"], expected, rtol=1e-12)
    assert set(out["greeks"]) == set(GREEKS)
    g = black76_greeks(np.array([100, 110.0]), 100.0, 0.5, np.array([0.2, 0.3]), is_call=np.array([True, False]))
    np.testing.assert_allclose(out["greeks"]["vega"], g["vega"], rtol=1e-12)
    bad = client.post("/v1/options/price", json={"f": [1, 2, 3], "k": [1, 2], "t": 1, "sigma": 0.2})
    assert bad.status_code == 422


def _quote_rows(seeded) -> list[dict]:
    from tests.test_services import _chain

    return api.to_records(_chain(seeded))


def test_iv_route_equals_service(client, seeded) -> None:
    from tests.test_services import _chain

    out = client.post("/v1/options/iv", json={"quotes": _quote_rows(seeded)}).json()
    expected = services.quotes_with_vols(seeded, _chain(seeded))
    np.testing.assert_allclose([r["iv"] for r in out["rows"]], expected["iv"], rtol=1e-12)
    assert {"T", "k", "iv", "otm"} <= set(out["rows"][0])
    empty = client.post("/v1/options/iv", json={"quotes": [_quote_rows(seeded)[0] | {"kind": "X"}]})
    assert (empty.status_code, empty.json()["rows"]) == (200, [])


def test_surface_route(client, seeded) -> None:
    from commodities_quant.options import black76_price
    from tests.test_services import _chain

    near = _chain(seeded, drop_forward=False)
    far = near.assign(expiry="2027-02-19")
    f = float(near["forward"].iloc[0])
    t_far = (pd.Timestamp("2027-02-19") - pd.Timestamp("2026-12-08")).days / 365
    # far vols at 0.05: total variance below the near expiry's at every k -> calendar violations
    far["price"] = [
        float(black76_price(f, k, t_far, 0.05, is_call=c == "C"))
        for k, c in zip(far["strike"], far["kind"], strict=True)
    ]
    rows = api.to_records(pd.concat([near, far], ignore_index=True))
    out = client.post(
        "/v1/options/surface", json={"quotes": rows, "grid": {"k": [-0.02, 0.0, 0.02], "t": [0.05, 0.1]}}
    ).json()
    assert out["expiries"] == ["2026-12-24", "2027-02-19"]
    assert {"expiry", "t", "k", "vol"} <= set(out["points"][0])
    assert any(r["kind"] == "calendar" for r in out["arbitrage"])
    assert np.asarray(out["vols"]).shape == (2, 3)
    surface = services.surface_from_quotes(seeded, pd.DataFrame(rows))
    np.testing.assert_allclose(
        out["vols"], surface.vol(np.array([-0.02, 0.0, 0.02])[None, :], np.array([0.05, 0.1])[:, None])
    )


def _portfolio_rows() -> list[dict]:
    from tests.test_services import _portfolio

    return api.to_records(_portfolio())


def test_risk_route_equals_service(client, seeded) -> None:
    from tests.test_services import _portfolio

    body = {"portfolio": _portfolio_rows(), "level": 0.95, "window": 60, "paths": 5000, "device": "cpu"}
    out = client.post("/v1/risk", json=body).json()
    run = services.risk_run(seeded, _portfolio(), level=0.95, window=60, paths=5000, device="cpu")
    assert out["as_of"] == "2026-12-08"
    assert [(r["method"], r["var"], r["es"], r["note"]) for r in out["results"]] == [
        (r.method, r.var, r.es, r.note) for r in run.results
    ]
    assert out["results"][0]["as_of"] == "2026-12-08"
    missing = client.post("/v1/risk", json=body | {"portfolio": [_portfolio_rows()[0] | {"underlying": "CL"}]})
    assert missing.status_code == 404


def test_limits_422(client) -> None:
    too_many = list(range(10**6 + 1))
    assert client.post("/v1/options/price", json={"f": too_many, "k": 1, "t": 1, "sigma": 0.2}).status_code == 422
    paths = {"portfolio": _portfolio_rows(), "paths": 10**7 + 1}
    assert client.post("/v1/risk", json=paths).status_code == 422
    rows = {"portfolio": _portfolio_rows() * 3334}  # 10_002 rows
    assert client.post("/v1/risk", json=rows).status_code == 422
    grid = {"assets": ["ZS"], "lookbacks": list(range(2, 202)), "skips": list(range(51)), "vol_windows": [20]}
    assert client.post("/v1/sweep", json=grid).status_code == 422  # 200 x 51 = 10_200 combinations


def test_nan_in_body(client) -> None:
    raw = '{"f": NaN, "k": 100, "t": 0.5, "sigma": 0.2}'
    response = client.post("/v1/options/price", content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 200
    assert response.json()["price"] is None
    inf = '{"f": [100, Infinity], "k": 100, "t": 0.5, "sigma": 0.2}'
    response = client.post("/v1/options/price", content=inf, headers={"content-type": "application/json"})
    assert response.status_code == 200
    assert response.json()["price"][0] is not None


def test_concurrent_requests_identical(client, seeded) -> None:
    from concurrent.futures import ThreadPoolExecutor

    risk = {"portfolio": _portfolio_rows(), "level": 0.95, "window": 60, "paths": 20_000, "device": "cpu"}
    iv = {"quotes": _quote_rows(seeded), "device": "cpu"}
    calls = [("/v1/risk", risk), ("/v1/options/iv", iv)] * 4
    sequential = [client.post(path, json=body).json() for path, body in calls]
    with ThreadPoolExecutor(max_workers=8) as pool:
        concurrent = list(pool.map(lambda c: client.post(c[0], json=c[1]).json(), calls))
    assert concurrent == sequential


# --- final review fixes -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "params"),
    [
        ("/v1/continuous/ZS", {"depth": 1000}),
        ("/v1/continuous/ZS", {"depth": 10**20}),
        ("/v1/carry/ZS", {"near": 500, "far": 1000}),
        ("/v1/carry/ZS", {"far": 10**20}),
        ("/v1/spreads/crush/series", {"depth": 1000}),
        ("/v1/seasonal/crush", {"depth": 1000}),
    ],
)
def test_unbounded_depth_422(client, path, params) -> None:
    assert client.get(path, params=params).status_code == 422


def _risk_rows() -> list[dict]:
    from tests.test_services import _portfolio

    return api.to_records(_portfolio())


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/backtest", {"signal": "momentum", "assets": ["ZS"], "lookback": 10**30}),
        ("/v1/backtest", {"signal": "momentum", "assets": ["ZS"], "vol_window": 10**30}),
        ("/v1/backtest", {"signal": "momentum", "assets": ["ZS"], "depth": 1000}),
        ("/v1/sweep", {"assets": ["ZS"], "lookbacks": [10**30]}),
        ("/v1/sweep", {"assets": ["ZS"], "skips": [-1]}),
        ("/v1/sweep", {"assets": ["ZS"], "depth": 1000}),
        ("/v1/risk", {"portfolio": "ROWS", "horizon": 10**30}),
        ("/v1/risk", {"portfolio": "ROWS", "window": 10**30}),
        ("/v1/risk", {"portfolio": "ROWS", "as_of": "0001-01-01"}),
    ],
)
def test_huge_or_out_of_range_body_422(client, path, body) -> None:
    if body.get("portfolio") == "ROWS":
        body |= {"portfolio": _risk_rows()}
    response = client.post(path, json=body)
    assert response.status_code == 422, response.text


def test_out_of_range_dates_422(client, seeded) -> None:
    quote = _quote_rows(seeded)[0]
    assert client.post("/v1/options/iv", json={"quotes": [quote | {"base_date": "0001-01-01"}]}).status_code == 422
    for expiry in ("9999-12-31", "2300-01-01", "1600-01-01"):
        rows = _risk_rows()
        rows[1] |= {"expiry": expiry}
        assert client.post("/v1/risk", json={"portfolio": rows}).status_code == 422, expiry


def test_backtest_without_priced_rows_is_empty(client, seeded) -> None:
    run = services.backtest_run(seeded, "momentum", ["ZS"], lookback=21, skip=5, depth=10)  # 3 contracts stored
    assert (run.result, run.stats, run.assets) == (None, None, [])
    out = client.post(
        "/v1/backtest", json={"signal": "momentum", "assets": ["ZS"], "lookback": 21, "skip": 5, "depth": 10}
    )
    assert out.status_code == 200
    assert out.json()["stats"] is None
    cfg = seeded.data_dir.parent / "config.toml"
    result = CliRunner().invoke(
        cli.app,
        ["backtest", "momentum", "ZS", "--lookback", "21", "--skip", "5", "--depth", "10", "--config", str(cfg)],
    )
    assert result.exit_code == 1
    assert "no data for any asset" in result.output


def test_health_reports_gpu_available(client) -> None:
    from commodities_quant import gpu_available

    assert client.get("/v1/health").json()["gpu_available"] is gpu_available()


def test_serve_port_out_of_range_exit_2(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(api.uvicorn, "run", lambda app, **kw: (_ for _ in ()).throw(AssertionError("must not serve")))
    cfg = tmp_path / "config.toml"
    cfg.write_text('data_dir = "data"\n', encoding="utf-8")
    for port in ("70000", "0", "-1"):
        assert CliRunner().invoke(cli.app, ["serve", "--port", port, "--config", str(cfg)]).exit_code == 2


# --- relationships (M6) -------------------------------------------------------------------------------------------


def test_leadlag_route(client) -> None:
    response = client.post("/v1/leadlag", json={"x": "ZS", "y": "ZM", "max_lag": 5})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["assets"] == ["ZS", "ZM"]
    assert set(body["ccf"]) >= {"lags", "ccf", "best_lag", "pvalue", "llr", "n"}
    assert len(body["ccf"]["lags"]) == len(body["hy"]["corr"]) == 11
    assert set(body["granger"]) == {"lag", "f_xy", "p_xy", "f_yx", "p_yx", "n"}


def test_cointegration_route(client) -> None:
    response = client.post("/v1/cointegration", json={"assets": ["ZS", "ZM"], "bootstrap": 19, "k_ar_diff": 1})
    assert response.status_code == 200, response.text
    body = response.json()
    jo = body["johansen"]
    assert len(jo["trace"]) == 2
    assert jo["bootstrap"] in {0, 19}
    assert set(jo["beta"][0]) == {"asset", "ci1", "ci2"}
    assert body["hedge"]["method"] == "dols"
    assert set(body["hedge"]["beta"]) == {"ZM"}
    assert "spread" not in body["hedge"]  # the series is not returned, only its statistics
    assert body["eg"] is not None
    assert body["po"] is not None


def test_unitroot_route(client) -> None:
    response = client.post("/v1/unitroot", json={"asset": "ZS", "on": "returns", "trend": "ct"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert [r["test"] for r in body["tests"]] == ["adf", "dfgls", "pp", "kpss", "za"]
    assert body["verdict"] in {"stationary", "unit root", "inconclusive"}


@pytest.mark.parametrize(
    ("route", "payload"),
    [
        ("/v1/leadlag", {"x": "ZS", "y": "ZM", "max_lag": 61}),
        ("/v1/leadlag", {"x": "ZS", "y": "ZM", "depth": 0}),
        ("/v1/cointegration", {"assets": ["ZS"] * 13}),
        ("/v1/cointegration", {"assets": ["ZS"]}),
        ("/v1/cointegration", {"assets": ["ZS", "ZM"], "bootstrap": 10_000}),
        ("/v1/cointegration", {"assets": ["ZS", "ZM"], "det_order": -1}),
        ("/v1/cointegration", {"assets": ["ZS", "ZM"], "k_ar_diff": 25}),
        ("/v1/cointegration", {"assets": ["ZS", "ZM"], "hedge": "nope"}),
        ("/v1/unitroot", {"asset": "ZS", "trend": "n"}),
        ("/v1/unitroot", {"asset": "ZS", "on": "prices"}),
    ],
)
def test_relationship_bounds_422(client, route, payload) -> None:
    assert client.post(route, json=payload).status_code == 422


def test_relationship_errors(client, monkeypatch) -> None:
    assert client.post("/v1/leadlag", json={"x": "ZS", "y": "GC"}).status_code == 404
    assert client.post("/v1/unitroot", json={"asset": "QQ"}).status_code == 400
    assert client.post("/v1/leadlag", json={"x": "ZS", "y": "ZS"}).status_code == 400
    monkeypatch.setitem(sys.modules, "arch.unitroot", None)
    missing = client.post("/v1/unitroot", json={"asset": "ZS"})
    assert missing.status_code == 501
    assert "commodities-quant[stats]" in missing.json()["detail"]


# --- deseasonalization (M7) ---------------------------------------------------------------------------------------


def test_deseasonalize_route(client) -> None:
    response = client.post("/v1/deseasonalize", json={"asset": "ZS", "method": "harmonic", "harmonics": 2})
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"asset", "method", "n", "by_month", "amplitude", "harmonics", "r2", "tests", "verdict"}
    assert [r["month"] for r in body["by_month"]] == list(range(1, 13))
    assert body["by_month"][0]["seasonal"] is None  # four months stored: NaN -> null
    assert body["amplitude"] is None
    assert [r["test"] for r in body["tests"]] == ["kruskal_month", "harmonic_wald", "month_f"]
    assert body["verdict"] == "inconclusive"


def test_curve_seasonality_route(client, seeded) -> None:
    from commodities_quant.storage import save_history
    from tests.conftest import seasonal_history

    frame = seasonal_history(seeded.spec("ZC"), years=2, premium={3: 0.02, 9: -0.03}, seed=6)
    assert save_history(frame, seeded.history_path("ZC"), force=True)
    response = client.post("/v1/curve-seasonality", json={"root": "ZC", "basis": "months"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"root", "model", "basis", "premium", "dates_used", "dates_skipped", "params", "loglike"}
    rows = {r["month"]: r for r in body["premium"]}
    assert rows[1]["premium"] is None  # ZC does not list January
    assert rows[9]["premium"] - rows[3]["premium"] == pytest.approx(-0.05, abs=0.01)
    assert body["params"] is None
    text = response.text
    assert "last_price" not in text
    assert "deseasonalized" not in text


@pytest.mark.parametrize(
    ("route", "payload"),
    [
        ("/v1/deseasonalize", {"asset": "ZS", "method": "x13"}),
        ("/v1/deseasonalize", {"asset": "ZS", "harmonics": 13}),
        ("/v1/deseasonalize", {"asset": "ZS", "harmonics": 0}),
        ("/v1/curve-seasonality", {"root": "ZC", "basis": "weeks"}),
        ("/v1/curve-seasonality", {"root": "ZC", "harmonics": 7}),
        ("/v1/curve-seasonality", {"root": "ZC", "max_tau": 0.1}),
        ("/v1/curve-seasonality", {"root": "ZC", "max_tau": 6}),
        ("/v1/curve-seasonality", {"root": "ZC", "model": "nope"}),
        ("/v1/curve-seasonality", {"root": "ZC", "model": "sorensen", "harmonics": 3}),
    ],
)
def test_deseason_bounds_422(client, route, payload) -> None:
    assert client.post(route, json=payload).status_code == 422


def test_deseason_errors(client, monkeypatch) -> None:
    assert client.post("/v1/deseasonalize", json={"asset": "CL"}).status_code == 404
    assert client.post("/v1/curve-seasonality", json={"root": "CL"}).status_code == 404
    assert client.post("/v1/curve-seasonality", json={"root": "QQ"}).status_code == 400
    monkeypatch.setitem(sys.modules, "statsmodels.tsa.seasonal", None)
    missing = client.post("/v1/deseasonalize", json={"asset": "ZS", "method": "mstl"})
    assert missing.status_code == 501
    assert "commodities-quant[stats]" in missing.json()["detail"]

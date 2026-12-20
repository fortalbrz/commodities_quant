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
    assert api.DEFAULT_PORT == 8765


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

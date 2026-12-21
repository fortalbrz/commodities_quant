"""validate_run: the validation of a momentum grid over stored data (service, CLI command and HTTP route)."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from commodities_quant import api, services
from commodities_quant.cli import app
from commodities_quant.continuous import continuous_series
from commodities_quant.errors import ConfigError
from commodities_quant.panel import asset_panel
from commodities_quant.storage import load_frame, load_history
from commodities_quant.sweep import sweep_returns
from commodities_quant.validation import ValidationReport, validate_trials

GRID = {"lookbacks": [21, 42], "skips": [0, 5], "vol_windows": [20]}
FAST = {"n_boot": 200, "n_blocks": 4, "device": "cpu"}
runner = CliRunner()


@pytest.fixture
def cfg(seeded, tmp_path):
    return tmp_path / "config.toml"  # the file `seeded` was loaded from


@pytest.fixture
def client(seeded) -> TestClient:
    return TestClient(api.create_app(seeded), raise_server_exceptions=False)


def test_validate_run_equals_the_library(seeded) -> None:
    run = services.validate_run(seeded, ["ZS", "ZC"], **GRID, **FAST)
    frames = {r: continuous_series(load_history(seeded.history_path(r)), seeded.spec(r)) for r in ("ZS", "ZC")}
    rets = sweep_returns(asset_panel(frames), [21, 42], [0, 5], [20], costs={"ZS": 2e-4, "ZC": 2e-4}, device="cpu")
    expected = validate_trials(rets, **FAST)
    assert isinstance(run.report, ValidationReport)
    pd.testing.assert_frame_equal(run.report.table, expected.table)
    assert run.report.verdict == expected.verdict
    assert run.assets == ["ZS", "ZC"]
    assert run.report.n_trials == 4


def test_validate_run_without_data_and_bad_depth(seeded) -> None:
    seeded.history_path("ZS").unlink()
    run = services.validate_run(seeded, ["ZS"], **GRID, **FAST)
    assert run.report is None
    assert run.assets == []
    assert set(run.skipped) == {"ZS"}
    with pytest.raises(ConfigError, match="depth"):
        services.validate_run(seeded, ["ZC"], **GRID, depth=0)


def test_validate_command(cfg, seeded) -> None:
    args = ["validate", "momentum", "ZS", "ZC", "--lookbacks", "21,42", "--skips", "0,5", "--vol-windows", "20"]
    result = runner.invoke(app, [*args, "--n-boot", "200", "--blocks", "4", "--device", "cpu", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert "verdict" in result.stdout.lower()
    out = load_frame(seeded.backtest_path("validation"))
    assert len(out) == 4
    assert {"lookback", "skip", "vol_window", "annual_sharpe", "p_holm"} <= set(out.columns)
    assert runner.invoke(app, ["validate", "carry", "ZS", "--config", str(cfg)]).exit_code == 2
    assert runner.invoke(app, ["validate", "momentum", "ZS", "--lookbacks", "a", "--config", str(cfg)]).exit_code == 2
    bad = runner.invoke(app, ["validate", "momentum", "ZS", "--lookbacks", "5", "--skips", "5", "--config", str(cfg)])
    assert bad.exit_code == 2


def test_validate_command_no_data_exit_1(cfg, seeded) -> None:
    seeded.history_path("ZS").unlink()
    args = ["validate", "momentum", "ZS", "--lookbacks", "21", "--skips", "0", "--config", str(cfg)]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "no data" in result.stdout


def test_validate_route(client, seeded) -> None:
    body = {"assets": ["ZS", "ZC"], **GRID, "n_boot": 200, "n_blocks": 4, "device": "cpu"}
    out = client.post("/v1/validate", json=body).json()
    run = services.validate_run(seeded, ["ZS", "ZC"], **GRID, **FAST)
    assert run.report is not None
    assert out["assets"] == ["ZS", "ZC"]
    assert out["verdict"] == run.report.verdict
    assert out["n_trials"] == 4
    assert out["table"] == api.to_records(run.report.table.reset_index())
    assert out["dsr"]["column"] is not None
    assert set(out) >= {"best", "dsr", "pbo", "spa", "ci", "n_obs", "first_row", "skipped"}


def test_validate_route_nan_is_null_and_limits(client, seeded) -> None:
    body = {"assets": ["ZS"], "lookbacks": [21], "skips": [0], "vol_windows": [20], "n_blocks": 4, "device": "cpu"}
    out = client.post("/v1/validate", json=body)
    assert out.status_code == 200  # one trial: a NaN report, not an error
    assert out.json()["verdict"] == "inconclusive"
    assert out.json()["dsr"]["dsr"] is None
    assert out.json()["pbo"]["pbo"] is None
    too_many = client.post("/v1/validate", json=body | {"n_boot": 10**6})
    assert too_many.status_code == 422
    seeded.history_path("ZS").unlink()
    none = client.post("/v1/validate", json=body)
    assert none.status_code == 200
    assert none.json()["verdict"] is None


def test_validate_route_caps_the_bootstrap_work(client) -> None:
    grid = {
        "assets": ["ZS"],
        "lookbacks": list(range(2, 102)),
        "skips": list(range(100)),
        "vol_windows": [20],
        "n_boot": 9999,
    }
    assert client.post("/v1/validate", json=grid).status_code == 422  # 10 000 combinations x 9 999 replicates


def test_validate_command_negative_seed_exit_2(cfg, seeded) -> None:
    args = [
        "validate",
        "momentum",
        "ZS",
        "ZC",
        "--lookbacks",
        "21,42",
        "--skips",
        "0",
        "--seed",
        "-1",
        "--device",
        "cpu",
    ]
    assert runner.invoke(app, [*args, "--config", str(cfg)]).exit_code == 2

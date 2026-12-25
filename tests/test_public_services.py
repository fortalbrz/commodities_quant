"""The public data store through the services, the ``fetch-data`` command and the COT backtest signals."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from commodities_quant import ConfigError, DataNotFoundError, api, cli, services
from commodities_quant.public_data import COT_FIELDS, HttpClient
from commodities_quant.storage import load_frame
from tests.test_public_data import FakeResponse, FakeSession

runner = CliRunner()
TODAY = dt.date(2026, 12, 24)
CODES = {"ZS": "005602", "ZC": "002602"}
ARGS = {"lookback": 20, "vol_window": 20}


def _rows(n: int = 120, seed: int = 0, last: str = "2026-12-08") -> list[dict[str, str]]:
    """``n`` weekly reports of ZS and ZC up to ``last``, as the API returns them."""
    rng = np.random.default_rng(seed)
    out = []
    for day in pd.date_range(end=last, periods=n, freq="7D"):
        for code in CODES.values():
            values = dict(zip(COT_FIELDS.values(), [1000, *rng.integers(100, 400, 4)], strict=True))
            out.append(
                {"cftc_contract_market_code": code, "report_date_as_yyyy_mm_dd": f"{day.date()}T00:00:00.000"}
                | {k: str(v) for k, v in values.items()}
            )
    return out


def _client(*answers) -> HttpClient:
    return HttpClient(session=FakeSession(*answers), retries=1, sleep=lambda _: None)


@pytest.fixture
def with_cot(seeded):
    services.fetch_public(seeded, "cot", client=_client(FakeResponse(_rows())), today=TODAY)
    return seeded


def test_fetch_public_stores_and_refreshes(seeded) -> None:
    session = FakeSession(FakeResponse(_rows()), FakeResponse(_rows()[-4:]))
    client = HttpClient(session=session, retries=1, sleep=lambda _: None)
    run = services.fetch_public(seeded, "COT", client=client, today=TODAY)
    assert (run.source, run.added, run.revised, run.errors) == ("cot", 120 * 2 * 5, 0, ())
    assert run.start == dt.date(2006, 6, 13)
    assert run.last == pd.Timestamp("2026-12-08")
    assert run.path == seeded.data_dir / "exogenous" / "cot.parquet"
    frame = services.cot_frame(seeded)
    assert set(frame["code"]) == set(CODES.values())
    assert len(frame) == 240
    before = run.path.read_bytes()
    again = services.fetch_public(seeded, "cot", client=client, today=TODAY)
    assert (again.added, again.revised) == (0, 0)
    assert run.path.read_bytes() == before


def test_the_default_start_goes_back_sixty_days_once_every_product_is_stored(seeded) -> None:
    from dataclasses import replace

    two = replace(seeded, instruments={r: seeded.instruments[r] for r in CODES})
    services.fetch_public(two, "cot", client=_client(FakeResponse(_rows())), today=TODAY)
    run = services.fetch_public(two, "cot", client=_client(FakeResponse([])), today=TODAY)
    assert run.start == dt.date(2026, 10, 9)
    more = services.fetch_public(seeded, "cot", client=_client(FakeResponse([])), today=TODAY)
    assert more.start == dt.date(2006, 6, 13)  # products without stored data need their whole history


def test_a_failed_download_leaves_the_store(with_cot) -> None:
    path = with_cot.public_path("cot")
    before = path.read_bytes()
    run = services.fetch_public(with_cot, "cot", client=_client(FakeResponse("no", 500)), today=TODAY)
    assert run.errors
    assert (run.added, run.last) == (0, pd.Timestamp("2026-12-08"))
    assert path.read_bytes() == before


def test_an_unreadable_store_is_never_overwritten(seeded) -> None:
    path = seeded.public_path("cot")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not parquet")
    with pytest.raises(ConfigError, match="readable"):
        services.fetch_public(seeded, "cot", client=_client(FakeResponse(_rows())), today=TODAY)
    assert path.read_bytes() == b"not parquet"


def test_public_errors(seeded) -> None:
    from dataclasses import replace

    with pytest.raises(ConfigError, match="unknown source"):
        services.fetch_public(seeded, "nope")
    with pytest.raises(DataNotFoundError, match="fetch-data cot"):
        services.cot_frame(seeded)
    bare = replace(seeded, instruments={"SJC": seeded.instruments["SJC"]})
    with pytest.raises(ConfigError, match="cftc"):
        services.fetch_public(bare, "cot", client=_client(), today=TODAY)


@pytest.mark.parametrize("signal", ["hedging", "speculative"])
def test_cot_signals_backtest_and_flip(with_cot, signal: str) -> None:
    run = services.backtest_run(with_cot, signal, ["ZS", "ZC"], **ARGS)
    assert run.result is not None
    assert run.result.frame["turnover"].sum() > 0
    flipped = services.backtest_run(with_cot, signal, ["ZS", "ZC"], flip=True, **ARGS)
    assert flipped.result is not None
    np.testing.assert_allclose(flipped.result.frame["gross"], -run.result.frame["gross"])
    np.testing.assert_allclose(flipped.result.frame["cost"], run.result.frame["cost"])


def test_cot_signals_need_data_and_a_covered_root(seeded, with_cot) -> None:
    with pytest.raises(ConfigError, match="CFTC"):
        services.backtest_run(with_cot, "hedging", ["crush"], **ARGS)
    with_cot.public_path("cot").unlink()
    with pytest.raises(DataNotFoundError, match="fetch-data cot"):
        services.backtest_run(seeded, "hedging", ["ZS"], **ARGS)


def test_flip_reverses_any_signal(seeded) -> None:
    base = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], skip=5, **ARGS)
    flipped = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], skip=5, flip=True, **ARGS)
    assert base.result is not None
    assert flipped.result is not None
    np.testing.assert_allclose(flipped.result.frame["gross"], -base.result.frame["gross"])


def test_cli_and_api(seeded, tmp_path, monkeypatch) -> None:
    cfg = ["--config", str(tmp_path / "config.toml")]
    monkeypatch.setattr(cli, "_today", lambda: TODAY)
    missing = runner.invoke(cli.app, ["backtest", "hedging", "ZS", *cfg])
    assert missing.exit_code == 1
    assert "fetch-data cot" in missing.output.replace("\n", " ")
    monkeypatch.setattr(cli, "_http", lambda: _client(FakeResponse("no", 404)))
    failed = runner.invoke(cli.app, ["fetch-data", "cot", *cfg])
    assert failed.exit_code == 1
    assert "left unchanged" in failed.output.replace("\n", " ")
    monkeypatch.setattr(cli, "_http", lambda: _client(FakeResponse(_rows())))
    done = runner.invoke(cli.app, ["fetch-data", "cot", *cfg])
    assert done.exit_code == 0, done.output
    assert "1200 new, 0 revised" in done.output.replace("\n", " ")
    assert not load_frame(seeded.public_path("cot")).empty
    assert runner.invoke(cli.app, ["fetch-data", "nope", *cfg]).exit_code == 2
    assert runner.invoke(cli.app, ["fetch-data", "cot", "--start", "x", *cfg]).exit_code == 2
    ran = runner.invoke(cli.app, ["backtest", "hedging", "ZS", "ZC", "--lookback", "20", "--flip", *cfg])
    assert ran.exit_code == 0, ran.output
    http = TestClient(api.create_app(seeded), raise_server_exceptions=False)
    body = {"signal": "speculative", "assets": ["ZS", "ZC"], "flip": True, **ARGS}
    assert http.post("/v1/backtest", json=body).status_code == 200
    seeded.public_path("cot").unlink()
    assert http.post("/v1/backtest", json=body).status_code == 404

"""The Databento provider and the separate store of paid data, with a fake client: nothing here uses the network."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from commodities_quant import ConfigError, DependencyError, LicenseError, api, cli, services
from commodities_quant.config import SOURCE_ENV, Settings, load_settings
from commodities_quant.fetch import fetch_history
from commodities_quant.providers.databento import DatabentoProvider, settlement_history
from commodities_quant.storage import load_history, save_history
from tests.conftest import write_histories

runner = CliRunner()
TODAY = dt.date(2026, 12, 8)


def _utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def _definitions(rows: list[tuple]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["ts_recv", "instrument_id", "raw_symbol", "instrument_class", "expiration"])
    return frame.assign(ts_recv=pd.to_datetime(frame["ts_recv"], utc=True),
                        expiration=pd.to_datetime(frame["expiration"], utc=True)).set_index("ts_recv")  # fmt: skip


def _statistics(rows: list[tuple]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["ts_recv", "instrument_id", "ts_ref", "price", "stat_type", "stat_flags"])
    return frame.assign(ts_recv=pd.to_datetime(frame["ts_recv"], utc=True),
                        ts_ref=pd.to_datetime(frame["ts_ref"], utc=True)).set_index("ts_recv")  # fmt: skip


DEFS = _definitions([
    ("2026-12-01", 1, "ZSF7", "F", "2027-01-14T18:01"),
    ("2026-12-01", 2, "ZSH7", "F", "2027-03-12T18:01"),
    ("2026-12-01", 3, "ZSF7-ZSH7", "S", "2027-01-14T18:01"),
])  # fmt: skip


@pytest.fixture
def settings(tmp_path, monkeypatch) -> Settings:
    monkeypatch.delenv(SOURCE_ENV, raising=False)
    (tmp_path / "config.toml").write_text('data_dir = "data"\n', encoding="utf-8")
    return load_settings(tmp_path / "config.toml")


class FakeClient:
    """The two calls of the vendor's client that the provider makes; counts what would have been paid."""

    def __init__(self, usd: float = 0.5, level: float = 1000.0) -> None:
        self.usd, self.level = usd, level
        self.costs: list[dict] = []
        self.bought: list[dict] = []
        self.metadata = self.timeseries = self

    def get_dataset_range(self, dataset: str) -> dict[str, str]:
        assert dataset == "GLBX.MDP3"
        return {"start": "2010-06-06T00:00:00.000000000Z", "end": "2026-12-08T22:00:00.000000000Z"}

    def get_cost(self, **request) -> float:
        self.costs.append(request)
        return self.usd

    def get_range(self, path: str, **request) -> None:
        self.bought.append(request)
        start, end = pd.Timestamp(request["start"]), pd.Timestamp(request["end"]).tz_localize(None)
        root = request["symbols"].removesuffix(".FUT")
        days = pd.bdate_range(start, end - pd.Timedelta(1, "s"))
        if request["schema"] == "definition":
            rows = [(d, i, f"{root}{c}", "F", e) for d in days
                    for i, c, e in ((1, "F7", "2027-01-14T18:01"), (2, "H7", "2027-03-12T18:01"))]  # fmt: skip
            _definitions(rows).to_parquet(path)
        else:
            rows = [(d + pd.Timedelta(20, "h"), i, d, self.level + i, 3, 3) for d in days for i in (1, 2)]
            _statistics(rows).to_parquet(path)


def _provider(settings: Settings, client: FakeClient) -> DatabentoProvider:
    paid = settings.with_source("databento")
    return DatabentoProvider(paid.data_dir / "raw", client=client, reader=pd.read_parquet)


# --- parsing ---------------------------------------------------------------------------------------------------------


def test_final_settlement_wins_over_preliminary_and_later_over_earlier(settings) -> None:
    stats = _statistics([
        ("2026-12-01T20:00", 1, "2026-12-01", 1001.0, 3, 2),  # preliminary
        ("2026-12-02T01:00", 1, "2026-12-01", 1002.0, 3, 3),  # final
        ("2026-12-02T02:00", 1, "2026-12-01", 1009.0, 3, 2),  # a later preliminary does not replace it
        ("2026-12-01T20:00", 2, "2026-12-01", 1010.0, 3, 2),
        ("2026-12-01T21:00", 2, "2026-12-01", 1011.0, 3, 2),
    ])  # fmt: skip
    got = settlement_history(DEFS, stats, settings.spec("ZS"))
    assert dict(zip(got["contract"], got["last_price"], strict=True)) == {"ZSF27": 1002.0, "ZSH27": 1011.0}
    assert got["maturity"].iloc[0] == pd.Timestamp(settings.spec("ZS").maturity("ZSF27"))
    assert (got["base_date"] == pd.Timestamp("2026-12-01")).all()


def test_spreads_intraday_prices_and_other_statistics_are_left_out(settings) -> None:
    stats = _statistics([
        ("2026-12-01T20:00", 3, "2026-12-01", -9.0, 3, 3),  # calendar spread
        ("2026-12-01T17:00", 1, "2026-12-01", 999.0, 3, 8),  # intraday settlement
        ("2026-12-01T20:00", 1, "2026-12-01", 5.0, 9, 0),  # open interest
        ("2026-12-01T20:00", 1, None, 5.0, 3, 3),  # no session date
        ("2026-12-01T20:00", 1, "2026-12-01", np.nan, 3, 3),
    ])  # fmt: skip
    assert settlement_history(DEFS, stats, settings.spec("ZS")).empty
    assert settlement_history(DEFS.iloc[:0], stats, settings.spec("ZS")).empty


def test_a_reused_instrument_number_keeps_the_contract_of_its_time(settings) -> None:
    defs = _definitions([
        ("2016-12-01", 7, "ZSF7", "F", "2017-01-13T18:01"),
        ("2026-12-01", 7, "ZSF8", "F", "2028-01-14T18:01"),
    ])  # fmt: skip
    stats = _statistics([
        ("2016-12-02T20:00", 7, "2016-12-02", 1000.0, 3, 3),
        ("2026-12-02T20:00", 7, "2026-12-02", 1100.0, 3, 3),
        ("2016-11-30T20:00", 7, "2016-11-30", 990.0, 3, 3),  # before its first definition
    ])  # fmt: skip
    got = settlement_history(defs, stats, settings.spec("ZS"))
    assert list(got["contract"]) == ["ZSF17", "ZSF17", "ZSF28"]


def test_the_delivery_year_can_follow_the_expiry_year(settings) -> None:
    defs = _definitions([("2019-12-02", 5, "CLF0", "F", "2019-12-19T19:30")])
    stats = _statistics([("2019-12-02T20:00", 5, "2019-12-02", 55.9, 3, 3)])
    assert list(settlement_history(defs, stats, settings.spec("CL"))["contract"]) == ["CLF20"]


# --- cost and download -----------------------------------------------------------------------------------------------


def test_requests_are_cut_by_year_and_a_saved_piece_is_not_bought_again(settings) -> None:
    client = FakeClient()
    provider = _provider(settings, client)
    spec = settings.spec("ZS")
    quote = provider.quote(spec, dt.date(2024, 6, 3), dt.date(2025, 6, 2))
    assert quote.usd == pytest.approx(4 * 0.5)  # two schemas, two years
    assert client.bought == []
    first = client.costs[0]
    assert first == {"dataset": "GLBX.MDP3", "symbols": "ZS.FUT", "stype_in": "parent", "schema": "definition",
                     "start": "2024-06-03", "end": "2025-01-01"}  # fmt: skip
    got = provider.curve_history(spec, dt.date(2024, 6, 3), dt.date(2025, 6, 2))
    assert len(client.bought) == 4
    assert got["base_date"].min() == pd.Timestamp("2024-06-03")
    assert got["base_date"].max() == pd.Timestamp("2025-06-02")  # the later week was only read for final prices
    assert provider.quote(spec, dt.date(2024, 6, 3), dt.date(2025, 6, 2)).usd == 0
    provider.curve_history(spec, dt.date(2024, 6, 3), dt.date(2025, 6, 2))
    assert len(client.bought) == 4


def test_an_interrupted_download_leaves_no_piece(settings, monkeypatch) -> None:
    client = FakeClient()

    def broken(path: str, **request) -> None:
        Path(path).write_bytes(b"half")
        raise OSError("connection lost")

    monkeypatch.setattr(client, "get_range", broken)
    provider = _provider(settings, client)
    with pytest.raises(OSError, match="connection lost"):
        provider.curve_history(settings.spec("ZS"), dt.date(2026, 12, 1), TODAY)
    assert provider.quote(settings.spec("ZS"), dt.date(2026, 12, 1), TODAY).usd > 0
    assert not list((settings.with_source("databento").data_dir / "raw").glob("*.zst"))


def test_the_end_is_what_the_vendor_has(settings) -> None:
    client = FakeClient()
    _provider(settings, client).quote(settings.spec("ZS"), dt.date(2026, 12, 1), TODAY)
    assert {c["end"] for c in client.costs} == {"2026-12-08T22:00:00+00:00"}


def test_products_of_other_exchanges_are_refused(settings) -> None:
    with pytest.raises(ConfigError, match="ICE US"):
        _provider(settings, FakeClient()).quote(settings.spec("KC"), dt.date(2026, 12, 1), TODAY)


def test_missing_key_and_missing_client(settings, tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "databento", None)
    with pytest.raises(ConfigError, match="DATABENTO_API_KEY"):
        DatabentoProvider(tmp_path).quote(settings.spec("ZS"), dt.date(2026, 12, 1), TODAY)
    monkeypatch.setenv("DATABENTO_API_KEY", "db-secret")
    with pytest.raises(DependencyError, match=r"commodities-quant\[databento\]") as caught:
        DatabentoProvider(tmp_path).quote(settings.spec("ZS"), dt.date(2026, 12, 1), TODAY)
    assert "db-secret" not in str(caught.value)


# --- the service -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("usd", "limit"), [(2.0, 1.0), (float("nan"), 5.0), (-1.0, 5.0)])
def test_nothing_is_bought_above_the_limit(settings, usd, limit) -> None:
    client = FakeClient(usd=usd)
    run = services.fetch_paid(settings, "ZS", dt.date(2026, 12, 1), max_usd=limit, today=TODAY,
                              provider=_provider(settings, client))  # fmt: skip
    assert run.status == "refused"
    assert client.bought == []
    assert not run.path.exists()


def test_dry_run_then_purchase_then_update(settings) -> None:
    client = FakeClient()
    args = {"provider": _provider(settings, client), "today": TODAY}
    dry = services.fetch_paid(settings, "ZS", dt.date(2026, 11, 2), dry_run=True, **args)
    assert dry.status == "quoted"
    assert dry.usd == pytest.approx(1.0)
    assert client.bought == []
    run = services.fetch_paid(settings, "zs", dt.date(2026, 11, 2), **args)
    assert run.status == "saved"
    assert run.path == settings.data_dir / "vendor" / "databento" / "curves" / "zs_curve_history.parquet"
    assert run.rows == len(load_history(run.path))
    assert not settings.history_path("ZS").exists()  # the free store is untouched
    again = services.fetch_paid(settings, "ZS", **args)
    assert again.first == run.last - dt.timedelta(days=7)
    with pytest.raises(ConfigError, match="max_usd"):
        services.fetch_paid(settings, "ZS", max_usd=-1, **args)


def test_a_price_in_another_unit_is_reported(settings) -> None:
    write_histories(settings.data_dir, roots=("ZS",))
    run = services.fetch_paid(settings, "ZS", dt.date(2026, 12, 1), today=TODAY,
                              provider=_provider(settings, FakeClient(level=10.0)))  # fmt: skip
    assert run.versus_free is not None
    assert run.versus_free < 0.05
    assert run.unit_doubt


def test_the_cost_limit_comes_from_the_configuration(settings, tmp_path) -> None:
    (tmp_path / "capped.toml").write_text('data_dir = "data"\n[parameters.databento]\nmax_usd = 0.25\ndays = 10\n')
    capped = load_settings(tmp_path / "capped.toml")
    client = FakeClient()
    args = {"provider": _provider(capped, client), "today": TODAY}
    run = services.fetch_paid(capped, "ZS", **args)
    assert (run.limit, run.status, run.first) == (0.25, "refused", TODAY - dt.timedelta(days=10))
    assert client.bought == []
    assert services.fetch_paid(capped, "ZS", max_usd=3.0, **args).status == "saved"


# --- the store -------------------------------------------------------------------------------------------------------


def test_the_source_selects_the_store(settings, monkeypatch) -> None:
    paid = settings.with_source("databento")
    assert paid.data_dir == settings.data_dir / "vendor" / "databento"
    assert paid.with_source("databento") == paid
    assert paid.with_source("free") == settings
    for path in (paid.history_path("ZS"), paid.carry_path("ZS"), paid.spread_path("crush", 1), paid.backtest_path("x")):
        assert paid.data_dir in path.parents
    assert paid.public_path("cot") == settings.public_path("cot")  # public data is free
    monkeypatch.setenv(SOURCE_ENV, "databento")
    assert load_settings(settings.source) == paid
    assert load_settings(settings.source, data_source="free") == settings
    monkeypatch.setenv(SOURCE_ENV, "bloomberg")
    with pytest.raises(ConfigError, match="data_source"):
        load_settings(settings.source)


def test_config_file_source(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(SOURCE_ENV, raising=False)
    (tmp_path / "config.toml").write_text('data_dir = "d"\ndata_source = "databento"\n', encoding="utf-8")
    assert load_settings(tmp_path / "config.toml").data_dir == (tmp_path / "d" / "vendor" / "databento").resolve()


def test_free_and_paid_never_mix(settings, tmp_path) -> None:
    text = 'data_dir = "data"\n[instruments.ZS]\nproviders = ["yahoo", "databento"]\n'
    (tmp_path / "mixed.toml").write_text(text, encoding="utf-8")
    mixed = load_settings(tmp_path / "mixed.toml")
    with pytest.raises(ConfigError, match="--provider databento"):
        fetch_history(mixed.spec("ZS"), TODAY, TODAY, mixed)
    with pytest.raises(ConfigError, match="paid store"):
        fetch_history(settings.spec("ZS"), TODAY, TODAY, settings.with_source("databento"))


# --- commands and API ------------------------------------------------------------------------------------------------


@pytest.fixture
def faked(settings, monkeypatch) -> FakeClient:
    client = FakeClient()
    monkeypatch.setattr(cli, "_paid_provider", lambda _: _provider(settings, client))
    monkeypatch.setattr(cli, "_today", lambda: TODAY)
    return client


def test_fetch_command(settings, faked) -> None:
    cfg = ["--config", str(settings.source)]
    fetch = ["fetch", "ZS", "--provider", "databento", "--start", "2026-11-02", *cfg]
    dry = runner.invoke(cli.app, [*fetch, "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "US$ 1.00" in dry.output
    assert faked.bought == []
    refused = runner.invoke(cli.app, [*fetch, "--max-usd", "0.5"])
    assert refused.exit_code == 1
    assert "--max-usd" in refused.output
    assert faked.bought == []
    done = runner.invoke(cli.app, fetch)
    assert done.exit_code == 0, done.output
    assert len(faked.bought) == 2
    shown = runner.invoke(cli.app, ["--source", "databento", "show", "ZS", *cfg])
    assert shown.exit_code == 0, shown.output
    assert "ZSF27" in shown.output
    assert runner.invoke(cli.app, ["show", "ZS", *cfg]).exit_code == 1  # the free store is empty
    assert runner.invoke(cli.app, [*fetch, "--out", "x.parquet"]).exit_code == 2
    assert runner.invoke(cli.app, ["fetch", "ZS", "--dry-run", *cfg]).exit_code == 2
    assert runner.invoke(cli.app, ["fetch", "ZS", "--provider", "nope", *cfg]).exit_code == 2
    assert runner.invoke(cli.app, ["fetch", "KC", "--provider", "databento", *cfg]).exit_code == 2
    assert runner.invoke(cli.app, ["--source", "databento", "fetch", "ZS", "--provider", "yahoo", *cfg]).exit_code == 2


def test_a_dry_run_on_the_paid_store_only_asks_the_price(settings, faked) -> None:
    got = runner.invoke(cli.app, ["--source", "databento", "fetch", "ZS", "--start", "2026-12-01", "--dry-run",
                                  "--config", str(settings.source)])  # fmt: skip
    assert got.exit_code == 0, got.output
    assert len(faked.costs) == 2
    assert faked.bought == []


def test_a_vendor_error_is_one_line(settings, faked, monkeypatch) -> None:
    def refused(**_request) -> float:
        raise RuntimeError("401 auth_authentication_failed")

    monkeypatch.setattr(faked, "get_cost", refused)
    got = runner.invoke(cli.app, ["fetch", "ZS", "--provider", "databento", "--config", str(settings.source)])
    assert got.exit_code == 1
    assert "401" in got.output
    assert "Traceback" not in got.output


def test_api_returns_no_paid_price(settings) -> None:
    write_histories(settings.data_dir)
    paid = settings.with_source("databento")
    for root in ("ZS", "ZM", "ZL"):
        assert save_history(load_history(settings.history_path(root)), paid.history_path(root))
    http = TestClient(api.create_app(paid), raise_server_exceptions=False)
    for route in ("/v1/history/ZS", "/v1/curves/ZS", "/v1/continuous/ZS", "/v1/spreads/crush/series"):
        got = http.get(route)
        assert got.status_code == 403, route
        assert got.json()["error"] == "LicenseError"
        assert TestClient(api.create_app(settings)).get(route).status_code == 200, route
    carry = http.get("/v1/carry/ZS").json()["rows"][0]
    assert "near_price" not in carry
    assert "far_price" not in carry
    assert http.post("/v1/backtest", json={"signal": "carry", "assets": ["ZS"]}).status_code == 200
    assert issubclass(LicenseError, Exception)


def test_the_key_is_listed_and_never_shown(monkeypatch) -> None:
    monkeypatch.setenv("DATABENTO_API_KEY", "db-secret")
    out = runner.invoke(cli.app, ["keys"]).output
    assert "DATABENTO_API_KEY" in out
    assert "db-secret" not in out


# --- the vendor's own reader (only where its client is installed) ----------------------------------------------------


def test_real_records_are_read(settings, tmp_path) -> None:
    pytest.importorskip("databento")
    dbn = pytest.importorskip("databento_dbn")
    from commodities_quant.providers.databento import read_dbn

    def ns(text: str) -> int:
        return _utc(text).value

    def write(name: str, schema: str, record: bytes) -> Path:
        meta = dbn.Metadata("GLBX.MDP3", ns("2026-12-01"), dbn.SType.PARENT, dbn.SType.INSTRUMENT_ID,
                            dbn.Schema.from_str(schema), symbols=["ZS.FUT"], end=ns("2026-12-08"))  # fmt: skip
        path = tmp_path / name
        path.write_bytes(bytes(meta) + record)
        return path

    definition = dbn.InstrumentDefMsg(1, 11, ns("2026-12-01"), ns("2026-12-01"), 250_000_000, 10_000_000, "ZSF7", "ZS",
                                      "FUT", dbn.InstrumentClass.FUTURE, dbn.SecurityUpdateAction.ADD,
                                      expiration=ns("2027-01-14T18:01"))  # fmt: skip
    settle = dbn.StatMsg(1, 11, ns("2026-12-01T20:00"), ns("2026-12-01T20:00"), ns("2026-12-01"), 1_052_250_000_000, 0,
                         dbn.StatType.SETTLEMENT_PRICE, stat_flags=3)  # fmt: skip
    defs = read_dbn(write("d.dbn", "definition", bytes(definition)))
    stats = read_dbn(write("s.dbn", "statistics", bytes(settle)))
    got = settlement_history(defs, stats, settings.spec("ZS"))
    assert got[["contract", "last_price"]].to_numpy().tolist() == [["ZSF27", 1052.25]]


@pytest.mark.live
def test_live_price_question_is_free(settings) -> None:
    """Asks what one week of soybeans would cost; buys nothing. Needs the client and DATABENTO_API_KEY."""
    run = services.fetch_paid(settings, "ZS", dt.date(2026, 11, 30), dt.date(2026, 12, 4), dry_run=True)
    assert run.status == "quoted"
    assert 0 <= run.usd < 5


@pytest.mark.parametrize("by_file", [True, False])
def test_the_paid_store_alone_never_buys(settings, monkeypatch, by_file) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise AssertionError("the vendor was called")

    monkeypatch.setattr(cli.services, "fetch_paid", refuse)
    text = settings.source.read_text(encoding="utf-8")
    if by_file:
        settings.source.write_text('data_source = "databento"\n' + text, encoding="utf-8")
    chosen = [] if by_file else ["--source", "databento"]
    result = runner.invoke(cli.app, [*chosen, "fetch", "ZS", "--config", str(settings.source)])
    assert result.exit_code == 2, result.output
    assert "--provider databento" in result.output

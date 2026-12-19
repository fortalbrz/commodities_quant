"""Tests for the command-line shell (offline: every provider is a fake)."""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from commodities_quant import __version__, cli
from commodities_quant.cli import app, main
from commodities_quant.instruments import load_instruments, tomllib
from commodities_quant.providers import PROVIDERS
from commodities_quant.storage import load_frame, load_history, save_history

TODAY = dt.date(2026, 12, 8)
runner = CliRunner()

ZR = """
[instruments.ZR]
name = "Rough rice"
exchange = "CBOT"
calendar = "us"
months = "FHKNUX"
unit = "US$/cwt"
expiry = { rule = "business_days_before", day = 15, n = 1 }
symbols = { yahoo = "{root}{month}{yy}.CBT" }
providers = ["fake"]
"""
SPECS = load_instruments({"ZR": tomllib.loads(ZR)["instruments"]["ZR"]})


def hist(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """History-schema frame from (date, contract, price) rows; maturities from the built-in specs or ZR's rule."""
    df = pd.DataFrame(
        {
            "base_date": [pd.Timestamp(d) for d, _, _ in rows],
            "contract": [c for _, c, _ in rows],
            "maturity": [pd.Timestamp(SPECS[c[:-3]].maturity(c)) for _, c, _ in rows],
            "last_price": [p for _, _, p in rows],
        },
    )
    return df.astype({"base_date": "datetime64[ns]", "maturity": "datetime64[ns]", "last_price": "float64"})


class FakeProvider:
    def __init__(self, frame: pd.DataFrame | None = None, error: Exception | None = None, failed=()) -> None:
        self.frame = frame if frame is not None else hist([])
        self.error = error
        self.failed_dates = list(failed)
        self.ranges: list[tuple[str, dt.date, dt.date]] = []

    def curve_history(self, spec, start, end):
        self.ranges.append((spec.root, start, end))
        if self.error is not None:
            raise self.error
        return self.frame


@pytest.fixture(autouse=True)
def frozen_today(monkeypatch):
    monkeypatch.setattr(cli, "_today", lambda: TODAY)


@pytest.fixture
def cfg(tmp_path: Path) -> Path:
    path = tmp_path / "config.toml"
    path.write_text('data_dir = "data"\n' + ZR, encoding="utf-8")
    return path


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return tmp_path / "data"


def _use(monkeypatch, **providers: FakeProvider) -> None:
    monkeypatch.setattr(cli, "_factories", lambda: {name: (lambda p=p, **_: p) for name, p in providers.items()})


# --- callback ---------------------------------------------------------------------------------------------------


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == f"commodities-quant {__version__}"


def test_no_arguments_prints_help() -> None:
    result = runner.invoke(app, [])
    assert result.exit_code == 0
    assert "--version" in result.stdout
    for command in ("fetch", "backfill", "show", "instruments"):
        assert command in result.stdout


def test_main_runs_the_app(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["commodities-quant", "--version"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0


def test_verbose_configures_logging(monkeypatch, cfg) -> None:
    calls: list[int] = []
    monkeypatch.setattr(logging, "basicConfig", lambda **kw: calls.append(kw["level"]))
    assert runner.invoke(app, ["-v", "instruments", "--config", str(cfg)]).exit_code == 0
    assert calls == [logging.DEBUG]


def test_real_factories_are_the_registry() -> None:
    assert cli._factories() is PROVIDERS
    assert isinstance(cli._today(), dt.date)


# --- fetch ------------------------------------------------------------------------------------------------------


def test_fetch_writes_and_merges_existing(monkeypatch, cfg, data):
    path = data / "curves" / "zs_curve_history.parquet"
    assert save_history(hist([("2026-12-07", "ZSF27", 1.0)]), path)
    yahoo = FakeProvider(hist([("2026-12-07", "ZSF27", 2.0), ("2026-12-08", "ZSF27", 3.0)]))
    _use(monkeypatch, yahoo=yahoo, b3_mirror=FakeProvider())
    args = ["fetch", "zs", "--config", str(cfg), "--start", "2026-12-07", "--end", "2026-12-08"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.stdout
    assert "saved 2 rows" in result.stdout
    stored = load_history(path)
    assert list(stored["last_price"]) == [2.0, 3.0]  # fresh rows win over stored ones
    assert yahoo.ranges == [("ZS", dt.date(2026, 12, 7), dt.date(2026, 12, 8))]


def test_fetch_first_provider_wins_and_later_fills(monkeypatch, cfg, data):
    yahoo = FakeProvider(hist([("2026-12-08", "ZSF27", 1.0)]))
    mirror = FakeProvider(hist([("2026-12-07", "ZSF27", 5.0), ("2026-12-08", "ZSF27", 9.0)]))
    _use(monkeypatch, yahoo=yahoo, b3_mirror=mirror)
    result = runner.invoke(app, ["fetch", "ZS", "--config", str(cfg), "--start", "2026-12-07"])
    assert result.exit_code == 0, result.stdout
    stored = load_history(data / "curves" / "zs_curve_history.parquet")
    assert list(stored["last_price"]) == [5.0, 1.0]


def test_fetch_default_start_is_incremental(monkeypatch, cfg, data):
    assert save_history(hist([("2026-12-04", "ZSF27", 1.0)]), data / "curves" / "zs_curve_history.parquet")
    yahoo = FakeProvider(hist([("2026-12-07", "ZSF27", 2.0)]))
    _use(monkeypatch, yahoo=yahoo, b3_mirror=FakeProvider())
    assert runner.invoke(app, ["fetch", "ZS", "--config", str(cfg)]).exit_code == 0
    assert yahoo.ranges == [("ZS", dt.date(2026, 12, 5), TODAY)]


def test_fetch_default_start_without_file(monkeypatch, cfg):
    yahoo = FakeProvider(hist([("2026-12-07", "ZSF27", 2.0)]))
    _use(monkeypatch, yahoo=yahoo, b3_mirror=FakeProvider())
    assert runner.invoke(app, ["fetch", "ZS", "--config", str(cfg)]).exit_code == 0
    assert yahoo.ranges == [("ZS", TODAY - dt.timedelta(days=cli.DEFAULT_SPAN_DAYS), TODAY)]


def test_fetch_up_to_date_exits_zero(monkeypatch, cfg, data):  # Review Focus 2
    path = data / "curves" / "zs_curve_history.parquet"
    assert save_history(hist([("2026-12-08", "ZSF27", 1.0)]), path)
    before = load_history(path)
    yahoo = FakeProvider()
    _use(monkeypatch, yahoo=yahoo, b3_mirror=FakeProvider())
    result = runner.invoke(app, ["fetch", "ZS", "--config", str(cfg)])
    assert result.exit_code == 0
    assert "up to date" in result.stdout
    assert load_history(path).equals(before)
    assert yahoo.ranges == []


def test_fetch_rerun_on_a_weekend_is_up_to_date(monkeypatch, cfg, data):  # final review, Focus 2
    monkeypatch.setattr(cli, "_today", lambda: dt.date(2026, 12, 12))  # Saturday
    assert save_history(hist([("2026-12-11", "ZSF27", 1.0)]), data / "curves" / "zs_curve_history.parquet")
    yahoo = FakeProvider()
    _use(monkeypatch, yahoo=yahoo, b3_mirror=FakeProvider())
    result = runner.invoke(app, ["fetch", "ZS", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert "up to date" in result.stdout
    assert yahoo.ranges == []


def test_fetch_same_day_before_settlement_exits_zero(monkeypatch, cfg, data):  # final review, Focus 2
    path = data / "curves" / "zs_curve_history.parquet"
    assert save_history(hist([("2026-12-07", "ZSF27", 1.0)]), path)  # TODAY is Tuesday 2026-12-08
    _use(monkeypatch, yahoo=FakeProvider(), b3_mirror=FakeProvider())
    result = runner.invoke(app, ["fetch", "ZS", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert "no settled data yet" in result.stdout
    assert len(load_history(path)) == 1


def test_fetch_missing_past_sessions_still_exits_1(monkeypatch, cfg, data):
    assert save_history(hist([("2026-12-03", "ZSF27", 1.0)]), data / "curves" / "zs_curve_history.parquet")
    _use(monkeypatch, yahoo=FakeProvider(), b3_mirror=FakeProvider())
    result = runner.invoke(app, ["fetch", "ZS", "--config", str(cfg)])
    assert result.exit_code == 1
    assert "nothing fetched" in result.stdout


def test_fetch_nothing_fetched_exits_1(monkeypatch, cfg, data):
    _use(monkeypatch, yahoo=FakeProvider(), b3_mirror=FakeProvider())
    result = runner.invoke(app, ["fetch", "ZS", "--config", str(cfg)])
    assert result.exit_code == 1
    assert "nothing fetched" in result.stdout
    assert not (data / "curves" / "zs_curve_history.parquet").exists()


def test_fetch_reports_failed_dates_and_provider_errors(monkeypatch, cfg):
    yahoo = FakeProvider(error=RuntimeError("vendor down"))
    mirror = FakeProvider(hist([("2026-12-07", "ZSF27", 5.0)]), failed=[dt.date(2026, 12, 4)])
    _use(monkeypatch, yahoo=yahoo, b3_mirror=mirror)
    result = runner.invoke(app, ["fetch", "ZS", "--config", str(cfg)])
    assert result.exit_code == 0
    assert "2026-12-04" in result.stdout
    assert "yahoo: vendor down" in result.stdout


def test_fetch_custom_out(monkeypatch, cfg, tmp_path):
    _use(monkeypatch, yahoo=FakeProvider(hist([("2026-12-07", "ZSF27", 2.0)])), b3_mirror=FakeProvider())
    out = tmp_path / "elsewhere.parquet"
    assert runner.invoke(app, ["fetch", "ZS", "--config", str(cfg), "--out", str(out)]).exit_code == 0
    assert len(load_history(out)) == 1


@pytest.mark.parametrize(
    "args",
    [
        ("--start", "2026-12-09", "--end", "2026-12-08"),
        ("--start", "08/12/2026"),
        ("--end", "tomorrow"),
    ],
)
def test_fetch_bad_dates_exit_2(cfg, args):
    result = runner.invoke(app, ["fetch", "ZS", "--config", str(cfg), *args])
    assert result.exit_code == 2


def test_unknown_root_exits_2(cfg):
    result = runner.invoke(app, ["fetch", "XX", "--config", str(cfg)])
    assert result.exit_code == 2
    assert "unknown root" in result.output


def test_invalid_config_exits_2(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text('device = "tpu"\n', encoding="utf-8")
    for args in (["fetch", "ZS"], ["backfill", "ZS"], ["show", "ZS"], ["instruments"]):
        result = runner.invoke(app, [*args, "--config", str(bad)])
        assert result.exit_code == 2, args
        assert "device" in result.output


def test_unknown_provider_exits_2(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[instruments.ZS]\nproviders = ["bloomberg"]\n', encoding="utf-8")
    result = runner.invoke(app, ["fetch", "ZS", "--config", str(path)])
    assert result.exit_code == 2
    assert "bloomberg" in result.output


def test_save_failure_exits_1(monkeypatch, cfg):
    _use(monkeypatch, yahoo=FakeProvider(hist([("2026-12-07", "ZSF27", 2.0)])), b3_mirror=FakeProvider())
    monkeypatch.setattr(cli, "save_history", lambda *a, **k: False)
    result = runner.invoke(app, ["fetch", "ZS", "--config", str(cfg)])
    assert result.exit_code == 1
    assert "could not save" in result.stdout


def test_fetch_never_overwrites_a_corrupt_history(monkeypatch, cfg, data):
    path = data / "curves" / "zs_curve_history.parquet"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"truncated parquet")
    _use(monkeypatch, yahoo=FakeProvider(hist([("2026-12-07", "ZSF27", 2.0)])), b3_mirror=FakeProvider())
    result = runner.invoke(app, ["fetch", "ZS", "--config", str(cfg), "--start", "2026-12-07"])
    assert result.exit_code == 1
    assert path.read_bytes() == b"truncated parquet"


# --- backfill ---------------------------------------------------------------------------------------------------


def _zs_history(data: Path) -> Path:
    rows = [
        (str(d.date()), c, 1000.0 + i)
        for i, d in enumerate(pd.bdate_range("2026-11-02", "2026-12-08"))
        for c in ("ZSF27", "ZSH27")
    ]
    path = data / "curves" / "zs_curve_history.parquet"
    assert save_history(hist(rows), path)
    return path


def test_backfill_command(cfg, data):
    _zs_history(data)
    result = runner.invoke(app, ["backfill", "ZS", "--config", str(cfg)])
    assert result.exit_code == 0, result.stdout
    out = load_frame(data / "backfill" / "zs_backfilled.parquet")
    assert set(out["position"]) == {"SB01", "SB02", "SB03"}  # ZSX26 is SB01 until it expires on 2026-11-13
    assert "wrote" in result.stdout


def test_backfill_command_n_positions_and_paths(cfg, data, tmp_path):
    source = _zs_history(data)
    output = tmp_path / "out.parquet"
    args = [
        "backfill",
        "ZS",
        "--config",
        str(cfg),
        "--n-positions",
        "1",
        "--input",
        str(source),
        "--output",
        str(output),
    ]
    assert runner.invoke(app, args).exit_code == 0
    assert set(load_frame(output)["position"]) == {"SB01"}


def test_backfill_missing_input_exits_1(cfg):
    result = runner.invoke(app, ["backfill", "ZS", "--config", str(cfg)])
    assert result.exit_code == 1
    assert "nothing written" in result.stdout


def test_backfill_non_backfill_root_exits_2(cfg):
    result = runner.invoke(app, ["backfill", "SOY", "--config", str(cfg)])
    assert result.exit_code == 2
    assert "backfill" in result.output


# --- show and instruments ---------------------------------------------------------------------------------------


def test_show_history_latest_and_date(cfg, data):
    _zs_history(data)
    latest = runner.invoke(app, ["show", "ZS", "--config", str(cfg)])
    assert latest.exit_code == 0, latest.stdout
    assert "2026-12-08" in latest.stdout
    assert "USc/bu" in latest.stdout
    assert latest.stdout.index("ZSF27") < latest.stdout.index("ZSH27")
    dated = runner.invoke(app, ["show", "ZS", "--config", str(cfg), "--date", "2026-11-03"])
    assert "2026-11-03" in dated.stdout
    missing = runner.invoke(app, ["show", "ZS", "--config", str(cfg), "--date", "2026-11-01"])
    assert missing.exit_code == 1


def test_show_backfilled(cfg, data):
    _zs_history(data)
    assert runner.invoke(app, ["backfill", "ZS", "--config", str(cfg)]).exit_code == 0
    result = runner.invoke(app, ["show", "ZS", "--config", str(cfg), "--backfilled"])
    assert result.exit_code == 0
    assert "SB01" in result.stdout
    assert "actual" in result.stdout


def test_show_missing_file_exits_1(cfg):
    result = runner.invoke(app, ["show", "ZS", "--config", str(cfg)])
    assert result.exit_code == 1
    assert "no data" in result.stdout


def test_show_bad_date_exits_2(cfg, data):
    _zs_history(data)
    assert runner.invoke(app, ["show", "ZS", "--config", str(cfg), "--date", "x"]).exit_code == 2


def test_instruments_lists_builtins_and_config(cfg):
    result = runner.invoke(app, ["instruments", "--config", str(cfg)])
    assert result.exit_code == 0
    for root in ("ZS", "SJC", "SOY", "KC", "CL", "ZR"):
        assert root in result.stdout
    assert "FHKNQUX" in result.stdout
    assert "yahoo, b3_mirror" in result.stdout


def test_config_only_root_through_cli(monkeypatch, cfg, data):  # Review Focus 1
    rows = [
        (str(d.date()), c, 15.0 + i * 0.1)
        for i, d in enumerate(pd.bdate_range("2026-11-02", "2026-12-08"))
        for c in ("ZRF27", "ZRH27")
    ]
    fake = FakeProvider(hist(rows))
    _use(monkeypatch, fake=fake)
    fetched = runner.invoke(app, ["fetch", "ZR", "--config", str(cfg), "--start", "2026-11-02", "--end", "2026-12-08"])
    assert fetched.exit_code == 0, fetched.output
    assert fake.ranges == [("ZR", dt.date(2026, 11, 2), dt.date(2026, 12, 8))]
    assert (data / "curves" / "zr_curve_history.parquet").exists()
    shown = runner.invoke(app, ["show", "ZR", "--config", str(cfg)])
    assert shown.exit_code == 0, shown.output
    assert "US$/cwt" in shown.stdout
    filled = runner.invoke(app, ["backfill", "ZR", "--config", str(cfg)])
    assert filled.exit_code == 0, filled.output
    out = load_frame(data / "backfill" / "zr_backfilled.parquet")
    assert set(out["position"]) == {"ZR01", "ZR02", "ZR03"}  # ZRX26 is ZR01 until it expires

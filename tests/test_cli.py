"""Tests for the command-line shell (offline: every provider is a fake)."""

from __future__ import annotations

import datetime as dt
import logging
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from commodities_quant import __version__, cli
from commodities_quant.cli import app, main
from commodities_quant.instruments import load_instruments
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
    path.write_text('data_dir = "data"\n[instruments.ZS]\nproviders = ["bloomberg"]\n', encoding="utf-8")  # isolated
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


def test_settings_continuous_and_carry_paths(cfg, data):
    settings = cli._settings(cfg)
    assert settings.continuous_path(" ZS ", 2) == data / "continuous" / "zs_c2.parquet"
    assert settings.carry_path("ZS") == data / "carry" / "zs_carry.parquet"


def test_continuous_command(cfg, data):
    _zs_history(data)
    result = runner.invoke(app, ["continuous", "ZS", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    out = load_frame(data / "continuous" / "zs_c1.parquet")
    assert len(out) == len(pd.bdate_range("2026-11-02", "2026-12-08"))
    assert set(out["contract"]) == {"ZSF27"}  # ZSF27 rolls on 2026-12-24
    assert "ZSF27" in result.stdout
    assert "USc/bu" in result.stdout
    second = runner.invoke(app, ["continuous", "ZS", "--depth", "2", "--config", str(cfg)])
    assert second.exit_code == 0, second.output
    assert set(load_frame(data / "continuous" / "zs_c2.parquet")["contract"]) == {"ZSH27"}


def test_continuous_custom_paths(cfg, data, tmp_path):
    source = _zs_history(data)
    target = tmp_path / "out" / "c.parquet"
    result = runner.invoke(
        app, ["continuous", "ZS", "--config", str(cfg), "--input", str(source), "--output", str(target)]
    )
    assert result.exit_code == 0, result.output
    assert not load_frame(target).empty


def test_carry_command(cfg, data):
    _zs_history(data)
    result = runner.invoke(app, ["carry", "ZS", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    out = load_frame(data / "carry" / "zs_carry.parquet")
    assert set(out["near"]) == {"ZSF27"}
    assert set(out["far"]) == {"ZSH27"}
    assert (out["roll_yield"] == 0).all()  # equal prices in the fixture
    assert "ZSF27/ZSH27" in result.stdout


def test_continuous_missing_input_exits_1(cfg):
    for command in ("continuous", "carry"):
        result = runner.invoke(app, [command, "ZS", "--config", str(cfg)])
        assert result.exit_code == 1, result.output
        assert "no data" in result.stdout


def test_continuous_no_usable_rows_exits_1(cfg, data):
    _zs_history(data)
    for command in ("continuous", "carry"):
        result = runner.invoke(
            app, [command, "ZC", "--config", str(cfg), "--input", str(data / "curves" / "zs_curve_history.parquet")]
        )
        assert result.exit_code == 1, result.output
        assert "nothing written" in result.stdout


def test_depth_zero_exits_2(cfg, data):
    _zs_history(data)
    result = runner.invoke(app, ["continuous", "ZS", "--depth", "0", "--config", str(cfg)])
    assert result.exit_code == 2
    assert "depth" in result.output


@pytest.mark.parametrize(("near", "far"), [("2", "2"), ("0", "1"), ("3", "2")])
def test_carry_bad_near_far_exits_2(cfg, data, near, far):
    _zs_history(data)
    result = runner.invoke(app, ["carry", "ZS", "--near", near, "--far", far, "--config", str(cfg)])
    assert result.exit_code == 2
    assert "near" in result.output


def test_continuous_and_carry_save_failure_exits_1(monkeypatch, cfg, data):
    _zs_history(data)
    monkeypatch.setattr(cli, "save_frame", lambda *a, **k: False)
    for command in ("continuous", "carry"):
        result = runner.invoke(app, [command, "ZS", "--config", str(cfg)])
        assert result.exit_code == 1
        assert "could not save" in result.stdout


def test_config_only_root_continuous_and_carry(monkeypatch, cfg, data):  # Review Focus 1
    days = pd.bdate_range("2026-12-01", "2027-01-12")
    rows = [
        (str(d.date()), c, 15.0 + i * 0.1 + k)
        for i, d in enumerate(days)
        for k, c in enumerate(("ZRF27", "ZRH27", "ZRK27"))
    ]
    _use(monkeypatch, fake=FakeProvider(hist(rows)))
    fetched = runner.invoke(app, ["fetch", "ZR", "--config", str(cfg), "--start", "2026-12-01", "--end", "2027-01-12"])
    assert fetched.exit_code == 0, fetched.output
    cont = runner.invoke(app, ["continuous", "ZR", "--config", str(cfg)])
    assert cont.exit_code == 0, cont.output
    out = load_frame(data / "continuous" / "zr_c1.parquet")
    # no roll in the config: the default (five sessions before expiry 2027-01-14) rolls ZRF27 on 2027-01-07
    assert SPECS["ZR"].roll_date("ZRF27") == dt.date(2027, 1, 7)
    assert out.loc[out["rolled"], "base_date"].dt.date.tolist() == [dt.date(2027, 1, 7)]
    assert out["contract"].iloc[-1] == "ZRH27"
    carry = runner.invoke(app, ["carry", "ZR", "--config", str(cfg)])
    assert carry.exit_code == 0, carry.output
    yields = load_frame(data / "carry" / "zr_carry.parquet")
    assert (yields["near"].iloc[0], yields["far"].iloc[-1]) == ("ZRF27", "ZRK27")
    assert (yields["roll_yield"] < 0).all()  # each deferred contract is 1.0 higher: contango


def test_all_nan_output_exits_1(cfg, data):  # final review: nothing usable
    rows = [(str(d.date()), "ZSF27", 1000.0) for d in pd.bdate_range("2026-11-02", "2026-11-20")]  # no ZSH27 at all
    assert save_history(hist(rows), data / "curves" / "zs_curve_history.parquet")
    result = runner.invoke(app, ["carry", "ZS", "--config", str(cfg)])
    assert result.exit_code == 1, result.output
    assert "nothing written: no usable ZS roll_yield" in result.stdout
    assert not (data / "carry" / "zs_carry.parquet").exists()


# --- M2: spreads and seasonality ------------------------------------------------------------------------------------

CRUSH_DAYS = pd.bdate_range("2027-03-01", "2027-03-12")


def _crush_histories(data: Path) -> None:
    for root, start in (("ZS", 1000.0), ("ZM", 300.0), ("ZL", 40.0)):
        rows = [(str(d.date()), f"{root}K27", start + i) for i, d in enumerate(CRUSH_DAYS)]
        assert save_history(hist(rows), data / "curves" / f"{root.lower()}_curve_history.parquet")


def test_spread_command(monkeypatch, cfg, data):
    monkeypatch.setattr(cli, "_today", lambda: dt.date(2027, 3, 12))
    _crush_histories(data)
    result = runner.invoke(app, ["spread", "crush", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    out = load_frame(data / "spreads" / "crush_c1.parquet")
    assert len(out) == len(CRUSH_DAYS)
    assert set(out["contract_2"]) == {"ZMK27"}
    assert "US$/bu" in result.stdout
    assert "ZSK27/ZMK27/ZLK27" in result.stdout


def test_spreads_lists_builtins_and_config(cfg):
    cfg.write_text(
        cfg.read_text(encoding="utf-8")
        + '\n[spreads.zr_cal]\nunit = "US$/cwt"\nlegs = [{ root = "ZR", qty = 1, unit = "cwt" }, '
        '{ root = "ZR", qty = -1, unit = "cwt", offset = 1 }]\n',
        encoding="utf-8",
    )
    result = runner.invoke(app, ["spreads", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    for text in ("crush", "fob_premium", "zr_cal", "US$/bu", "+44 lb ZM", " HKX"):
        assert text in result.stdout


def test_spread_missing_leg_history_exits_1(cfg, data):
    _crush_histories(data)
    (data / "curves" / "zl_curve_history.parquet").unlink()
    result = runner.invoke(app, ["spread", "crush", "--config", str(cfg)])
    assert result.exit_code == 1
    assert "no data" in result.stdout


def test_spread_unknown_name_and_bad_depth_exit_2(cfg, data):
    _crush_histories(data)
    assert runner.invoke(app, ["spread", "nope", "--config", str(cfg)]).exit_code == 2
    bad = runner.invoke(app, ["spread", "crush", "--depth", "0", "--config", str(cfg)])
    assert bad.exit_code == 2
    assert "depth" in bad.output


def test_seasonal_root_and_spread(cfg, data):
    _zs_history(data)
    by_month = runner.invoke(app, ["seasonal", "ZS", "--config", str(cfg)])
    assert by_month.exit_code == 0, by_month.output
    assert "month" in by_month.stdout
    assert "log returns" in by_month.stdout
    by_week = runner.invoke(app, ["seasonal", "ZS", "--by", "week", "--config", str(cfg)])
    assert by_week.exit_code == 0, by_week.output
    _crush_histories(data)
    spread = runner.invoke(app, ["seasonal", "crush", "--config", str(cfg)])
    assert spread.exit_code == 0, spread.output
    assert "pnl" in spread.stdout
    assert runner.invoke(app, ["seasonal", "ZS", "--by", "quarter", "--config", str(cfg)]).exit_code == 2
    assert runner.invoke(app, ["seasonal", "KC", "--config", str(cfg)]).exit_code == 1


def test_config_only_spread_through_cli(monkeypatch, cfg, data):  # Review Focus 2
    cfg.write_text(
        cfg.read_text(encoding="utf-8")
        + '\n[spreads.zr_cal]\nunit = "US$/cwt"\nlegs = [{ root = "ZR", qty = 1, unit = "cwt" }, '
        '{ root = "ZR", qty = -1, unit = "cwt", offset = 1 }]\n',
        encoding="utf-8",
    )
    rows = [
        (str(d.date()), c, 15.0 + i * 0.1 + k)
        for i, d in enumerate(pd.bdate_range("2026-11-02", "2026-12-08"))
        for k, c in enumerate(("ZRF27", "ZRH27"))
    ]
    _use(monkeypatch, fake=FakeProvider(hist(rows)))
    assert runner.invoke(app, ["fetch", "ZR", "--config", str(cfg), "--start", "2026-11-02"]).exit_code == 0
    result = runner.invoke(app, ["spread", "zr_cal", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    out = load_frame(data / "spreads" / "zr_cal_c1.parquet")
    assert set(out["contract_1"]) == {"ZRF27"}
    assert set(out["contract_2"]) == {"ZRH27"}
    assert out["value"].tolist() == pytest.approx([-1.0] * len(out))
    seasonal = runner.invoke(app, ["seasonal", "zr_cal", "--config", str(cfg)])
    assert seasonal.exit_code == 0, seasonal.output


# --- M3: backtest and sweep -----------------------------------------------------------------------------------------


def _two_roots(data: Path) -> None:
    rng = np.random.default_rng(4)
    days = pd.bdate_range("2026-08-03", "2026-12-08")
    for root, contracts in (("ZS", ("ZSX26", "ZSF27", "ZSH27")), ("ZC", ("ZCZ26", "ZCH27", "ZCK27"))):
        level = 1000 * np.cumprod(1 + rng.normal(0.001, 0.01, len(days)))
        rows = [(str(d.date()), c, float(level[i]) + k) for i, d in enumerate(days) for k, c in enumerate(contracts)]
        assert save_history(hist(rows), data / "curves" / f"{root.lower()}_curve_history.parquet")


def test_backtest_command(cfg, data):
    _two_roots(data)
    args = ["backtest", "momentum", "ZS", "ZC", "--lookback", "10", "--skip", "0", "--vol-window", "10"]
    result = runner.invoke(app, [*args, "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    out = load_frame(data / "backtests" / "momentum.parquet")
    assert list(out.columns)[:4] == ["base_date", "gross", "cost", "net"]
    assert (out["n_assets"] > 0).any()
    assert "sharpe" in result.stdout
    assert "ZS, ZC" in result.stdout


def test_backtest_spread_asset(cfg, data):
    _crush_histories(data)
    args = ["backtest", "momentum", "crush", "--lookback", "3", "--skip", "0", "--vol-window", "3"]
    result = runner.invoke(app, [*args, "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert "crush" in result.stdout


def test_backtest_unknown_signal_and_asset_exit_2(cfg, data):
    _two_roots(data)
    assert runner.invoke(app, ["backtest", "nope", "ZS", "--config", str(cfg)]).exit_code == 2
    assert runner.invoke(app, ["backtest", "momentum", "QQ", "--config", str(cfg)]).exit_code == 2
    bad = runner.invoke(app, ["backtest", "momentum", "ZS", "--lookback", "5", "--skip", "5", "--config", str(cfg)])
    assert bad.exit_code == 2
    assert "skip" in bad.output


def test_backtest_no_data_exit_1(cfg):
    result = runner.invoke(app, ["backtest", "momentum", "ZS", "--config", str(cfg)])
    assert result.exit_code == 1
    assert "no data" in result.stdout


def test_sweep_command(cfg, data):
    _two_roots(data)
    args = ["sweep", "momentum", "ZS", "ZC", "--lookbacks", "5,10", "--skips", "0", "--vol-windows", "5"]
    result = runner.invoke(app, [*args, "--device", "cpu", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    out = load_frame(data / "backtests" / "momentum_sweep.parquet")
    assert out[["lookback", "skip", "vol_window"]].values.tolist() == [[5, 0, 5], [10, 0, 5]]
    assert "sharpe" in result.stdout
    assert runner.invoke(app, ["sweep", "carry", "ZS", "--lookbacks", "5", "--config", str(cfg)]).exit_code == 2
    assert runner.invoke(app, ["sweep", "momentum", "ZS", "--lookbacks", "a,b", "--config", str(cfg)]).exit_code == 2
    none = runner.invoke(app, ["sweep", "momentum", "ZS", "--lookbacks", "5", "--skips", "5", "--config", str(cfg)])
    assert none.exit_code == 2


def test_backtest_and_sweep_reject_zero_values(cfg, data):  # final review, Minor 6 (promoted)
    _two_roots(data)
    zero = runner.invoke(app, ["backtest", "momentum", "ZS", "--lookback", "0", "--config", str(cfg)])
    assert zero.exit_code == 2
    assert "lookback" in zero.output
    depth = runner.invoke(
        app, ["sweep", "momentum", "ZS", "--lookbacks", "5", "--skips", "0", "--depth", "0", "--config", str(cfg)]
    )
    assert depth.exit_code == 2
    assert "depth" in depth.output


# --- M4: iv and risk -------------------------------------------------------------------------------------------------


def _zs_quotes(data: Path, sigma: float = 0.25) -> pd.DataFrame:
    stored = load_frame(data / "curves" / "zs_curve_history.parquet")
    row = stored[(stored["base_date"] == pd.Timestamp("2026-12-08")) & (stored["contract"] == "ZSF27")].iloc[0]
    f = float(row["last_price"])
    expiry = pd.Timestamp("2026-12-24")
    strikes = np.round(f * np.array([0.95, 1.0, 1.05]), 2)
    t = (expiry - pd.Timestamp("2026-12-08")).days / 365
    from commodities_quant.options import black76_price

    rows = []
    for kind in ("C", "P"):
        prices = black76_price(f, strikes, t, sigma, is_call=kind == "C")
        rows += [("2026-12-08", "ZS", "ZSF27", "2026-12-24", k, kind, p) for k, p in zip(strikes, prices, strict=True)]
    return pd.DataFrame(rows, columns=["base_date", "underlying", "contract", "expiry", "strike", "kind", "price"])


def test_iv_command(cfg, data, tmp_path):
    _two_roots(data)
    quotes = tmp_path / "chain.csv"
    _zs_quotes(data).to_csv(quotes, index=False)
    result = runner.invoke(app, ["iv", str(quotes), "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    out = load_frame(data / "options" / "chain_iv.parquet")
    np.testing.assert_allclose(out["iv"], 0.25, atol=1e-9)
    assert "0.2500" in result.stdout
    _zs_quotes(data).drop(columns="price").to_csv(tmp_path / "bad.csv", index=False)
    assert runner.invoke(app, ["iv", str(tmp_path / "bad.csv"), "--config", str(cfg)]).exit_code == 2
    _zs_quotes(data).assign(price=1e9).to_csv(tmp_path / "zero.csv", index=False)  # above F and K: no vol
    assert runner.invoke(app, ["iv", str(tmp_path / "zero.csv"), "--config", str(cfg)]).exit_code == 1


def _portfolio(path: Path) -> Path:
    exp = "2027-02-19"
    pd.DataFrame(
        {"underlying": ["ZS", "ZS", "ZC"], "kind": ["F", "C", "P"], "strike": [np.nan, 1100.0, 950.0],
         "expiry": ["", exp, exp], "quantity": [5000.0, -5000.0, 5000.0], "forward": [1050.0, 1050.0, 1000.0],
         "vol": [np.nan, 0.2, 0.25]}
    ).to_csv(path, index=False)  # fmt: skip
    return path


def test_risk_command(cfg, data, tmp_path):
    _two_roots(data)
    book_file = _portfolio(tmp_path / "book.csv")
    result = runner.invoke(app, ["risk", str(book_file), "--level", "0.95", "--paths", "20000", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    for word in ("historical", "parametric", "monte_carlo", "USD", "2026-12-08"):
        assert word in result.stdout
    one = runner.invoke(app, ["risk", str(book_file), "--method", "parametric", "--config", str(cfg)])
    assert one.exit_code == 0
    assert "historical" not in one.stdout
    default = runner.invoke(app, ["risk", str(book_file), "--method", "historical", "--config", str(cfg)])
    assert default.exit_code == 1  # about 90 dates: fewer than the 100 scenarios 0.99 needs
    assert "needs at least 100" in default.stdout
    assert runner.invoke(app, ["risk", str(book_file), "--level", "1.5", "--config", str(cfg)]).exit_code == 2
    assert runner.invoke(app, ["risk", str(book_file), "--method", "nope", "--config", str(cfg)]).exit_code == 2


def test_risk_missing_history_exit_1(cfg, data, tmp_path):
    book_file = _portfolio(tmp_path / "book.csv")
    result = runner.invoke(app, ["risk", str(book_file), "--config", str(cfg)])
    assert result.exit_code == 1
    assert "ZS" in result.stdout


# --- rich output --------------------------------------------------------------------------------------------------


def test_help_panels():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for panel in ("Data", "Curves and spreads", "Research", "Statistics", "Options and risk", "Server"):
        assert panel in result.stdout
    for command in ("fetch", "backfill", "show", "instruments", "continuous", "carry", "spread", "spreads",
                    "seasonal", "backtest", "sweep", "iv", "price-option", "risk", "serve"):  # fmt: skip
        assert command in result.stdout


def test_no_locals_in_tracebacks():
    assert app.pretty_exceptions_show_locals is False


def test_piped_output_is_plain(cfg, data, tmp_path):
    _two_roots(data)
    book_file = _portfolio(tmp_path / "book.csv")
    calls = [
        ["instruments"],
        ["show", "ZS"],
        ["backtest", "momentum", "ZS", "ZC", "--lookback", "21", "--skip", "5"],
        ["risk", str(book_file), "--level", "0.95", "--paths", "5000"],
    ]
    for args in calls:
        result = runner.invoke(app, [*args, "--config", str(cfg)])
        assert result.exit_code == 0, (args, result.output)
        assert "\x1b" not in result.output, args
        assert "|" in result.stdout, args  # a Markdown table when piped


def test_risk_table_and_notes(cfg, data, tmp_path):
    _two_roots(data)
    book_file = _portfolio(tmp_path / "book.csv")
    result = runner.invoke(app, ["risk", str(book_file), "--config", str(cfg)])  # 0.99 needs 100 dates; ~90 stored
    assert result.exit_code == 0  # parametric and Monte Carlo still give a number
    header = next(line for line in result.stdout.splitlines() if "method" in line)
    assert all(word in header for word in ("VaR", "ES", "scenarios"))
    assert "historical: needs at least 100" in result.stdout  # the note under the table, never inside a cell


# --- relationships (M6) -------------------------------------------------------------------------------------------


def _stats_call(tmp_path: Path, *args: str):
    return runner.invoke(app, [*args, "--config", str(tmp_path / "config.toml")])


def test_leadlag_command(seeded, tmp_path):
    result = _stats_call(tmp_path, "leadlag", "ZS", "ZM", "--max-lag", "5")
    assert result.exit_code == 0, result.output
    for word in ("best lag", "Hayashi-Yoshida", "Granger", "ZS leads"):
        assert word in result.stdout, word


def test_coint_command(seeded, tmp_path):
    result = _stats_call(tmp_path, "coint", "ZS", "ZM", "--bootstrap", "19", "--lags", "1", "--device", "cpu")
    assert result.exit_code == 0, result.output
    for word in ("trace", "rank", "Hedge ratio", "half-life", "Engle-Granger", "Phillips-Ouliaris"):
        assert word in result.stdout, word
    three = _stats_call(tmp_path, "coint", "ZS", "ZM", "crush", "--bootstrap", "0", "--hedge", "ols")
    assert three.exit_code == 0, three.output
    assert "Engle-Granger" not in three.stdout


def test_unitroot_command(seeded, tmp_path):
    result = _stats_call(tmp_path, "unitroot", "ZS", "--on", "returns", "--trend", "ct")
    assert result.exit_code == 0, result.output
    for word in ("verdict", "adf", "kpss", "stationary"):
        assert word in result.stdout, word


@pytest.mark.parametrize(
    "args",
    [
        ("leadlag", "ZS", "ZM", "--max-lag", "0"),
        ("leadlag", "ZS", "ZS"),
        ("leadlag", "ZS", "QQ"),
        ("coint", "ZS"),
        ("coint", "ZS", "ZM", "--det-order", "-1"),
        ("coint", "ZS", "ZM", "--hedge", "nope"),
        ("coint", "ZS", "ZM", "--bootstrap", "10000"),
        ("unitroot", "ZS", "--trend", "n"),
        ("unitroot", "ZS", "--on", "prices"),
        ("unitroot", "QQ"),
        ("coint", "ZS", "ZM", "--device", "bogus"),
        ("leadlag", "ZS", "ZM", "--device", "bogus"),
    ],
)
def test_relationship_bad_options_exit_2(seeded, tmp_path, args):
    result = _stats_call(tmp_path, *args)
    assert result.exit_code == 2, result.output
    assert "Traceback" not in result.output
    assert "No such command" not in result.output


@pytest.mark.parametrize("args", [("leadlag", "ZS", "GC"), ("coint", "ZS", "GC"), ("unitroot", "CL")])
def test_relationship_missing_data_exit_1(seeded, tmp_path, args):
    result = _stats_call(tmp_path, *args)
    assert result.exit_code == 1, result.output
    assert args[-1] in result.output


def test_relationship_missing_extra_exit_2(seeded, tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "arch.unitroot", None)
    result = _stats_call(tmp_path, "unitroot", "ZS")
    assert result.exit_code == 2
    assert "commodities-quant[stats]" in result.output


def test_relationship_piped_output_plain(seeded, tmp_path):
    for args in (("leadlag", "ZS", "ZM"), ("coint", "ZS", "ZM", "--bootstrap", "0"), ("unitroot", "ZM")):
        result = _stats_call(tmp_path, *args)
        assert result.exit_code == 0, (args, result.output)
        assert "\x1b" not in result.output, args
        assert "|" in result.stdout, args


# --- deseasonalization (M7) ---------------------------------------------------------------------------------------


def _store_zc_seasonal(tmp_path: Path) -> None:
    from commodities_quant.config import load_settings
    from commodities_quant.storage import save_history
    from tests.conftest import seasonal_history

    settings = load_settings(tmp_path / "config.toml")
    frame = seasonal_history(settings.spec("ZC"), years=2, premium={3: 0.02, 9: -0.03}, seed=5)
    assert save_history(frame, settings.history_path("ZC"), force=True)


def test_deseason_command(seeded, tmp_path):
    result = _stats_call(tmp_path, "deseason", "ZS", "--method", "harmonic", "--harmonics", "2")
    assert result.exit_code == 1, result.output  # four months stored: the table, then not enough data
    for word in ("month", "seasonal", "kruskal_month", "not enough data"):
        assert word in result.output, word


def test_curve_season_command(seeded, tmp_path):
    _store_zc_seasonal(tmp_path)
    result = _stats_call(tmp_path, "curve-season", "ZC", "--basis", "months")
    assert result.exit_code == 0, result.output
    for word in ("premium", "delivery month", "Mar", "dates used"):
        assert word in result.stdout, word
    fourier = _stats_call(tmp_path, "curve-season", "ZC", "--basis", "fourier", "--harmonics", "1", "--max-tau", "1.5")
    assert fourier.exit_code == 0, fourier.output


@pytest.mark.parametrize(
    "args",
    [
        ("deseason", "ZS", "--method", "x13"),
        ("deseason", "ZS", "--harmonics", "13"),
        ("deseason", "QQ"),
        ("curve-season", "ZC", "--model", "nope"),
        ("curve-season", "ZC", "--basis", "weeks"),
        ("curve-season", "ZC", "--max-tau", "0"),
    ],
)
def test_deseason_bad_options_exit_2(seeded, tmp_path, args):
    result = _stats_call(tmp_path, *args)
    assert result.exit_code == 2, result.output
    assert "Traceback" not in result.output
    assert "No such command" not in result.output


@pytest.mark.parametrize("args", [("deseason", "CL"), ("curve-season", "CL")])
def test_deseason_missing_data_exit_1(seeded, tmp_path, args):
    result = _stats_call(tmp_path, *args)
    assert result.exit_code == 1, result.output
    assert "CL" in result.output


def test_deseason_missing_extra_exit_2(seeded, tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "statsmodels.tsa.seasonal", None)
    result = _stats_call(tmp_path, "deseason", "ZS", "--method", "mstl")
    assert result.exit_code == 2
    assert "commodities-quant[stats]" in result.output


def test_curve_season_all_nan_exit_1(seeded, tmp_path):
    result = _stats_call(tmp_path, "curve-season", "ZS", "--max-tau", "0.1")  # at most one ZS contract that close
    assert result.exit_code == 1, result.output
    assert "premium" in result.stdout


def test_deseason_piped_output_plain(seeded, tmp_path):
    _store_zc_seasonal(tmp_path)
    for args in (("deseason", "ZC"), ("curve-season", "ZC")):
        result = _stats_call(tmp_path, *args)
        assert "\x1b" not in result.output, args
        assert "|" in result.stdout, args

"""Paper accounts: files, commands and the comparison with the backtest."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from commodities_quant import cli, paper_services, services
from commodities_quant.config import Settings, load_settings
from commodities_quant.errors import ConfigError, DataNotFoundError
from commodities_quant.storage import load_history, save_history

ROOTS = ["ZS", "ZC"]
#: Short windows: the synthetic histories have four months.
FAST = {"lookback": 20, "skip": 5, "vol_window": 20}
START = dt.date(2026, 10, 1)


def opened(settings: Settings, name="demo", roots=ROOTS, **options):
    options = {"start": START, "options": FAST, **options}
    return services.paper_init(settings, name, "momentum", roots, **options)


def cut(settings: Settings, root: str, last: str) -> pd.DataFrame:
    """Drop the stored days after ``last``; returns the whole history."""
    path = settings.history_path(root)
    whole = load_history(path)
    assert save_history(whole[whole["base_date"] <= last], path)
    return whole


def test_free_fractional_and_filled_at_the_close_it_is_the_backtest(seeded) -> None:
    opened(
        seeded, fill="close", fractional=True, cost_bps=0.0, slip_bps=0.0, max_gross=1e6, max_product=1e6, max_drawdown=1.0,
        start=dt.date(2026, 8, 3),
    )  # fmt: skip
    services.paper_run(seeded, "demo")
    equity = services.paper_status(seeded, "demo").ledgers["equity"]
    returns = equity["equity"] / equity["equity"].shift(1).fillna(1_000_000.0) - 1.0
    run = services.backtest_run(seeded, "momentum", ROOTS, cost_bps=0.0, **FAST)
    assert run.result is not None
    expected = run.result.frame["net"].to_numpy()
    assert np.abs(expected).sum() > 0.01
    np.testing.assert_allclose(returns.to_numpy(), expected, atol=1e-9)


def test_running_again_adds_nothing(seeded) -> None:
    opened(seeded)
    first = services.paper_run(seeded, "demo")
    before = services.paper_status(seeded, "demo")
    again = services.paper_run(seeded, "demo")
    assert first.days > 40
    assert again.days == 0
    after = services.paper_status(seeded, "demo")
    assert after.account == before.account
    for name, frame in before.ledgers.items():
        pd.testing.assert_frame_equal(frame, after.ledgers[name])


def test_week_by_week_is_the_same_as_at_once(seeded) -> None:
    opened(seeded, "once")
    services.paper_run(seeded, "once")
    opened(seeded, "weekly")
    for day in pd.date_range("2026-10-02", "2026-12-11", freq="7D"):
        services.paper_run(seeded, "weekly", end=day.date())
    a, b = services.paper_status(seeded, "once"), services.paper_status(seeded, "weekly")
    assert a.account.state == b.account.state
    for name, frame in a.ledgers.items():
        assert len(frame)
        pd.testing.assert_frame_equal(frame, b.ledgers[name], check_dtype=False)


def test_the_account_waits_for_the_root_that_lags(seeded) -> None:
    whole = cut(seeded, "ZC", "2026-11-30")
    opened(seeded)
    run = services.paper_run(seeded, "demo")
    assert run.waiting == {"ZC": dt.date(2026, 11, 30)}
    assert run.account.through == dt.date(2026, 11, 30)
    assert save_history(whole, seeded.history_path("ZC"))
    run = services.paper_run(seeded, "demo")
    assert (run.days, run.waiting) == (6, {})


def test_later_data_does_not_change_what_was_done(seeded) -> None:
    whole = {r: cut(seeded, r, "2026-11-16") for r in ROOTS}
    opened(seeded)
    services.paper_run(seeded, "demo")
    before = services.paper_status(seeded, "demo").ledgers
    for root, frame in whole.items():
        later = frame["base_date"] > "2026-11-16"
        frame.loc[later, "last_price"] *= 1.7
        assert save_history(frame, seeded.history_path(root))
    services.paper_run(seeded, "demo")
    opened(seeded, "late")
    services.paper_run(seeded, "late")
    for name in ("demo", "late"):
        after = services.paper_status(seeded, name).ledgers
        for ledger, frame in before.items():
            pd.testing.assert_frame_equal(frame, after[ledger].iloc[: len(frame)], check_dtype=False)


def test_an_account_does_not_follow_the_configuration_file(seeded) -> None:
    assert seeded.source is not None
    opened(seeded, "a")
    opened(seeded, "b")
    services.paper_run(seeded, "a")
    text = seeded.source.read_text(encoding="utf-8")
    seeded.source.write_text(
        text + "[parameters.backtest]\ntarget = 0.5\nflip = true\n[parameters.paper]\nmax_gross = 0.1\n",
        encoding="utf-8",
    )
    changed = load_settings(seeded.source)
    services.paper_run(changed, "b")
    assert services.paper_account(changed, "a").state == services.paper_account(changed, "b").state
    new = opened(changed, "c")
    assert new.rules.max_gross == 0.1
    assert new.parameters["backtest"]["target"] == 0.5


def test_an_interrupted_write_is_repeated(seeded, monkeypatch) -> None:
    opened(seeded)
    services.paper_run(seeded, "demo", end=dt.date(2026, 11, 2))
    before = services.paper_status(seeded, "demo")
    monkeypatch.setattr(paper_services, "_write", lambda *_: False)
    failed = services.paper_run(seeded, "demo")
    assert (failed.saved, failed.days) == (False, 0)
    monkeypatch.undo()
    now = services.paper_status(seeded, "demo")
    assert now.account == before.account
    pd.testing.assert_frame_equal(now.ledgers["equity"], before.ledgers["equity"])
    services.paper_run(seeded, "demo")
    dates = services.paper_status(seeded, "demo").ledgers["equity"]["base_date"]
    assert dates.is_unique
    assert dates.is_monotonic_increasing


def test_a_ledger_that_cannot_be_written_changes_nothing(seeded, monkeypatch) -> None:
    before = opened(seeded)
    monkeypatch.setattr(paper_services, "save_frame", lambda *_: False)
    assert not services.paper_run(seeded, "demo").saved
    assert services.paper_account(seeded, "demo") == before


def test_resume_restarts_the_peak(seeded) -> None:
    opened(seeded, max_drawdown=0.0001)
    services.paper_run(seeded, "demo")
    now = services.paper_account(seeded, "demo")
    assert now.state.halted
    after = services.paper_resume(seeded, "demo")
    assert not after.state.halted
    assert after.state.peak == after.state.equity == now.state.equity
    assert after.resumes == (now.through,)
    assert services.paper_account(seeded, "demo") == after
    with pytest.raises(ConfigError, match="not stopped"):
        services.paper_resume(seeded, "demo")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": "../x"}, "account name"),
        ({"roots": []}, "at least one root"),
        ({"roots": ["crush"]}, "not a product root"),
        ({"roots": ["NOPE"]}, "not a product root"),
        ({"options": {"targt": 1}}, "unknown signal option"),
        ({"options": {"sizing": "guess"}}, "unknown sizing"),
        ({"limit_pct": 0.0}, "limit_pct"),
        ({"fill": "open"}, "fill must be"),
    ],
)
def test_bad_accounts_are_refused_and_not_stored(seeded, kwargs, match) -> None:
    with pytest.raises(ConfigError, match=match):
        opened(seeded, **kwargs)
    assert not list((seeded.data_dir / "paper").glob("*/account.json"))


def test_unknown_signal_existing_name_and_missing_data(seeded) -> None:
    with pytest.raises(ConfigError, match="unknown signal"):
        services.paper_init(seeded, "x", "guess", ROOTS)
    opened(seeded)
    with pytest.raises(ConfigError, match="already exists"):
        opened(seeded)
    with pytest.raises(DataNotFoundError, match="CL"):
        opened(seeded, "x", ["CL"])
    with pytest.raises(DataNotFoundError, match="no paper account"):
        services.paper_run(seeded, "x")


def test_every_shipped_product_has_a_size_and_other_currencies_are_refused(instruments) -> None:
    assert paper_services.multiplier(instruments["ZS"]) == 50.0
    assert paper_services.multiplier(instruments["ZM"]) == 100.0
    assert paper_services.multiplier(instruments["KC"]) == 375.0
    assert paper_services.multiplier(instruments["SJC"]) == 450.0
    assert all(paper_services.multiplier(spec) > 0 for spec in instruments.values())
    with pytest.raises(ConfigError, match="contract_size"):
        paper_services.multiplier(replace(instruments["ZS"], contract_size=0.0))
    with pytest.raises(ConfigError, match="BRL"):
        paper_services.multiplier(replace(instruments["ZS"], unit="R$/bag", currency="BRL"))


def test_a_damaged_account_is_one_clear_error(seeded) -> None:
    opened(seeded)
    path = seeded.data_dir / "paper" / "demo" / "account.json"
    path.write_text(json.dumps({"version": 99}), encoding="utf-8")
    with pytest.raises(ConfigError, match="not a paper account"):
        services.paper_run(seeded, "demo")
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ConfigError, match="not a paper account"):
        services.paper_status(seeded, "demo")


def test_the_products_are_frozen_too(seeded) -> None:
    for name in ("a", "b"):
        opened(seeded, name)
        services.paper_run(seeded, name, end=dt.date(2026, 11, 2))
    assert seeded.source is not None
    text = seeded.source.read_text(encoding="utf-8")
    seeded.source.write_text(
        text + "[instruments.ZS]\ncontract_size = 1000\nroll = { before_expiry = 9 }\n", encoding="utf-8"
    )
    changed = load_settings(seeded.source)
    services.paper_run(seeded, "a")
    services.paper_run(changed, "b")
    assert services.paper_account(seeded, "a").state == services.paper_account(seeded, "b").state


def test_the_automatic_window_of_ml_is_fixed_when_the_account_opens(seeded, monkeypatch) -> None:
    monkeypatch.setattr(paper_services, "fit_window", lambda rows, rule: (rows, ""))
    account = services.paper_init(seeded, "ml", "ml", ROOTS)
    assert account.parameters["ml"] == dict(seeded.parameters["ml"])
    _, panel, _ = services.signal_positions(seeded, "momentum", ROOTS, **FAST)
    assert panel is not None
    assert account.parameters["lookback"]["ml"] == len(panel.pnl)


def test_a_damaged_ledger_is_not_overwritten(seeded) -> None:
    opened(seeded)
    services.paper_run(seeded, "demo", end=dt.date(2026, 11, 2))
    path = seeded.data_dir / "paper" / "demo" / "equity.parquet"
    path.write_bytes(path.read_bytes()[:200])
    damaged = path.read_bytes()
    for call in (services.paper_run, services.paper_status):
        with pytest.raises(ConfigError, match=r"equity\.parquet"):
            call(seeded, "demo")
    assert path.read_bytes() == damaged


def test_options_that_are_none_or_of_another_type(seeded) -> None:
    account = opened(seeded, options={**FAST, "target": None, "lookback": np.int64(20)})
    assert account.parameters["backtest"]["target"] == 0.10
    assert services.paper_account(seeded, "demo") == account
    with pytest.raises(ConfigError, match="vol_window must be"):
        opened(seeded, "x", options={"vol_window": "20"})


def test_a_closed_market_is_not_a_missing_signal(seeded) -> None:
    path = seeded.history_path("ZC")
    whole = load_history(path)
    assert save_history(whole[whole["base_date"] != "2026-11-26"], path)
    opened(seeded)
    assert services.paper_run(seeded, "demo", end=dt.date(2026, 11, 26)).silent == ()


def test_days_without_a_price_are_shown(seeded) -> None:
    path = seeded.history_path("ZS")
    whole = load_history(path)
    assert save_history(whole[(whole["contract"] != "ZSX26") | (whole["base_date"] < "2026-10-26")], path)
    opened(seeded, options={**FAST, "flip": False})
    run = services.paper_run(seeded, "demo")
    assert run.missing > 0
    contracts = services.paper_status(seeded, "demo").ledgers["positions"].query("root == 'ZS'")
    assert contracts["contract"].iloc[-1] != "ZSX26"  # closed at the expiry
    opened(seeded, "shown")
    assert "without a price" in _cli(seeded, "run", "shown").output
    assert "without a price" in _cli(seeded, "status", "shown").output


# --- commands ---------------------------------------------------------------------------------------------------------


def _cli(settings: Settings, *args: str):
    return CliRunner().invoke(cli.app, ["paper", *args, "--config", str(settings.source)])


def test_the_commands_from_open_to_orders(seeded) -> None:
    assert _cli(seeded, "status", "demo").exit_code == 1
    done = _cli(seeded, "init", "demo", "momentum", *ROOTS, "--start", "2026-10-01", "--lookback", "20")
    assert done.exit_code == 2  # skip 21 of the file does not fit a window of 20
    assert seeded.source is not None
    seeded.source.write_text(
        'data_dir = "data"\n[parameters.backtest]\nskip = 5\nvol_window = 20\n[parameters.paper]\ncapital = 250000.0\n',
        encoding="utf-8",
    )
    done = _cli(seeded, "init", "demo", "momentum", *ROOTS, "--start", "2026-10-01", "--lookback", "20")
    assert done.exit_code == 0, done.output
    assert "US$ 250,000" in done.output
    assert "no order waiting" in _cli(seeded, "orders", "demo").output
    ran = _cli(seeded, "run", "demo")
    assert ran.exit_code == 0, ran.output
    assert "day(s) to 2026-12-08" in ran.output
    assert "up to date" in _cli(seeded, "run", "demo").output
    status = _cli(seeded, "status", "demo")
    assert status.exit_code == 0
    assert "Performance" in status.output
    assert "Positions" in status.output
    assert _cli(seeded, "orders", "demo").exit_code == 0
    assert _cli(seeded, "resume", "demo").exit_code == 2


def test_the_stop_is_shown_and_lifted(seeded) -> None:
    opened(seeded, max_drawdown=0.0001)
    assert "stopped" in _cli(seeded, "run", "demo").output
    assert "resumed" in _cli(seeded, "resume", "demo").output


def test_a_signal_without_a_value_is_reported(seeded) -> None:
    opened(seeded, options={**FAST, "lookback": 2000})
    assert services.paper_run(seeded, "demo").silent == tuple(ROOTS)
    opened(seeded, "ok")
    assert services.paper_run(seeded, "ok").silent == ()
    opened(seeded, "shown", options={**FAST, "lookback": 2000})
    assert "no value for ZS, ZC" in _cli(seeded, "run", "shown").output

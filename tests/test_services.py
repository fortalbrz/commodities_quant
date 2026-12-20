"""Orchestration shared by the CLI and the HTTP API."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import DataNotFoundError, services
from commodities_quant.carry import roll_yield
from commodities_quant.continuous import continuous_series
from commodities_quant.seasonality import seasonal_profile
from commodities_quant.spreads import spread_series
from commodities_quant.storage import load_history, save_frame


def test_stored_history_missing_raises(seeded) -> None:
    with pytest.raises(DataNotFoundError, match="CL") as info:
        services.stored_history(seeded, "CL")
    assert str(seeded.data_dir) not in str(info.value)
    assert services.stored_history(seeded, "zs").equals(load_history(seeded.history_path("ZS")))


def test_continuous_and_carry_equal_library(seeded) -> None:
    spec = seeded.spec("ZS")
    hist = load_history(seeded.history_path("ZS"))
    pd.testing.assert_frame_equal(services.continuous(seeded, "ZS"), continuous_series(hist, spec))
    pd.testing.assert_frame_equal(services.carry(seeded, "ZS", near=1, far=2), roll_yield(hist, spec, near=1, far=2))
    pd.testing.assert_frame_equal(services.continuous(seeded, "ZS", frame=hist.head(30)),
                                  continuous_series(hist.head(30), spec))  # fmt: skip


def test_slice_after_compute(seeded) -> None:
    full = services.continuous(seeded, "ZS")
    cut = pd.Timestamp("2026-10-01")
    part = services.continuous(seeded, "ZS", start=cut, end="2026-11-30")
    expected = full[(full["base_date"] >= cut) & (full["base_date"] <= pd.Timestamp("2026-11-30"))]
    pd.testing.assert_frame_equal(part, expected.reset_index(drop=True))
    assert np.isfinite(part["ret"].iloc[0])  # computed on the full history, then sliced
    assert services.continuous(seeded, "ZS", start="2027-01-01").empty


def test_curve_exact_date(seeded) -> None:
    latest = services.curve(seeded, "ZS")
    assert latest.base_date == pd.Timestamp("2026-12-08")
    assert list(latest.rows.columns) == ["contract", "maturity", "last_price"]
    assert len(latest.rows) == 3
    assert (latest.unit, latest.currency) == ("USc/bu", "USD")
    with pytest.raises(DataNotFoundError, match="2026-12-05"):
        services.curve(seeded, "ZS", date="2026-12-05")  # a Saturday: exact match only
    assert services.curve(seeded, "ZS", date="2026-12-04").base_date == pd.Timestamp("2026-12-04")


def test_curve_backfilled(seeded) -> None:
    with pytest.raises(DataNotFoundError, match="backfill"):
        services.curve(seeded, "ZS", backfilled=True)
    frame = pd.DataFrame({"base_date": pd.to_datetime(["2026-12-08"] * 2), "position": ["SB01", "SB02"],
                          "contract": ["ZSF27", "ZSH27"], "maturity": pd.to_datetime(["2027-01-14", "2027-03-12"]),
                          "price": [1000.0, 1010.0], "source": ["actual", "actual"]})  # fmt: skip
    assert save_frame(frame, seeded.backfill_path("ZS"))
    view = services.curve(seeded, "ZS", backfilled=True)
    assert list(view.rows["position"]) == ["SB01", "SB02"]


def test_spread_and_legs(seeded) -> None:
    spec = seeded.spread("crush")
    legs = {r: load_history(seeded.history_path(r)) for r in ("ZS", "ZM", "ZL")}
    pd.testing.assert_frame_equal(services.spread(seeded, "crush"), spread_series(legs, spec, depth=1))
    seeded.history_path("ZL").unlink()
    with pytest.raises(DataNotFoundError, match="ZL"):
        services.spread(seeded, "crush")


def test_seasonal_root_and_spread(seeded) -> None:
    view = services.seasonal(seeded, "ZS", by="month")
    rets = continuous_series(load_history(seeded.history_path("ZS")), seeded.spec("ZS")).set_index("base_date")["ret"]
    expected = seasonal_profile(pd.Series(np.log1p(rets.to_numpy(dtype=float)), index=rets.index), by="month")
    pd.testing.assert_frame_equal(view.profile, expected)
    assert view.unit == "log"
    crush = services.seasonal(seeded, "crush", by="week")
    assert crush.unit == seeded.spread("crush").unit


# --- backtests and sweeps -----------------------------------------------------------------------------------------


def test_backtest_run_equals_library(seeded) -> None:
    from commodities_quant.backtest import backtest
    from commodities_quant.panel import asset_panel
    from commodities_quant.performance import performance
    from commodities_quant.signals import momentum, ts_sign, vol_target

    run = services.backtest_run(seeded, "momentum", ["ZS", "ZC", "crush"], lookback=21, skip=5, vol_window=20)
    frames = {r: continuous_series(load_history(seeded.history_path(r)), seeded.spec(r)) for r in ("ZS", "ZC")}
    legs = {r: load_history(seeded.history_path(r)) for r in ("ZS", "ZM", "ZL")}
    frames["crush"] = spread_series(legs, seeded.spread("crush"))
    panel = asset_panel(frames)
    pos = vol_target(ts_sign(momentum(panel, 21, 5)), panel, target=0.10, window=20)
    expected = backtest(pos, panel, {"ZS": 2e-4, "ZC": 2e-4, "crush": 0.0})
    assert run.result is not None
    pd.testing.assert_frame_equal(run.result.frame, expected.frame)
    assert run.stats == performance(expected)
    assert run.assets == ["ZS", "ZC", "crush"]
    assert run.skipped == {}


def test_backtest_skips_missing(seeded) -> None:
    seeded.history_path("ZC").unlink()
    run = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], lookback=21, skip=5)
    assert run.assets == ["ZS"]
    assert set(run.skipped) == {"ZC"}
    seeded.history_path("ZS").unlink()
    empty = services.backtest_run(seeded, "momentum", ["ZS"], lookback=21, skip=5)
    assert empty.result is None
    assert empty.stats is None
    assert set(empty.skipped) == {"ZS"}


def test_backtest_bad_arguments(seeded) -> None:
    from commodities_quant import ConfigError, ContractError

    with pytest.raises(ContractError, match="QQ"):
        services.backtest_run(seeded, "momentum", ["QQ"])
    with pytest.raises(ConfigError, match="signal"):
        services.backtest_run(seeded, "nope", ["ZS"])
    with pytest.raises(ConfigError, match="depth"):
        services.backtest_run(seeded, "momentum", ["ZS"], depth=0)


def test_sweep_run_equals_momentum_sweep(seeded) -> None:
    from commodities_quant.panel import asset_panel
    from commodities_quant.sweep import momentum_sweep

    run = services.sweep_run(seeded, ["ZS", "ZC"], lookbacks=[21, 42], skips=[0, 5], vol_windows=[20], device="cpu")
    frames = {r: continuous_series(load_history(seeded.history_path(r)), seeded.spec(r)) for r in ("ZS", "ZC")}
    expected = momentum_sweep(asset_panel(frames), [21, 42], [0, 5], [20], costs={"ZS": 2e-4, "ZC": 2e-4},
                              device="cpu")  # fmt: skip
    pd.testing.assert_frame_equal(run.table, expected)
    assert run.assets == ["ZS", "ZC"]


# --- options and risk ---------------------------------------------------------------------------------------------


def _chain(settings, drop_forward: bool = True) -> pd.DataFrame:
    from commodities_quant.options import black76_price

    stored = load_history(settings.history_path("ZS"))
    f = float(stored.loc[(stored["base_date"] == "2026-12-08") & (stored["contract"] == "ZSF27"), "last_price"].iloc[0])
    t = 16 / 365
    rows = []
    for kind in ("C", "P"):
        for strike in (0.95 * f, f, 1.05 * f):
            price = float(black76_price(f, strike, t, 0.25, is_call=kind == "C"))
            rows.append(("2026-12-08", "ZS", "ZSF27", "2026-12-24", strike, kind, price, f))
    frame = pd.DataFrame(rows, columns=["base_date", "underlying", "contract", "expiry", "strike", "kind", "price",
                                        "forward"])  # fmt: skip
    return frame.drop(columns="forward") if drop_forward else frame


def test_quotes_with_vols_fills_forwards(seeded) -> None:
    out = services.quotes_with_vols(seeded, _chain(seeded))
    np.testing.assert_allclose(out["iv"], 0.25, atol=1e-9)
    bad = _chain(seeded).assign(underlying="CL")  # no stored CL history: NaN forwards, no exception
    assert services.quotes_with_vols(seeded, bad)["iv"].isna().all()
    assert services.quotes_with_vols(seeded, _chain(seeded).assign(kind="X")).empty  # every row dropped
    surface = services.surface_from_quotes(seeded, _chain(seeded))
    assert len(surface.expiries) == 1


def _portfolio() -> pd.DataFrame:
    exp = "2027-02-19"
    return pd.DataFrame({"underlying": ["ZS", "ZS", "ZC"], "kind": ["F", "C", "P"], "strike": [np.nan, 1100.0, 950.0],
                         "expiry": [None, exp, exp], "quantity": [5000.0, -5000.0, 5000.0],
                         "forward": [1050.0, 1050.0, 1000.0], "vol": [np.nan, 0.2, 0.25]})  # fmt: skip


def test_risk_run_equals_library(seeded) -> None:
    from commodities_quant.risk import book, historical_var, monte_carlo_var, parametric_var, risk_returns

    run = services.risk_run(seeded, _portfolio(), level=0.95, window=60, paths=5000, device="cpu")
    frames = {r: continuous_series(load_history(seeded.history_path(r)), seeded.spec(r)) for r in ("ZS", "ZC")}
    assert run.as_of == pd.Timestamp("2026-12-08")
    returns = risk_returns(frames, run.as_of, window=60)
    b = book(_portfolio(), run.as_of, {"ZS": "USc/bu", "ZC": "USc/bu"})
    expected = [historical_var(b, returns, 0.95, 1, 60), parametric_var(b, returns, 0.95, 1, 60),
                monte_carlo_var(b, returns, 0.95, 1, 60, n_paths=5000, seed=0, device="cpu")]  # fmt: skip
    assert [(r.method, r.var, r.es) for r in run.results] == [(r.method, r.var, r.es) for r in expected]
    one = services.risk_run(seeded, _portfolio(), methods="parametric", as_of="2026-12-01", window=60)
    assert [r.method for r in one.results] == ["parametric"]
    assert one.as_of == pd.Timestamp("2026-12-01")


def test_risk_run_errors(seeded) -> None:
    from commodities_quant import ConfigError

    with pytest.raises(DataNotFoundError, match="CL"):
        services.risk_run(seeded, _portfolio().assign(underlying=["ZS", "CL", "CL"]))
    calls = (
        lambda: services.risk_run(seeded, _portfolio(), methods="nope"),
        lambda: services.risk_run(seeded, _portfolio(), level=1.0),
        lambda: services.risk_run(seeded, _portfolio(), horizon=0),
        lambda: services.risk_run(seeded, _portfolio(), window=1),
    )
    for call in calls:
        with pytest.raises(ConfigError):
            call()


def test_risk_run_no_common_date(seeded) -> None:
    zc = load_history(seeded.history_path("ZC"))
    from commodities_quant.storage import save_history

    shifted = zc.assign(base_date=zc["base_date"] + pd.Timedelta(days=400))  # no date shared with ZS
    shifted = shifted.assign(maturity=shifted["maturity"] + pd.Timedelta(days=400))
    assert save_history(shifted, seeded.history_path("ZC"))
    run = services.risk_run(seeded, _portfolio().assign(strike=[np.nan, 1100.0, 950.0]))
    assert run.as_of is None
    assert run.book is None
    assert all(np.isnan(r.var) and "every root" in r.note for r in run.results)


def test_quote_underlying_cannot_reach_other_files(seeded, monkeypatch) -> None:
    # security review: an untrusted underlying must never become part of a file path
    opened = []
    real = services.load_history
    monkeypatch.setattr(services, "load_history", lambda path: opened.append(path) or real(path))
    for bad in ("../../outside", "..\\x", "/abs/zs", "Z S"):
        out = services.quotes_with_vols(seeded, _chain(seeded).assign(underlying=bad))
        assert out["iv"].isna().all()
    assert opened == []

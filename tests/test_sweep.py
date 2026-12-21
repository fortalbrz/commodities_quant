"""Momentum sweep: batched on xp, equal to looping the pandas path."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError, gpu_available
from commodities_quant.backtest import backtest
from commodities_quant.panel import asset_panel
from commodities_quant.performance import STAT_FIELDS, performance
from commodities_quant.signals import momentum, ts_sign, vol_target
from commodities_quant.sweep import SWEEP_COLUMNS, momentum_sweep, sweep_returns
from tests.helpers import synthetic_frames

PANEL = asset_panel(synthetic_frames(6, 1500, seed=8, drift=0.0002))
COSTS = dict.fromkeys(PANEL.pnl.columns, 2e-4)
GRID = {"lookbacks": (21, 63), "skips": (0, 5), "vol_windows": (20, 60)}


def reference() -> pd.DataFrame:
    rows = []
    for lb, sk, vw in itertools.product(GRID["lookbacks"], GRID["skips"], GRID["vol_windows"]):
        pos = vol_target(ts_sign(momentum(PANEL, lb, sk)), PANEL, target=0.1, window=vw)
        st = performance(backtest(pos, PANEL, COSTS))
        rows.append({"lookback": lb, "skip": sk, "vol_window": vw, **st.__dict__})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_sweep_matches_pandas_loop(device) -> None:
    if device == "gpu" and not gpu_available():
        pytest.skip("no usable CUDA device")
    got = momentum_sweep(PANEL, **GRID, target=0.1, costs=COSTS, device=device)
    assert list(got.columns) == list(SWEEP_COLUMNS)
    ref = reference()
    assert got[["lookback", "skip", "vol_window", "n_days"]].equals(ref[["lookback", "skip", "vol_window", "n_days"]])
    for col in STAT_FIELDS[1:]:
        np.testing.assert_allclose(got[col], ref[col], rtol=1e-9, atol=1e-12, err_msg=col)


def test_sweep_chunking_invariant() -> None:  # Review Focus 4
    one = momentum_sweep(PANEL, **GRID, costs=COSTS, device="cpu")
    many = momentum_sweep(PANEL, **GRID, costs=COSTS, device="cpu", max_bytes=50_000)
    pd.testing.assert_frame_equal(one, many)


def test_invalid_combinations_skipped(caplog) -> None:
    got = momentum_sweep(PANEL, lookbacks=(5, 21), skips=(5, 10), vol_windows=(20,), device="cpu")
    assert got[["lookback", "skip"]].values.tolist() == [[21, 5], [21, 10]]
    assert "skip" in caplog.text
    none = momentum_sweep(PANEL, lookbacks=(5,), skips=(5,), vol_windows=(20,), device="cpu")
    assert none.empty
    assert list(none.columns) == list(SWEEP_COLUMNS)
    with pytest.raises(ConfigError, match="vol_window"):
        momentum_sweep(PANEL, lookbacks=(21,), vol_windows=(1,), device="cpu")


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_constant_pnl_flat_on_every_device(device) -> None:  # final review, Minor 3 (promoted)
    if device == "gpu" and not gpu_available():
        pytest.skip("no usable CUDA device")
    days = pd.bdate_range("2020-01-01", periods=200)
    flat = asset_panel({"A": pd.DataFrame({"base_date": days, "ret": 0.01, "rolled": False})})
    got = momentum_sweep(flat, lookbacks=(20,), skips=(0,), vol_windows=(20,), device=device)
    assert got["n_days"].tolist() == [0]
    assert np.isnan(got["sharpe"]).all()


# --- sweep_returns: the daily net returns behind the sweep rows ----------------------------------------------------


def test_sweep_returns_matches_sweep_rows() -> None:
    rets = sweep_returns(PANEL, **GRID, target=0.1, costs=COSTS, device="cpu")
    table = momentum_sweep(PANEL, **GRID, target=0.1, costs=COSTS, device="cpu")
    assert rets.shape == (len(PANEL.pnl), len(table))
    values = np.asarray(rets, dtype=float)
    for i in range(len(table)):
        row = table.iloc[i]
        stats = performance(pd.Series(values[:, i], index=rets.index))
        for field in ("sharpe", "ann_return", "max_drawdown", "n_days"):
            assert getattr(stats, field) == pytest.approx(row[field], rel=1e-9, abs=1e-12), (i, field)


def test_sweep_returns_grid_order_and_nan_prefix() -> None:
    rets = sweep_returns(PANEL, **GRID, costs=COSTS, device="cpu")
    table = momentum_sweep(PANEL, **GRID, costs=COSTS, device="cpu")
    assert list(rets.columns.names) == ["lookback", "skip", "vol_window"]
    assert rets.columns.tolist() == [tuple(r) for r in table[["lookback", "skip", "vol_window"]].to_numpy().tolist()]
    assert rets.index.equals(PANEL.pnl.index)
    values = np.asarray(rets, dtype=float)
    keys = table[["lookback", "skip", "vol_window"]].to_numpy().tolist()
    first = [int(np.argmax(np.isfinite(values[:, j]))) for j in range(values.shape[1])]
    long_, short = keys.index([63, 5, 60]), keys.index([21, 0, 20])
    assert first[long_] > first[short]  # a long lookback starts later than a short one
    assert np.isnan(values[: first[long_], long_]).all()
    assert np.isfinite(values[first[long_] :, long_]).all()


def test_sweep_returns_invalid_and_empty() -> None:
    with pytest.raises(ConfigError, match="vol_window"):
        sweep_returns(PANEL, lookbacks=(21,), vol_windows=(1,), device="cpu")
    none = sweep_returns(PANEL, lookbacks=(5,), skips=(5,), vol_windows=(20,), device="cpu")
    assert none.shape[1] == 0

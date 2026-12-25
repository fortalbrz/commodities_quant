"""The gross limit and limit-locked markets together: the executed book never grows past the limit through a lock."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError, services
from commodities_quant.execution import executable_positions, lock_positions
from commodities_quant.panel import asset_panel
from commodities_quant.portfolio import apply_limits

N = 60
DAYS = pd.bdate_range("2024-01-01", periods=N)


def _panel(closed: dict[str, list[int]] | None = None, last: dict[str, int] | None = None):
    rng = np.random.default_rng(1)
    frames: dict[str, pd.DataFrame | None] = {}
    for name in "ABC":
        keep = np.ones(N, dtype=bool)
        keep[(closed or {}).get(name, [])] = False
        keep[(last or {}).get(name, N - 1) + 1 :] = False
        frames[name] = pd.DataFrame({"base_date": DAYS[keep], "ret": rng.normal(0, 0.01, keep.sum())})
    return asset_panel(frames)


def _frame(panel, rows: dict[int, tuple[float, float, float]]) -> pd.DataFrame:
    """Targets that change on the given rows and stay constant in between."""
    out = pd.DataFrame(np.nan, index=panel.pnl.index, columns=list("ABC"))
    for row, values in rows.items():
        out.iloc[row] = values
    return out.ffill()


def _locked(panel, cells: list[tuple[int, str]]) -> pd.DataFrame:
    out = pd.DataFrame(False, index=panel.pnl.index, columns=panel.pnl.columns)
    for row, name in cells:
        out.loc[out.index[row], name] = True
    return out


def test_open_assets_make_room_for_a_locked_one() -> None:
    panel = _panel()
    target = _frame(panel, {0: (1.5, 0.25, 0.25), 10: (0.0, 1.0, -1.0)})  # row 10: leave A, enter B and C
    locked = _locked(panel, [(10, "A")])
    out = executable_positions(target, panel, locked, max_gross=2.0)
    assert out.iloc[10].tolist() == pytest.approx([1.5, 0.25, -0.25])  # 0.5 of room, shared pro rata
    assert out.iloc[11].tolist() == pytest.approx([0.0, 1.0, -1.0])  # unlocked: the targets again
    old = lock_positions(apply_limits(target, panel, max_gross=2.0), locked, panel.traded)
    assert old.iloc[10].abs().sum() == pytest.approx(3.5)  # what limiting before locking did


def test_locked_assets_that_fill_the_limit_close_the_others() -> None:
    panel = _panel()
    target = _frame(panel, {0: (1.0, 0.0, 0.0), 10: (0.2, 0.5, 0.5)})
    wide = executable_positions(target, panel, _locked(panel, [(10, "A")]), max_gross=1.0)
    assert wide.iloc[10].tolist() == pytest.approx([1.0, 0.0, 0.0])
    grown = _frame(panel, {0: (0.6, 0.4, 0.0), 10: (0.0, 1.0, 0.0), 11: (0.0, 0.0, 1.0)})
    out = executable_positions(grown, panel, _locked(panel, [(10, "A"), (11, "A"), (11, "B")]), max_gross=1.0)
    assert out.iloc[10].tolist() == pytest.approx([0.6, 0.4, 0.0])
    assert out.iloc[11].tolist() == pytest.approx([0.6, 0.4, 0.0])
    assert (out.abs().sum(axis=1) <= 1.0 + 1e-12).all()


def test_a_closed_market_counts_and_keeps_its_position() -> None:
    panel = _panel(closed={"B": [10]})
    target = _frame(panel, {0: (1.0, 0.5, 0.5), 10: (0.0, 0.0, 2.0)})
    out = executable_positions(target, panel, _locked(panel, [(10, "A")]), max_gross=2.0)
    assert out.iloc[10].tolist() == pytest.approx([1.0, 0.5, 0.5])


def test_a_delisted_asset_uses_no_room_and_nan_on_an_open_row_is_flat() -> None:
    panel = _panel(last={"A": 9})
    target = _frame(panel, {0: (1.0, 0.5, 0.5), 20: (1.0, 1.0, 1.0)})
    target.iloc[30, 1] = np.nan
    out = executable_positions(target, panel, _locked(panel, [(20, "C"), (30, "C")]), max_gross=2.0)
    assert out.iloc[20, 1:].tolist() == pytest.approx([1.0, 0.5])
    assert out["B"].isna().iloc[30]
    assert out.iloc[30, 2] == pytest.approx(1.0)


def test_locked_on_the_first_row_starts_flat() -> None:
    panel = _panel()
    out = executable_positions(_frame(panel, {0: (1.0, 1.0, 0.0)}), panel, _locked(panel, [(0, "A")]), max_gross=2.0)
    assert out.iloc[0].tolist() == pytest.approx([0.0, 1.0, 0.0])


def test_without_locks_it_equals_apply_limits() -> None:
    panel = _panel()
    rng = np.random.default_rng(3)
    target = pd.DataFrame(rng.normal(0, 1, (N, 3)), index=panel.pnl.index, columns=list("ABC"))
    out = executable_positions(target, panel, _locked(panel, []), max_gross=1.5)
    pd.testing.assert_frame_equal(out, apply_limits(target, panel, max_gross=1.5))


def test_rows_do_not_use_later_rows() -> None:
    panel = _panel()
    rng = np.random.default_rng(4)
    target = pd.DataFrame(rng.normal(0, 1, (N, 3)), index=panel.pnl.index, columns=list("ABC"))
    locked = pd.DataFrame(rng.random((N, 3)) < 0.2, index=panel.pnl.index, columns=list("ABC"))
    full = executable_positions(target, panel, locked, max_gross=1.5)
    changed = target.copy()
    changed.iloc[40:] = 9.0
    pd.testing.assert_frame_equal(executable_positions(changed, panel, locked, max_gross=1.5).iloc[:40], full.iloc[:40])


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
def test_bad_limit(bad: float) -> None:
    panel = _panel()
    with pytest.raises(ConfigError, match="max_gross"):
        executable_positions(_frame(panel, {0: (1.0, 1.0, 1.0)}), panel, _locked(panel, []), max_gross=bad)


def test_the_service_keeps_the_book_inside_the_limit_on_locked_days(seeded, monkeypatch) -> None:
    seen = []
    real = services.backtest
    monkeypatch.setattr(services, "backtest", lambda pos, *a, **k: (seen.append(pos), real(pos, *a, **k))[1])
    args = {"lookback": 42, "vol_window": 20, "target": 0.5}
    run = services.backtest_run(seeded, "momentum", ["ZS", "ZC"], limit_pct=0.01, max_gross=1.0, **args)
    assert run.result is not None
    gross = seen[0].fillna(0.0).abs().sum(axis=1)
    assert gross.max() == pytest.approx(1.0)


def test_a_market_closed_to_the_end_of_the_panel_counts_as_delisted() -> None:
    days = pd.bdate_range("2026-01-05", periods=42)
    flat = [pd.DataFrame({"base_date": days[:n], "ret": 0.0, "rolled": False}) for n in (42, 40)]
    panel = asset_panel({"A": flat[0], "B": flat[1]})
    targets = pd.DataFrame({"A": 2.0, "B": 1.0}, index=days)
    book = executable_positions(targets, panel, pd.DataFrame(False, index=days, columns=["A", "B"]), 1.5)
    assert book.iloc[39].tolist() == [1.0, 0.5]
    assert book.iloc[-1]["A"] == 1.5

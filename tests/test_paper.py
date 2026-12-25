"""The paper engine on small hand-made markets."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from commodities_quant.errors import ConfigError
from commodities_quant.paper import Market, PaperRules, PaperState, Position, simulate

DAYS = pd.bdate_range("2026-03-02", periods=6)
FREE = {"cost_bps": 0.0, "slip_bps": 0.0}


def market(prices, contract="AAH26", multiplier=100.0, held=None, days=DAYS) -> Market:
    table = pd.DataFrame(prices if isinstance(prices, dict) else {contract: prices}, index=days, dtype=float)
    return Market(table, held or [contract] * len(days), multiplier)


def weights(value=0.2, roots=("AA",), days=DAYS) -> pd.DataFrame:
    return pd.DataFrame(dict.fromkeys(roots, value), index=days, dtype=float)


def run(markets, targets, days=DAYS, state=None, locked=None, **rules):
    given: dict[str, Any] = {"capital": 100_000.0, "cost_bps": 0.0, "slip_bps": 0.0, **rules}
    money = PaperRules(**given)
    return simulate(state or PaperState(money.capital, money.capital), days, markets, targets, money, locked)


def test_an_order_is_filled_at_the_next_settlement() -> None:
    book = run({"AA": market([10.0, 11.0, 12.0, 12.0, 12.0, 12.0])}, weights())
    first = book.fills.iloc[0]
    assert (first.decided, first.base_date, first.quantity, first.price) == (DAYS[0], DAYS[1], 20.0, 11.0)
    assert book.equity["pnl"].iloc[:3].tolist() == [0.0, 0.0, 20 * 100 * 1.0]


def test_fill_at_the_close_of_the_deciding_day() -> None:
    book = run({"AA": market([10.0, 11.0, 12.0, 12.0, 12.0, 12.0])}, weights(), fill="close")
    first = book.fills.iloc[0]
    assert (first.decided, first.base_date, first.price) == (DAYS[0], DAYS[0], 10.0)
    assert book.equity["pnl"].iloc[1] == 20 * 100 * 1.0


def test_contracts_are_whole_and_costs_are_charged() -> None:
    book = run({"AA": market([13.0] * 6)}, weights(), cost_bps=2.0, slip_bps=1.0)
    assert book.fills["quantity"].tolist() == [15.0]  # 20,000 / 1,300 = 15.4
    paid = 15 * 1300 * 3e-4
    assert book.fills["cost"].iloc[0] == pytest.approx(paid)
    assert book.state.equity == pytest.approx(100_000 - paid)


def test_one_product_and_the_whole_book_stay_inside_the_limits() -> None:
    markets = {r: market([7.0] * 6, f"{r}H26") for r in ("AA", "BB", "CC")}
    book = run(markets, weights(5.0, tuple(markets)), max_product=0.4, max_gross=1.0)
    last = book.positions[book.positions["base_date"] == DAYS[-1]]
    assert (last["notional"].abs() <= 0.4 * 100_000).all()
    assert last["notional"].abs().sum() <= 100_000
    assert last["notional"].abs().sum() > 97_000  # the limit is used, not undershot by more than a contract each


def test_a_roll_moves_the_position_to_the_next_contract_and_pays_twice() -> None:
    prices = {"AAH26": [10.0] * 6, "AAK26": [11.0] * 6}
    held = ["AAH26"] * 2 + ["AAK26"] * 4
    book = run({"AA": market(prices, held=held)}, weights(0.22), cost_bps=1.0)
    rolled = book.fills[book.fills["base_date"] == DAYS[3]]
    assert dict(zip(rolled["contract"], rolled["quantity"], strict=True)) == {"AAH26": -22.0, "AAK26": 20.0}
    assert (rolled["cost"] > 0).all()
    assert book.equity["pnl"].abs().sum() == 0.0  # a price difference between contracts is not a gain


def test_a_roll_waits_until_both_contracts_have_a_price() -> None:
    prices = {"AAH26": [10.0] * 6, "AAK26": [11.0, 11.0, 11.0, math.nan, 11.0, 11.0]}
    book = run({"AA": market(prices, held=["AAH26"] * 2 + ["AAK26"] * 4)}, weights(0.22))
    assert set(book.positions.loc[book.positions["base_date"] == DAYS[3], "contract"]) == {"AAH26"}
    assert set(book.positions.loc[book.positions["base_date"] == DAYS[4], "contract"]) == {"AAK26"}


def test_after_the_stop_orders_only_reduce_until_resumed() -> None:
    prices = [10.0, 10.0, 4.0, 4.0, 4.0, 4.0]
    book = run({"AA": market(prices)}, weights(0.5), max_product=1.0, max_drawdown=0.2)
    assert book.equity["halted"].tolist() == [False, False, True, True, True, True]
    assert len(book.fills) == 1  # the target would now be larger than the position
    smaller = run({"AA": market([4.0] * 6)}, weights(0.1), state=book.state, max_drawdown=0.2)
    assert smaller.fills["quantity"].tolist() == [-32.0]  # 50 -> 18 contracts
    assert smaller.state.halted
    other = run({"AA": market([4.0] * 6)}, weights(-0.5), state=book.state, max_drawdown=0.2)
    assert other.fills["quantity"].tolist() == [-50.0]  # closed, not turned short


def test_an_order_decided_before_the_stop_does_not_add_risk_after_it() -> None:
    targets = weights(0.5)
    targets.iloc[1] = 1.0
    book = run({"AA": market([10.0, 10.0, 4.0, 4.0, 4.0, 4.0])}, targets, max_product=2.0, max_drawdown=0.2)
    assert len(book.orders) >= 2
    assert book.positions["quantity"].max() == 50.0


def test_a_roll_goes_on_after_the_stop() -> None:
    prices = {"AAH26": [10.0, 10.0, 5.0, 5.0, 5.0, 5.0], "AAK26": [10.0, 10.0, 5.0, 5.0, 5.0, 5.0]}
    held = ["AAH26"] * 3 + ["AAK26"] * 3
    book = run({"AA": market(prices, held=held)}, weights(0.5), max_product=1.0)
    last = book.positions[book.positions["base_date"] == DAYS[-1]]
    assert last[["contract", "quantity"]].to_numpy().tolist() == [["AAK26", 50.0]]
    assert book.state.halted


def test_orders_wait_on_limit_days() -> None:
    locked = pd.DataFrame({"AA": [False, True, True, False, False, False]}, index=DAYS)
    book = run({"AA": market([10.0] * 6)}, weights(), locked=locked)
    assert book.fills[["decided", "base_date"]].iloc[0].tolist() == [DAYS[2], DAYS[3]]  # decided again every day
    assert len(book.fills) == 1


def test_an_order_that_waited_follows_the_newest_signal() -> None:
    locked = pd.DataFrame({"AA": [False, True, False, False, False, False]}, index=DAYS)
    targets = weights()
    targets.iloc[1:] = -0.2
    book = run({"AA": market([10.0] * 6)}, targets, locked=locked)
    assert book.fills[["base_date", "quantity"]].to_numpy().tolist() == [[DAYS[2], -20.0]]


def test_waiting_orders_take_their_room_in_the_gross_limit() -> None:
    roots = ("AA", "BB", "CC", "DD")
    late = {r: market([10.0] * 5, f"{r}H26", days=DAYS.delete(1)) for r in roots[:2]}
    targets = weights(1.0, roots)
    targets.loc[DAYS[0], ["CC", "DD"]] = 0.0
    book = run(
        {**late, **{r: market([10.0] * 6, f"{r}H26") for r in roots[2:]}}, targets, max_product=1.0, max_gross=2.0
    )
    assert (book.equity["gross"] <= 2.0 * book.equity["equity"]).all()
    assert book.equity["gross"].iloc[-1] == 200_000


def test_an_expired_contract_without_prices_is_closed_at_its_last_mark(caplog) -> None:
    prices = {"AAH26": [10.0, 10.0, 12.0, math.nan, math.nan, math.nan], "AAK26": [11.0] * 6}
    paper = replace(market(prices, held=["AAH26"] * 2 + ["AAK26"] * 4), expiry={"AAH26": DAYS[3]})
    book = run({"AA": paper}, weights(0.22))
    closed = book.fills[(book.fills["contract"] == "AAH26") & (book.fills["quantity"] < 0)].iloc[0]
    assert (closed.base_date, closed.price, closed.cost) == (DAYS[4], 12.0, 0.0)
    assert set(book.positions.loc[book.positions["base_date"] == DAYS[4], "contract"]) == {"AAK26"}
    assert "AAH26" in caplog.text


def test_a_position_can_be_closed_at_a_negative_price() -> None:
    targets = weights()
    targets.iloc[2:] = 0.0
    book = run({"AA": market([10.0, 10.0, -1.0, -5.0, -9.0, -9.0])}, targets, max_drawdown=1.0)
    assert book.fills[["base_date", "quantity"]].iloc[-1].tolist() == [DAYS[3], -20.0]
    assert not book.state.positions


def test_after_the_stop_a_forbidden_purchase_takes_no_room() -> None:
    held = PaperState(100_000.0, 200_000.0, True, {("BB", "BBH26"): Position("BBH26", 100.0, 10.0)})
    markets = {r: market([10.0] * 6, f"{r}H26") for r in ("AA", "BB")}
    book = run(markets, weights(1.0, ("AA", "BB")), state=held, max_product=1.0, max_gross=1.0)
    assert book.fills.empty


def test_a_closed_market_keeps_its_position_and_order() -> None:
    open_days = DAYS.delete(1)
    markets = {"AA": market([10.0] * 5, days=open_days), "BB": market([10.0] * 6, "BBH26")}
    book = run(markets, weights(0.2, ("AA", "BB")))
    filled = book.fills.set_index("root")["base_date"]
    assert filled["BB"] == DAYS[1]
    assert filled["AA"] == DAYS[2]
    assert book.equity["n_missing"].sum() == 0


def test_a_missing_price_is_counted_and_marked_later() -> None:
    book = run({"AA": market([10.0, 10.0, math.nan, 12.0, 12.0, 12.0])}, weights())
    assert book.equity["n_missing"].tolist() == [0, 0, 1, 0, 0, 0]
    assert book.equity["pnl"].tolist()[2:4] == [0.0, 20 * 100 * 2.0]


def test_a_negative_price_gives_a_loss_and_no_new_size() -> None:
    book = run({"AA": market([10.0, 10.0, -5.0, -5.0, 10.0, 10.0])}, weights(), max_drawdown=1.0)
    assert book.equity["pnl"].iloc[2] == 20 * 100 * -15.0
    assert book.orders[book.orders["decided"].isin(DAYS[2:4])].empty


def test_an_account_without_equity_closes_its_positions() -> None:
    book = run({"AA": market([10.0, 10.0, 1.0, 1.0, 1.0, 1.0])}, weights(2.0), max_product=2.0, max_drawdown=1.0)
    assert book.state.equity < 0
    assert not book.state.positions
    assert book.state.halted


def test_days_in_pieces_give_the_same_ledgers() -> None:
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2026-01-05", periods=60)
    prices = 10 * np.exp(np.cumsum(rng.normal(0, 0.03, 60)))
    markets = {"AA": market(prices, days=days)}
    targets = pd.DataFrame({"AA": rng.normal(0, 0.5, 60)}, index=days)
    whole = run(markets, targets, days, cost_bps=2.0)
    first = run(markets, targets, days[:23], cost_bps=2.0)
    second = run(markets, targets, days[23:], state=first.state, cost_bps=2.0)
    for name in ("orders", "fills", "positions", "equity"):
        both = pd.concat([getattr(first, name), getattr(second, name)], ignore_index=True)
        pd.testing.assert_frame_equal(both, getattr(whole, name), check_dtype=False)


def test_later_prices_do_not_change_earlier_rows() -> None:
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2026-01-05", periods=40)
    prices = 10 * np.exp(np.cumsum(rng.normal(0, 0.03, 40)))
    targets = pd.DataFrame({"AA": rng.normal(0, 0.5, 40)}, index=days)
    base = run({"AA": market(prices, days=days)}, targets, days)
    changed = prices.copy()
    changed[25:] *= 3
    moved = run({"AA": market(changed, days=days)}, targets, days)
    for name, date in (("orders", "decided"), ("fills", "base_date"), ("equity", "base_date")):
        a, b = getattr(base, name), getattr(moved, name)
        pd.testing.assert_frame_equal(a[a[date] < days[25]], b[b[date] < days[25]])


@pytest.mark.parametrize(
    "bad",
    [
        {"capital": 0.0},
        {"capital": math.nan},
        {"max_gross": 0.0},
        {"max_product": -1.0},
        {"max_drawdown": 0.0},
        {"max_drawdown": 1.5},
        {"fill": "open"},
        {"cost_bps": -1.0},
    ],
)
def test_bad_rules_are_refused(bad) -> None:
    with pytest.raises(ConfigError):
        PaperRules(**bad)


@pytest.mark.parametrize("seed", range(20))
def test_positions_and_orders_together_stay_inside_the_gross_limit(seed) -> None:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-03-02", periods=25)
    roots = [f"R{i}" for i in range(7)]
    markets = {}
    for r in roots:
        table = pd.DataFrame({f"{r}H26": 10.0, f"{r}K26": 10.0}, index=days[rng.random(25) > 0.2])
        table = table.mask(rng.random(table.shape) < 0.05)
        markets[r] = Market(table, [f"{r}H26" if d < days[12] else f"{r}K26" for d in table.index], 100.0)
    locked = pd.DataFrame(rng.random((25, 7)) < 0.1, index=days, columns=roots)
    targets = pd.DataFrame(rng.normal(0, 0.5, (25, 7)), index=days, columns=roots)
    state = PaperState(1e6, 1e6)
    for day in days:
        state = run(markets, targets, [day], state=state, locked=locked).state
        after = {key: p.quantity for key, p in state.positions.items()}
        for o in state.orders:
            after[o.root, o.contract] = after.get((o.root, o.contract), 0.0) + o.quantity
        assert sum(abs(q) for q in after.values()) * 1000.0 <= 2.0 * state.equity

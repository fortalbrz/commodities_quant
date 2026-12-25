"""Paper trading engine: a target signal followed day by day with whole contracts, limits, costs and late fills.

No I/O and no broker. :func:`simulate` takes the state of an account and the days to add, and returns the new state with
the ledgers of those days. One day ``t``:

1. positions are marked at the settlement of ``t``;
2. the drawdown is checked; past the limit the account is *halted*: from then on orders only reduce positions;
3. the orders decided the session before are filled at the settlement of ``t``, with cost and slippage; one that cannot
   be filled (closed market, no price, price limit) waits, and is decided again on the next day with a price;
4. targets are decided from the signal of ``t`` and the equity of ``t``, rounded to contracts and cut to the limits;
5. what separates positions from targets, rolls included, becomes the orders of the next session.

With ``fill="close"`` the orders of step 5 are filled at once at the settlement of ``t``, as
:mod:`commodities_quant.backtest` does.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError

logger = logging.getLogger(__name__)

#: When an order is filled: at the settlement of the next session, or of the day that decided it.
FILLS = ("next", "close")
ORDER_COLUMNS = ("decided", "root", "contract", "quantity")
FILL_COLUMNS = ("base_date", "decided", "root", "contract", "quantity", "price", "cost")
POSITION_COLUMNS = ("base_date", "root", "contract", "quantity", "price", "notional")
EQUITY_COLUMNS = ("base_date", "equity", "pnl", "cost", "traded", "gross", "peak", "drawdown", "halted", "n_missing")


@dataclass(frozen=True)
class PaperRules:
    """Money and limits of an account.

    Attributes:
        capital: Starting equity, US$.
        max_gross: Largest sum of absolute notionals, multiple of equity.
        max_product: Largest absolute notional of one root, fraction of equity.
        max_drawdown: Fall from the peak equity after which no order adds risk (1 = never).
        fill: One of :data:`FILLS`.
        cost_bps: Cost of a trade, basis points of its notional.
        slip_bps: Slippage of a trade, basis points of its notional.
        fractional: Allow fractions of a contract.
    """

    capital: float = 1_000_000.0
    max_gross: float = 2.0
    max_product: float = 0.40
    max_drawdown: float = 0.20
    fill: str = "next"
    cost_bps: float = 2.0
    slip_bps: float = 1.0
    fractional: bool = False

    def __post_init__(self) -> None:
        """Check the rules."""
        if not (math.isfinite(self.capital) and self.capital > 0):
            raise ConfigError(f"capital must be > 0, got {self.capital}")
        if not (self.max_gross > 0 and self.max_product > 0):
            raise ConfigError(f"max_gross and max_product must be > 0, got {self.max_gross}, {self.max_product}")
        if not 0 < self.max_drawdown <= 1:
            raise ConfigError(f"max_drawdown must be in (0, 1], got {self.max_drawdown}")
        if self.fill not in FILLS:
            raise ConfigError(f"fill must be one of {FILLS}, got {self.fill!r}")
        if not all(math.isfinite(v) and v >= 0 for v in (self.cost_bps, self.slip_bps)):
            raise ConfigError(f"cost_bps and slip_bps must be >= 0, got {self.cost_bps}, {self.slip_bps}")


@dataclass(frozen=True)
class Position:
    """Contracts held (negative = short) and the settlement they were last marked at."""

    contract: str
    quantity: float
    mark: float


@dataclass(frozen=True)
class Order:
    """Contracts to buy (negative = sell) and the day that decided it."""

    decided: pd.Timestamp
    root: str
    contract: str
    quantity: float


@dataclass(frozen=True)
class PaperState:
    """An account at the close of a day.

    Attributes:
        equity: Cash plus the result of open positions, US$.
        peak: Highest equity since the start or the last resume.
        halted: Whether the drawdown stop is on.
        positions: Root and contract -> position. A root has two only while a roll waits for a price.
        orders: Orders not filled yet.
    """

    equity: float
    peak: float
    halted: bool = False
    positions: Mapping[tuple[str, str], Position] = field(default_factory=dict)
    orders: tuple[Order, ...] = ()


@dataclass(frozen=True)
class Market:
    """Prices of one root.

    Attributes:
        prices: Date x contract settlements (NaN: none).
        held: Contract to hold after the close of each of those dates.
        multiplier: US$ per contract of one point of price.
        expiry: Contract -> last trading day. A position left in an expired contract without prices is closed at its
            last mark.
    """

    prices: pd.DataFrame
    held: Sequence[str]
    multiplier: float
    expiry: Mapping[str, pd.Timestamp] = field(default_factory=dict)


@dataclass(frozen=True)
class PaperBook:
    """What :func:`simulate` returns: the last state and the ledgers (the ``*_COLUMNS`` of this module)."""

    state: PaperState
    orders: pd.DataFrame
    fills: pd.DataFrame
    positions: pd.DataFrame
    equity: pd.DataFrame


class _Session:
    """One day of the simulation, mutable while the day runs."""

    def __init__(self, state: PaperState, day: pd.Timestamp, markets: Mapping[str, Market], rules: PaperRules) -> None:
        self.day, self.markets, self.rules = day, markets, rules
        self.equity, self.peak, self.halted = state.equity, state.peak, state.halted
        self.positions = dict(state.positions)
        self.orders = list(state.orders)
        self.fills: list[tuple] = []
        self.missing = 0
        self.cost = self.traded = 0.0
        self.quotes = {root: self._quotes(m) for root, m in markets.items()}

    def _quotes(self, market: Market) -> Mapping[str, float] | None:
        """Contract -> settlement of the day; None when the market was closed."""
        if self.day not in market.prices.index:
            return None
        row = market.prices.loc[self.day].to_numpy(dtype=float)
        return {str(c): float(v) for c, v in zip(market.prices.columns, row, strict=True) if math.isfinite(v)}

    def price(self, root: str, contract: str) -> float | None:
        return (self.quotes[root] or {}).get(contract)

    def held(self, root: str) -> str:
        market = self.markets[root]
        return market.held[int(market.prices.index.searchsorted(self.day))]

    def quantity(self, root: str) -> float:
        return sum(p.quantity for (r, _), p in self.positions.items() if r == root)

    def mark(self) -> float:
        pnl = 0.0
        for key, p in self.positions.items():
            price = self.price(*key)
            if price is None:
                self.missing += self.quotes[key[0]] is not None
                continue
            pnl += p.quantity * self.markets[key[0]].multiplier * (price - p.mark)
            self.positions[key] = replace(p, mark=price)
        self.equity += pnl
        self.check_stop()
        return pnl

    def close_expired(self) -> None:
        """Close what is left in expired contracts that have no price any more, at the last mark and without cost."""
        for (root, contract), p in list(self.positions.items()):
            expiry = self.markets[root].expiry.get(contract)
            if expiry is None or expiry >= self.day or self.price(root, contract) is not None:
                continue
            logger.warning(
                "paper: %s expired on %s and has no price since; closed at its mark %g", contract, expiry.date(), p.mark
            )
            del self.positions[root, contract]
            self.orders = [o for o in self.orders if (o.root, o.contract) != (root, contract)]
            self.fills.append((self.day, self.day, root, contract, -p.quantity, p.mark, 0.0))

    def check_stop(self) -> None:
        self.peak = max(self.peak, self.equity)
        if self.equity <= self.peak * (1.0 - self.rules.max_drawdown):
            self.halted = True

    def fill(self, locked: frozenset[str]) -> None:
        """Fill what has a price; the rest waits. The two sides of a roll are filled together or not at all."""
        waiting = []
        orders = self.reducing(self.orders) if self.halted else self.orders
        stuck = {o.root for o in orders if self.price(o.root, o.contract) is None} | locked
        for order in orders:
            price = self.price(order.root, order.contract)
            if price is None or order.root in stuck:
                waiting.append(order)
                continue
            key = (order.root, order.contract)
            notional = abs(order.quantity * price) * self.markets[order.root].multiplier
            cost = notional * (self.rules.cost_bps + self.rules.slip_bps) * 1e-4
            old = self.positions.get(key, Position(order.contract, 0.0, price))
            total = old.quantity + order.quantity
            if abs(total) < 1e-12:
                self.positions.pop(key, None)
            else:
                self.positions[key] = Position(order.contract, total, price)
            self.equity -= cost
            self.cost += cost
            self.traded += notional
            self.fills.append((self.day, order.decided, order.root, order.contract, order.quantity, price, cost))
        self.orders = waiting
        self.check_stop()

    def reducing(self, orders: list[Order]) -> list[Order]:
        """The part of ``orders`` that does not make any root's position larger or opposite."""
        out = []
        for root in dict.fromkeys(o.root for o in orders):
            mine = [o for o in orders if o.root == root]
            now = self.quantity(root)
            after = now + sum(o.quantity for o in mine)
            if now * after >= 0 and abs(after) <= abs(now) + 1e-12:
                out.extend(mine)
                continue
            allowed = 0.0 if now * after < 0 else now
            closing, opening = [], []
            for order in mine:
                held = self.held_quantity(order)
                if order.quantity * held < 0:  # at most to zero
                    size = min(abs(order.quantity), abs(held))
                    closing.append(replace(order, quantity=math.copysign(size, order.quantity)))
                else:
                    opening.append(order)
            opened = allowed - now - sum(o.quantity for o in closing)
            out.extend(closing)
            if opening and abs(opened) > 1e-12:
                out.append(replace(opening[0], quantity=opened))
        return out

    def held_quantity(self, order: Order) -> float:
        p = self.positions.get((order.root, order.contract))
        return p.quantity if p is not None else 0.0

    def last_price(self, root: str, contract: str) -> float:
        """Latest settlement up to today (0 without one)."""
        prices = self.markets[root].prices
        known = prices.loc[: self.day, contract].dropna() if contract in prices else prices.iloc[:0, 0]
        return float(known.iloc[-1]) if len(known) else 0.0

    def taken(self, root: str) -> float:
        """Notional of a root that is not decided today: its position or what its orders make of it, the larger."""
        now = {c: p.quantity for (r, c), p in self.positions.items() if r == root}
        then = dict(now)
        for o in self.orders:
            if o.root == root:
                then[o.contract] = then.get(o.contract, 0.0) + o.quantity
        price = {c: abs(self.last_price(root, c)) * self.markets[root].multiplier for c in then}
        return max(sum(abs(q) * price[c] for c, q in side.items()) for side in (now, then))

    def decide(self, weights: Mapping[str, float]) -> None:
        """New orders for every root that can be sized today; the waiting orders of the others stay."""
        sizes: dict[str, float] = {}
        value: dict[str, float] = {}
        for root in self.markets:
            price = self.price(root, self.held(root)) if self.quotes[root] is not None else None
            weight = weights.get(root, math.nan)
            flat = self.equity <= 0 or not math.isfinite(weight) or weight == 0
            if price is None or (price <= 0 and not flat):
                continue  # no size can be computed: the position stays as it is
            value[root] = abs(price) * self.markets[root].multiplier
            raw = 0.0 if flat else weight * self.equity / value[root]
            size = raw if self.rules.fractional else float(np.round(raw))
            sizes[root] = _smaller(size, self.quantity(root)) if self.halted else size
        sizes = self.limited(sizes, value, sum(self.taken(r) for r in self.markets if r not in sizes))
        fresh = [order for root, size in sizes.items() for order in self.way(root, size)]
        self.orders = [o for o in self.orders if o.root not in sizes] + fresh

    def limited(self, sizes: dict[str, float], value: dict[str, float], fixed: float) -> dict[str, float]:
        """Sizes cut to the product limit and then, together, to what the gross limit leaves."""
        equity = max(self.equity, 0.0)
        whole = (lambda q: q) if self.rules.fractional else math.trunc
        cap = {r: self.rules.max_product * equity / value[r] if q else 0.0 for r, q in sizes.items()}
        out = {r: float(whole(max(-cap[r], min(cap[r], q)))) for r, q in sizes.items()}
        gross = sum(abs(q) * value[r] for r, q in out.items())
        room = max(self.rules.max_gross * equity - fixed, 0.0)
        if gross > room:
            out = {r: float(whole(q * room / gross)) for r, q in out.items()}
        return out

    def way(self, root: str, target: float) -> list[Order]:
        """Orders from the root's positions to ``target`` contracts of the contract to hold."""
        contract = self.held(root)
        out = []
        for (r, c), p in self.positions.items():
            if r == root and c != contract:
                out.append(Order(self.day, root, c, -p.quantity))
        now = self.positions.get((root, contract))
        change = target - (now.quantity if now is not None else 0.0)
        if abs(change) > 1e-12:
            out.append(Order(self.day, root, contract, change))
        return out


def _smaller(size: float, now: float) -> float:
    """``size`` when it is between zero and ``now``; otherwise the nearest of the two."""
    return max(0.0, min(size, now)) if now >= 0 else min(0.0, max(size, now))


def simulate(
    state: PaperState,
    days: Sequence[dt.date] | pd.DatetimeIndex,
    markets: Mapping[str, Market],
    targets: pd.DataFrame,
    rules: PaperRules,
    locked: pd.DataFrame | None = None,
) -> PaperBook:
    """Advance an account over ``days``.

    Args:
        state: The account before the first day.
        days: Dates in order, none simulated before.
        markets: Root -> prices.
        targets: Date x root target weights decided at each close (notional as a fraction of equity; NaN = flat).
        rules: Money and limits. They hold for what is decided; prices, and a sale that has to wait while a purchase is
            filled, can take the book past them until the next decision.
        locked: Date x root, True on days when a daily price limit stops trading: orders wait.

    Returns:
        The state after the last day and the ledgers of these days.
    """
    orders: list[tuple] = []
    fills: list[tuple] = []
    positions: list[tuple] = []
    equity: list[tuple] = []
    names = [str(c) for c in targets.columns]
    for day in pd.DatetimeIndex(list(days)):
        s = _Session(state, day, markets, rules)
        shut: frozenset[str] = frozenset()
        if locked is not None:
            shut = frozenset(str(c) for c in locked.columns if bool(locked.at[day, c]))
        known = day in targets.index
        weights = (
            {r: float(v) for r, v in zip(names, targets.loc[day].to_numpy(dtype=float), strict=True)} if known else {}
        )
        pnl = s.mark()
        s.close_expired()
        if rules.fill == "next":
            s.fill(shut)
        s.decide(weights)
        orders.extend((o.decided, o.root, o.contract, o.quantity) for o in s.orders if o.decided == day)
        if rules.fill == "close":
            s.fill(shut)
        rows = [
            (day, r, c, p.quantity, p.mark, p.quantity * p.mark * markets[r].multiplier)
            for (r, c), p in sorted(s.positions.items())
        ]
        gross = sum(abs(row[-1]) for row in rows)
        fall = 1.0 - s.equity / s.peak
        fills.extend(s.fills)
        positions.extend(rows)
        equity.append((day, s.equity, pnl, s.cost, s.traded, gross, s.peak, fall, s.halted, s.missing))
        state = PaperState(s.equity, s.peak, s.halted, s.positions, tuple(s.orders))
    return PaperBook(
        state,
        pd.DataFrame(orders, columns=list(ORDER_COLUMNS)),
        pd.DataFrame(fills, columns=list(FILL_COLUMNS)),
        pd.DataFrame(positions, columns=list(POSITION_COLUMNS)),
        pd.DataFrame(equity, columns=list(EQUITY_COLUMNS)),
    )

"""Paper accounts on disk: open one on a backtest signal, bring it up to the stored data, read it, resume it.

An account is a folder ``<data_dir>/paper/<account>/``: ``account.json`` (what was frozen at the start and the state
after the last day) and one parquet file per ledger. ``account.json`` is written last; ledger rows after its date are
the rest of an interrupted write and are ignored.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from commodities_quant.backtest import BacktestResult
from commodities_quant.continuous import actual_prices
from commodities_quant.contracts import ExpiryRule, RollRule
from commodities_quant.errors import ConfigError, ContractError, DataNotFoundError
from commodities_quant.execution import limit_locked
from commodities_quant.model_services import WindowRule, fit_window
from commodities_quant.paper import (
    EQUITY_COLUMNS,
    FILL_COLUMNS,
    ORDER_COLUMNS,
    POSITION_COLUMNS,
    Market,
    Order,
    PaperRules,
    PaperState,
    Position,
    simulate,
)
from commodities_quant.parameters import checked, configured
from commodities_quant.performance import PerformanceStats, performance
from commodities_quant.rolls import held_contracts
from commodities_quant.storage import load_frame, load_history, save_frame
from commodities_quant.units import parse_price_unit

if TYPE_CHECKING:
    from commodities_quant.config import Settings
    from commodities_quant.contracts import ContractSpec
    from commodities_quant.panel import AssetPanel

logger = logging.getLogger(__name__)

#: Sections of the parameters an account freezes; of ``backtest`` only :data:`SIGNAL_KEYS`.
FROZEN = ("backtest", "lookback", "trend", "ml", "model_window", "public_data")
#: Parameters of a backtest that make the signal. Its limits, costs and rolls are the account's own.
SIGNAL_KEYS = ("skip", "target", "vol_window", "by", "min_years", "depth", "sizing", "cov_window", "buffer", "flip")
#: Facts of a product that decide sizes, rolls and signals: frozen as well.
PRODUCT_KEYS = ("unit", "currency", "contract_size", "calendar", "months", "expiry_rule", "roll", "roll_months", "cftc",
                "inventory")  # fmt: skip
#: Ledger -> its columns; the first one is the date of the row.
LEDGERS = {"orders": ORDER_COLUMNS, "fills": FILL_COLUMNS, "positions": POSITION_COLUMNS, "equity": EQUITY_COLUMNS}
_VERSION = 1


@dataclass(frozen=True)
class PaperAccount:
    """An account as stored.

    Attributes:
        name: Its name.
        signal: Backtest signal followed.
        roots: Roots traded.
        rules: Money and limits.
        limit_pct: Daily price limit as a return (None: not simulated).
        parameters: The :data:`FROZEN` sections as they were at the start.
        products: Root -> its :data:`PRODUCT_KEYS` as they were at the start.
        created: Day it was opened.
        start: First day it may decide.
        state: After the last day.
        through: Last day simulated (None: none yet).
        resumes: Days on which the drawdown stop was lifted.
    """

    name: str
    signal: str
    roots: tuple[str, ...]
    rules: PaperRules
    limit_pct: float | None
    parameters: Mapping[str, Mapping[str, Any]]
    products: Mapping[str, Mapping[str, Any]]
    created: dt.date
    start: dt.date
    state: PaperState
    through: dt.date | None = None
    resumes: tuple[dt.date, ...] = ()


@dataclass(frozen=True)
class PaperRun:
    """Outcome of :func:`paper_run`.

    Attributes:
        account: After the run.
        days: Sessions added.
        fills: Orders filled in them.
        waiting: Root -> its last stored day, for the roots that hold the others back.
        saved: False when a file could not be written; the stored account is then unchanged.
        silent: Roots that traded on the last day without a value of the signal, so their target is zero.
        missing: Positions times days without a price in the sessions added; they are marked when a price comes.
    """

    account: PaperAccount
    days: int
    fills: pd.DataFrame
    waiting: Mapping[str, dt.date] = field(default_factory=dict)
    saved: bool = True
    silent: tuple[str, ...] = ()
    missing: int = 0


@dataclass(frozen=True)
class PaperStatus:
    """What :func:`paper_status` reads.

    Attributes:
        account: The account.
        ledgers: Ledger name -> frame, see :data:`LEDGERS`.
        stats: Performance of the daily equity returns (None before the first day).
    """

    account: PaperAccount
    ledgers: Mapping[str, pd.DataFrame]
    stats: PerformanceStats | None


def multiplier(spec: ContractSpec) -> float:
    """US$ per contract of one point of price.

    Args:
        spec: The product.

    Returns:
        ``contract_size`` times the value of a point (``ConfigError`` without a size, or for another currency).
    """
    unit = parse_price_unit(spec.unit)
    if unit.currency != "USD":
        raise ConfigError(f"{spec.root} is priced in {unit.currency}; paper accounts are in USD and have no FX series")
    if not spec.contract_size:
        raise ConfigError(f"{spec.root} has no contract_size (set it in [instruments.{spec.root}] of config.toml)")
    return spec.contract_size * unit.scale


def _folder(settings: Settings, account: str) -> Path:
    name = account.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name):
        raise ConfigError(f"an account name has letters, digits, - and _, got {account!r}")
    return settings.data_dir / "paper" / name


def _product(spec: ContractSpec) -> dict[str, Any]:
    """The frozen facts of a product, as JSON gives them back."""
    given = {key: getattr(spec, key) for key in PRODUCT_KEYS}
    given |= {"expiry_rule": asdict(spec.expiry_rule), "roll": asdict(spec.roll)}
    return json.loads(json.dumps(given))


def _frozen_settings(settings: Settings, account: PaperAccount) -> Settings:
    """The configuration as it was when the account was opened, on today's data."""
    specs = dict(settings.instruments)
    for root, facts in account.products.items():
        given = dict(facts)
        roll = dict(given["roll"])
        roll["rule"] = ExpiryRule(**roll["rule"]) if roll["rule"] else None
        given |= {"expiry_rule": ExpiryRule(**given["expiry_rule"]), "roll": RollRule(**roll)}
        given |= {key: tuple(given[key]) for key in ("months", "roll_months")}
        specs[root] = replace(settings.spec(root), **given)
    others = {k: v for k, v in account.parameters.items() if k != "backtest"}
    return replace(settings, instruments=specs, parameters={**settings.parameters, **others})


def _to_json(account: PaperAccount) -> str:
    state = account.state
    body = {
        "version": _VERSION,
        "account": account.name,
        "signal": account.signal,
        "roots": list(account.roots),
        "rules": asdict(account.rules),
        "limit_pct": account.limit_pct,
        "parameters": {k: dict(v) for k, v in account.parameters.items()},
        "products": {k: dict(v) for k, v in account.products.items()},
        "created": account.created.isoformat(),
        "start": account.start.isoformat(),
        "through": account.through.isoformat() if account.through else None,
        "resumes": [d.isoformat() for d in account.resumes],
        "state": {
            "equity": state.equity,
            "peak": state.peak,
            "halted": state.halted,
            "positions": [[r, p.contract, p.quantity, p.mark] for (r, _), p in state.positions.items()],
            "orders": [[o.decided.date().isoformat(), o.root, o.contract, o.quantity] for o in state.orders],
        },
    }
    return json.dumps(body, indent=2)


def _from_json(text: str) -> PaperAccount:
    body = json.loads(text)
    if body["version"] != _VERSION:
        raise ValueError(f"version {body['version']}")
    state = body["state"]
    return PaperAccount(
        name=body["account"],
        signal=body["signal"],
        roots=tuple(body["roots"]),
        rules=PaperRules(**body["rules"]),
        limit_pct=body["limit_pct"],
        parameters=body["parameters"],
        products=body["products"],
        created=dt.date.fromisoformat(body["created"]),
        start=dt.date.fromisoformat(body["start"]),
        through=dt.date.fromisoformat(body["through"]) if body["through"] else None,
        resumes=tuple(dt.date.fromisoformat(d) for d in body["resumes"]),
        state=PaperState(
            state["equity"],
            state["peak"],
            state["halted"],
            {(r, c): Position(c, q, m) for r, c, q, m in state["positions"]},
            tuple(Order(pd.Timestamp(d), r, c, q) for d, r, c, q in state["orders"]),
        ),
    )


def _write(folder: Path, account: PaperAccount) -> bool:
    target = folder / "account.json"
    tmp = target.with_name("account.json.tmp")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        tmp.write_text(_to_json(account), encoding="utf-8")
        tmp.replace(target)
    except OSError as exc:
        logger.warning("paper: could not write %s: %s", target, exc)
        return False
    return True


def paper_account(settings: Settings, account: str) -> PaperAccount:
    """Read an account.

    Args:
        settings: Configuration.
        account: Its name.

    Returns:
        The account.

    Raises:
        DataNotFoundError: When it does not exist.
        ConfigError: When its file cannot be read.
    """
    path = _folder(settings, account) / "account.json"
    if not path.is_file():
        raise DataNotFoundError(f"no paper account {account!r} in {path.parents[1]} (open it with `paper init`)")
    try:
        return _from_json(path.read_text(encoding="utf-8"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"{path} is not a paper account: {exc!r}") from None


@configured("paper")
def paper_init(
    settings: Settings,
    account: str,
    signal: str,
    roots: Sequence[str],
    start: dt.date | None = None,
    options: Mapping[str, Any] | None = None,
    capital: float = 1_000_000.0,
    max_gross: float = 2.0,
    max_product: float = 0.40,
    max_drawdown: float = 0.20,
    fill: str = "next",
    cost_bps: float = 2.0,
    slip_bps: float = 1.0,
    fractional: bool = False,
    limit_pct: float | None = None,
    today: dt.date | None = None,
) -> PaperAccount:
    """Open an account on a backtest signal and freeze everything it depends on, the facts of the products included.

    An automatic training window (signal ``ml``) becomes the number of rows it has today.

    Args:
        settings: Configuration; the sections :data:`FROZEN` of its parameters are copied into the account.
        account: New name: letters, digits, ``-`` and ``_``.
        signal: One of the backtest signals.
        roots: Roots to trade (no spreads); each needs stored prices, a ``contract_size`` and a price in USD.
        start: First day that may decide (default: the last stored day). An earlier day replays the past.
        options: Values that replace the :data:`SIGNAL_KEYS` of ``[parameters.backtest]``, and ``lookback`` for the
            signal's window.
        capital: Starting equity, US$.
        max_gross: Largest sum of absolute notionals, multiple of equity.
        max_product: Largest absolute notional of one root, fraction of equity.
        max_drawdown: Fall from the peak after which no order adds risk.
        fill: ``next`` (settlement of the next session) or ``close`` (of the deciding day, as in a backtest).
        cost_bps: Cost, basis points of the notional traded.
        slip_bps: Slippage, basis points of the notional traded.
        fractional: Allow fractions of a contract.
        limit_pct: Daily price limit as a return; on such a day orders wait (None: not simulated).
        today: Current date (default: the system's).

    Returns:
        The account, stored and with no day simulated.

    Raises:
        ConfigError: On an existing name, a spread, an unknown signal or option, a root that cannot be traded or a bad
            rule. A root without stored prices is a ``DataNotFoundError``.
    """
    from commodities_quant.services import SIGNALS

    folder = _folder(settings, account)
    if (folder / "account.json").exists():
        raise ConfigError(f"paper account {folder.name!r} already exists in {folder.parent}")
    name = signal.strip().lower()
    if name not in SIGNALS:
        raise ConfigError(f"unknown signal {signal!r}; expected one of {', '.join(SIGNALS)}")
    if limit_pct is not None and not limit_pct > 0:
        raise ConfigError(f"limit_pct must be > 0, got {limit_pct}")
    rules = PaperRules(capital, max_gross, max_product, max_drawdown, fill, cost_bps, slip_bps, fractional)
    frozen = {k: dict(settings.parameters[k]) for k in FROZEN}
    frozen["backtest"] = {k: frozen["backtest"][k] for k in SIGNAL_KEYS}
    for key, given in (options or {}).items():
        if key != "lookback" and key not in frozen["backtest"]:
            raise ConfigError(f"unknown signal option {key!r}; expected lookback, {', '.join(SIGNAL_KEYS)}")
        if given is None:
            continue
        section, inner = ("lookback", name) if key == "lookback" else ("backtest", key)
        value = given.item() if isinstance(given, np.generic) else given
        frozen[section][inner] = checked(value, frozen[section][inner], key)
    names = []
    for root in roots:
        try:
            spec = settings.spec(root)
        except ContractError:
            raise ConfigError(f"{root!r} is not a product root (paper accounts trade roots, not spreads)") from None
        multiplier(spec)
        names.append(spec.root)
    if not names:
        raise ConfigError("a paper account needs at least one root")
    last = min(_last_days(settings, names).values())
    opened = PaperAccount(
        name=folder.name,
        signal=name,
        roots=tuple(dict.fromkeys(names)),
        rules=rules,
        limit_pct=limit_pct,
        parameters=frozen,
        products={root: _product(settings.spec(root)) for root in names},
        created=today or dt.date.today(),
        start=start or last,
        state=PaperState(capital, capital),
    )
    _, panel = _targets(settings, opened)  # a signal that cannot be computed is refused now, not on the first run
    if name == "ml" and not frozen["lookback"]["ml"]:
        frozen["lookback"]["ml"] = fit_window(len(panel.pnl), WindowRule(**frozen["model_window"]))[0]
    if not _write(folder, opened):
        raise ConfigError(f"could not write the account in {folder}")
    return opened


def _last_days(settings: Settings, roots: Sequence[str]) -> dict[str, dt.date]:
    out = {}
    for root in roots:
        history = load_history(settings.history_path(root))
        if history.empty:
            raise DataNotFoundError(f"no stored history for {root} (run `fetch {root}`)")
        out[root] = history["base_date"].max().date()
    return out


def _targets(settings: Settings, account: PaperAccount) -> tuple[pd.DataFrame, AssetPanel]:
    """The signal with the frozen parameters, whatever the configuration says today."""
    from commodities_quant.services import signal_positions

    own = _frozen_settings(settings, account)
    positions, panel, _ = signal_positions(own, account.signal, list(account.roots), **account.parameters["backtest"])
    if positions is None or panel is None:
        raise DataNotFoundError(
            f"no prices for {', '.join(account.roots)} at depth {account.parameters['backtest']['depth']}"
        )
    return positions, panel


def _markets(settings: Settings, account: PaperAccount) -> dict[str, Market]:
    out = {}
    depth = account.parameters["backtest"]["depth"]
    own = _frozen_settings(settings, account)
    for root in account.roots:
        spec = own.spec(root)
        prices = actual_prices(load_history(settings.history_path(root)), spec)
        table = prices.pivot(index="base_date", columns="contract", values="price").sort_index()
        held = held_contracts(spec, [d.date() for d in table.index], depth)
        expiry = {str(c): pd.Timestamp(spec.maturity(str(c))) for c in table.columns}
        out[root] = Market(table, held, multiplier(spec), expiry)
    return out


def paper_run(settings: Settings, account: str, end: dt.date | None = None) -> PaperRun:
    """Simulate the stored sessions the account has not seen, in order. Running again adds nothing.

    Args:
        settings: Configuration.
        account: Its name.
        end: Last day (default: the last day that every root has).

    Returns:
        The run (``DataNotFoundError`` when the account or the prices of a root do not exist, ``ConfigError`` when a
        file of the account is damaged).
    """
    now = paper_account(settings, account)
    folder = _folder(settings, account)
    last = _last_days(settings, now.roots)
    common = min(last.values())
    waiting = {r: d for r, d in last.items() if d == common and common < max(last.values())}
    until = min(common, end) if end is not None else common
    targets, panel = _targets(settings, now)
    index = panel.pnl.index
    new = index[(index >= pd.Timestamp(now.start)) & (index <= pd.Timestamp(until))]
    if now.through is not None:
        new = new[new > pd.Timestamp(now.through)]
    if new.empty:
        return PaperRun(now, 0, pd.DataFrame(columns=list(FILL_COLUMNS)), waiting)
    old = {name: _ledger(folder, name, now.through) for name in LEDGERS}
    locked = limit_locked(panel, now.limit_pct) if now.limit_pct is not None else None
    book = simulate(now.state, pd.DatetimeIndex(new), _markets(settings, now), targets, now.rules, locked)
    after = replace(now, state=book.state, through=new[-1].date())
    fresh = {"orders": book.orders, "fills": book.fills, "positions": book.positions, "equity": book.equity}
    for name, frame in fresh.items():
        parts = [part for part in (old[name], frame) if len(part)]
        both = pd.concat(parts, ignore_index=True) if parts else frame
        if not save_frame(both, folder / f"{name}.parquet"):
            return PaperRun(now, 0, book.fills.iloc[:0], waiting, saved=False)
    saved = _write(folder, after)
    values = targets.reindex(columns=list(now.roots)).loc[new[-1]].to_numpy(dtype=float)
    traded = panel.traded.reindex(columns=list(now.roots)).loc[new[-1]].to_numpy(dtype=bool)
    silent = tuple(r for r, v, t in zip(now.roots, values, traded, strict=True) if t and not math.isfinite(v))
    missing = int(book.equity["n_missing"].sum())
    return PaperRun(after if saved else now, len(new) if saved else 0, book.fills, waiting, saved, silent, missing)


def _ledger(folder: Path, name: str, through: dt.date | None) -> pd.DataFrame:
    columns = list(LEDGERS[name])
    path = folder / f"{name}.parquet"
    if through is None:
        return pd.DataFrame(columns=columns)
    frame = load_frame(path)
    if list(frame.columns) != columns:
        raise ConfigError(f"{path} is missing or damaged; restore it from a copy, or open a new account")
    if frame.empty:
        return frame
    return frame[frame[columns[0]] <= pd.Timestamp(through)].reset_index(drop=True)


def paper_status(settings: Settings, account: str) -> PaperStatus:
    """An account with its ledgers and performance.

    Args:
        settings: Configuration.
        account: Its name.

    Returns:
        The status (``DataNotFoundError`` when the account does not exist).
    """
    now = paper_account(settings, account)
    folder = _folder(settings, account)
    ledgers = {name: _ledger(folder, name, now.through) for name in LEDGERS}
    equity = ledgers["equity"]
    if equity.empty:
        return PaperStatus(now, ledgers, None)
    before = equity["equity"].shift(1).fillna(now.rules.capital).astype(float)
    frame = pd.DataFrame({
        "base_date": equity["base_date"],
        "gross": equity["pnl"] / before,
        "cost": equity["cost"] / before,
        "net": equity["equity"] / before - 1.0,
        "turnover": equity["traded"] / before,
        "n_assets": (equity["gross"] > 0).astype(int),
        "n_missing": equity["n_missing"],
    })  # fmt: skip
    return PaperStatus(now, ledgers, performance(BacktestResult(frame, pd.DataFrame(index=equity["base_date"]))))


def paper_resume(settings: Settings, account: str) -> PaperAccount:
    """Lift the drawdown stop: the peak restarts at the current equity.

    Args:
        settings: Configuration.
        account: Its name.

    Returns:
        The account (``DataNotFoundError`` when it does not exist).

    Raises:
        ConfigError: When the account is not stopped, has no equity left, or cannot be written.
    """
    now = paper_account(settings, account)
    if not now.state.halted:
        raise ConfigError(f"paper account {now.name!r} is not stopped")
    if now.state.equity <= 0:
        raise ConfigError(f"paper account {now.name!r} has no equity left; open a new one")
    day = now.through or now.start
    state = replace(now.state, halted=False, peak=now.state.equity)
    after = replace(now, state=state, resumes=(*now.resumes, day))
    if not _write(_folder(settings, account), after):
        raise ConfigError(f"could not write paper account {now.name!r}")
    return after

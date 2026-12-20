"""Tradable continuous series: one row per date, the contract held, its price and its own return.

Row ``t`` books the contract held over ``(t_prev, t]`` — ``contract[t] = held_contract(spec, t_prev, depth)`` — so
``price`` and ``ret`` always refer to one contract and ``ret`` is a return you could have earned. ``rolled[t]`` marks
the roll: the position switches to the next contract at ``t``'s close. ``t_prev`` is the previous date of the input
(not of a calendar).

``ratio_adjusted`` and ``difference_adjusted`` are back-adjusted levels anchored at the last row's price. They are for
charts only: they change whenever later data arrives (look-ahead in levels). Use ``ret`` for P&L and signals. A NaN
return (a missing price of the held contract) breaks the chain: every earlier adjusted level is NaN; nothing is filled.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from commodities_quant.contracts import ContractSpec, parse_code
from commodities_quant.errors import ContractError
from commodities_quant.rolls import held_contracts

logger = logging.getLogger(__name__)

CONTINUOUS_COLUMNS = (
    "base_date",
    "contract",
    "price",
    "ret",
    "rolled",
    "ratio_adjusted",
    "difference_adjusted",
)
_PRICE_COLUMNS = ["base_date", "contract", "price"]


def _root(code: object) -> str | None:
    try:
        return parse_code(str(code)).root
    except ContractError:
        return None


def actual_prices(history: pd.DataFrame | None, spec: ContractSpec) -> pd.DataFrame:
    """Unique actual prices of ``spec`` from a history or backfill frame.

    Accepts ``last_price`` (history) or ``price`` (backfill result); rows with ``source == "backfilled"`` are dropped
    (backfilled levels embed look-ahead), as are rows of other roots (logged), unparseable dates and non-finite prices.
    Duplicated ``(base_date, contract)`` rows are averaged.

    Args:
        history: Long frame, or None.
        spec: The product.

    Returns:
        Frame ``base_date`` (datetime64), ``contract``, ``price``, sorted.
    """
    empty = pd.DataFrame({"base_date": pd.Series(dtype="datetime64[ns]"), "contract": [], "price": []})
    if history is None or history.empty:
        return empty
    column = "last_price" if "last_price" in history.columns else "price"
    if not {"base_date", "contract", column} <= set(history.columns):
        logger.warning("continuous: input lacks base_date/contract/price columns; nothing to do")
        return empty
    frame = history
    if "source" in frame.columns:
        backfilled = frame["source"] == "backfilled"
        if backfilled.any():
            logger.info("continuous %s: ignored %d backfilled row(s)", spec.root, int(backfilled.sum()))
        frame = frame.loc[~backfilled.to_numpy()]
    contract = frame["contract"].astype(str).str.strip().str.upper()
    roots = contract.map(_root)
    other = (roots != spec.root).to_numpy()
    if other.any():
        logger.warning("continuous %s: dropped %d row(s) of other roots", spec.root, int(other.sum()))
    dates = pd.to_datetime(frame["base_date"], errors="coerce")
    if dates.dt.tz is not None:  # keep the exchange-local calendar date, drop the zone
        dates = dates.dt.tz_localize(None)
    out = pd.DataFrame(
        {
            "base_date": dates.dt.normalize(),
            "contract": contract,
            "price": pd.to_numeric(frame[column], errors="coerce"),
        }
    ).loc[~other]
    good = out["base_date"].notna() & np.isfinite(out["price"].to_numpy(dtype=float))
    out = out.loc[good.to_numpy()]
    if out.empty:
        return empty
    out = out.groupby(["base_date", "contract"], as_index=False).agg(price=("price", "mean"))
    return out.astype({"base_date": "datetime64[ns]"}).reset_index(drop=True)


def _suffix(values: np.ndarray, op: str) -> np.ndarray:
    """``op`` over ``values[t+1:]`` for each ``t`` (product or sum); NaN anywhere after ``t`` gives NaN."""
    if op == "prod":
        acc = np.cumprod(values[::-1])[::-1]
        neutral = 1.0
    else:
        acc = np.cumsum(values[::-1])[::-1]
        neutral = 0.0
    return np.append(acc[1:], neutral)


def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in CONTINUOUS_COLUMNS})


def continuous_series(history: pd.DataFrame | None, spec: ContractSpec, depth: int = 1) -> pd.DataFrame:
    """Continuous series of the contract held at ``depth`` of the roll cycle (see the module docstring).

    Args:
        history: Actual prices (``HISTORY_COLUMNS``, or a backfill result whose backfilled rows are ignored).
        spec: The product (roll rule and cycle).
        depth: 1 = front of the roll cycle (``ContractError`` if < 1).

    Returns:
        Frame with :data:`CONTINUOUS_COLUMNS`, one row per input date from the first date on which the booked contract
        has a price; empty (with the columns) when nothing is usable.
    """
    prices = actual_prices(history, spec)
    held_contracts(spec, [], depth)  # validates depth even for empty input
    if prices.empty:
        return _empty()
    panel = prices.pivot(index="base_date", columns="contract", values="price").sort_index()
    dates = panel.index
    held = held_contracts(spec, [ts.date() for ts in dates], depth)
    booked = [held[0], *held[:-1]]
    col = {c: i for i, c in enumerate(panel.columns)}
    values = panel.to_numpy(dtype=float)
    idx = np.array([col.get(c, -1) for c in booked])
    rows = np.arange(len(dates))
    price = np.where(idx >= 0, values[rows, np.maximum(idx, 0)], np.nan)
    prev = np.full(len(dates), np.nan)
    ok = (idx >= 0) & (rows > 0)
    prev[ok] = values[rows[ok] - 1, idx[ok]]
    ret = price / prev - 1.0
    out = pd.DataFrame(
        {
            "base_date": dates,
            "contract": booked,
            "price": price,
            "ret": ret,
            "rolled": np.array(held) != np.array(booked),
            "change": price - prev,
        }
    )
    first = np.flatnonzero(np.isfinite(price))
    if first.size == 0:
        logger.warning("continuous %s: the held contracts have no prices in the input", spec.root)
        return _empty()
    out = out.iloc[int(first[0]) :].reset_index(drop=True)
    out.loc[0, ["ret", "change"]] = np.nan
    gaps = int(out["ret"].iloc[1:].isna().sum())
    if gaps:
        logger.warning("continuous %s: %d NaN return(s) (missing prices of the held contract)", spec.root, gaps)
    last = float(out["price"].iloc[-1])
    ret_v = out["ret"].to_numpy(dtype=float)
    change_v = out["change"].to_numpy(dtype=float)
    out["ratio_adjusted"] = last / _suffix(1.0 + ret_v, "prod")
    out["difference_adjusted"] = last - _suffix(change_v, "sum")
    return out[list(CONTINUOUS_COLUMNS)]

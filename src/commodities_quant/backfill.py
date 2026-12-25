"""Historical backfill of constant-maturity curve positions (``<prefix>01``, ``<prefix>02``, ...), for any product.

The data source only holds currently listed contracts, and every contract's history starts at its listing
date. A contract that is *live* on a date but has no actual price that day is filled with the **proxy rule**.

Algorithm
---------
1. Build the panel ``P[date, contract]`` of actual prices (``pivot``; duplicated ``(date, contract)`` rows are
   averaged; non-finite prices are ignored).
2. Process contracts in ascending maturity. For contract ``C`` with first actual date ``t0`` (the *anchor*, the last
   available point looking back in time) and proxy ``Cp`` = same delivery month, previous year
   (:func:`commodities_quant.contracts.same_month_previous_year`, e.g. ``ZSN29 -> ZSN28``), every date ``s < t0``
   on which ``C`` is live (``s <= maturity(C)``) and ``Cp`` has a price gets::

       P_C[s] = P_C[t0] * P_Cp[s] / P_Cp[t0]

   i.e. the proxy's log-returns are applied backwards from the anchor. With 7 ZS contracts per year the proxy of
   SB18 (``ZSN29``) is SB11 (``ZSN28``), a distance of seven positions (one listing year in general).
3. Because contracts are resolved in ascending maturity, ``Cp`` has already been backfilled when ``C`` is
   processed, so chains resolve recursively (``ZSN29 <- ZSN28 <- ZSN27``): the result equals the product of the
   ratios along the chain.
4. If ``Cp`` has no price at ``t0`` the nearest earlier ``Cp`` date is used as the base, but only when it lies at most
   ``tolerance_bdays`` (default 5) business days (weekends only, no holiday calendar) before ``t0``. A missing proxy,
   or a non-positive or non-finite anchor / proxy base, leaves the contract unfilled. The outcome is logged, never
   raised.
5. Actual cells are never overwritten (only dates before the first actual date are filled), so the result is
   idempotent and independent of the input row order.
6. Positions: on each date the live contracts (``date <= maturity``) of the *true* listing (every month of
   ``spec.months``, not only those present in the input) are ranked by maturity: ``<prefix>01`` is the first
   unexpired contract. Maturities always come from the spec's expiry rule; the ``maturity`` input column is not
   trusted. Products without a regular listing (``spec.backfill = false``, e.g. B3 ``SOY``) are refused.
7. Prices dated after their contract's expiry are dropped on input, so they never serve as a proxy.

Look-ahead (read before building signals)
-----------------------------------------
A backfilled price at ``s`` is scaled by ``P[t0, C] / P[t0, Cp]`` with the anchor ``t0 > s``: it uses information
from after ``s``. Day-to-day **returns** of a backfilled cell are the proxy's own returns and carry no look-ahead,
but backfilled **levels** and level-based curve quantities (spreads between positions, curve slope, carry, z-scores of
levels) at ``s`` embed the ``t0`` price ratio. Point-in-time work must use returns only, or restrict itself to rows
with ``source == "actual"``.

Pure and vectorised: no network, no file IO in :func:`backfill_history`, no loops over dates. Only
:func:`backfill_files` touches files (atomic write through :func:`commodities_quant.storage.save_frame`).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from commodities_quant.contracts import ContractSpec, parse_code, same_month_previous_year
from commodities_quant.errors import ContractError
from commodities_quant.storage import load_frame, save_frame

log = logging.getLogger(__name__)

#: Columns of the backfilled long frame.
RESULT_COLUMNS = ("base_date", "position", "contract", "maturity", "price", "source")
#: Default maximum business-day distance between the anchor and the proxy base date.
DEFAULT_TOLERANCE_BDAYS = 5

_SRC_ACTUAL = "actual"
_SRC_BACKFILLED = "backfilled"


def _empty() -> pd.DataFrame:
    """Empty result frame with the right columns.

    Returns:
        Zero-row frame with :data:`RESULT_COLUMNS`.
    """
    return pd.DataFrame({c: pd.Series(dtype="object") for c in RESULT_COLUMNS})


def _parse_dates(values: pd.Series) -> pd.Series:
    """Coerce to tz-naive normalized timestamps, NaT for garbage.

    Args:
        values: Raw date column.

    Returns:
        ``datetime64`` series.
    """
    try:
        out = pd.to_datetime(values, errors="coerce", format="mixed")
        if getattr(out.dt, "tz", None) is not None:
            out = out.dt.tz_localize(None)
        return out.dt.normalize().astype("datetime64[ns]")
    except Exception as exc:
        log.warning("backfill: unparseable base_date column (%s)", exc)
        return pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")


def _code(code: object) -> tuple[str, str, int] | None:
    """Normalize a contract code.

    Args:
        code: Raw contract value.

    Returns:
        ``(code, root, month)`` or ``None`` when malformed.
    """
    if not isinstance(code, str):
        return None
    try:
        cid = parse_code(code)
    except ContractError:
        return None
    return cid.code, cid.root, cid.month


def _clean(history: pd.DataFrame | None, spec: ContractSpec) -> pd.DataFrame:
    """Reduce the input to unique ``(base_date, contract) -> price`` actual rows.

    Args:
        history: Raw long frame (``last_price`` or ``price``; rows with ``source == 'backfilled'`` are ignored).
        spec: The product; rows of other roots are dropped (logged), as are months it does not list.

    Returns:
        Frame with columns ``base_date``, ``contract``, ``price`` (finite prices only, live dates only).
    """
    cols = ["base_date", "contract", "price"]
    if history is None or history.empty:
        return pd.DataFrame(columns=cols)
    df = history
    if "last_price" not in df.columns and "price" in df.columns:
        df = df.rename(columns={"price": "last_price"})
    if not {"base_date", "contract", "last_price"} <= set(df.columns):
        log.warning("backfill: input lacks base_date/contract/last_price columns; nothing to do")
        return pd.DataFrame(columns=cols)
    if "source" in df.columns:
        df = df[df["source"] != _SRC_BACKFILLED]
    parsed = df["contract"].map(_code)
    other = parsed.map(lambda p: p is not None and p[1] != spec.root)
    if other.any():
        log.warning("backfill %s: dropped %d row(s) of other roots", spec.root, int(other.sum()))
    listed = parsed.map(lambda p: p is not None and p[1] == spec.root and p[2] in spec.months)
    out = pd.DataFrame(
        {
            "base_date": _parse_dates(df["base_date"]),
            "contract": parsed.where(listed).map(lambda p: p[0] if isinstance(p, tuple) else None),
            "price": pd.to_numeric(df["last_price"], errors="coerce"),
        }
    )
    out = out[~other.to_numpy()]
    bad = out["base_date"].isna() | out["contract"].isna() | ~np.isfinite(out["price"].to_numpy(dtype=float))
    if bad.any():
        log.info("backfill: dropped %d unusable input rows", bad.sum())
    out = out[~bad]
    # Prices dated after expiry are stale: they must never act as a proxy base/fill source or enter the universe.
    mat = pd.to_datetime(out["contract"].map(lambda c: pd.Timestamp(spec.maturity(c)))).astype("datetime64[ns]")
    expired = out["base_date"] > mat
    if expired.any():
        log.info("backfill: dropped %d prices dated after their contract's expiry", expired.sum())
    out = out[~expired]
    return out.groupby(["base_date", "contract"], as_index=False).agg(price=("price", "mean"))


def _universe(spec: ContractSpec, first_year: int, last_year: int) -> tuple[list[str], np.ndarray]:
    """Every listed contract of ``spec`` between two years, in maturity order.

    Args:
        spec: The product.
        first_year: First calendar year (inclusive).
        last_year: Last calendar year (inclusive).

    Returns:
        Codes and their maturities as ``datetime64[D]``.
    """
    codes = [spec.code(y, m) for y in range(first_year, last_year + 1) for m in spec.months]
    mats = np.array([np.datetime64(spec.maturity(c)) for c in codes], dtype="datetime64[D]")
    return codes, mats


def _proxy_base(pcol: np.ndarray, i0: int, dates_d: np.ndarray, tolerance_bdays: int) -> float:
    """Proxy price at the anchor index, falling back to the nearest earlier date within tolerance.

    Args:
        pcol: Proxy price column (NaN where missing).
        i0: Anchor row index.
        dates_d: Panel dates as ``datetime64[D]``.
        tolerance_bdays: Maximum business-day distance for the fallback.

    Returns:
        Base price or NaN when unavailable.
    """
    prior = np.flatnonzero(np.isfinite(pcol[: i0 + 1]))
    if prior.size == 0:
        return float("nan")
    j = int(prior[-1])
    if j != i0 and int(np.busday_count(dates_d[j], dates_d[i0])) > tolerance_bdays:
        return float("nan")
    return float(pcol[j])


def _fill_contract(
    code: str,
    vals: np.ndarray,
    filled: np.ndarray,
    col: dict[str, int],
    dates_d: np.ndarray,
    mat_d: dict[str, np.datetime64],
    tolerance_bdays: int,
) -> str:
    """Backfill one contract column in place from its proxy.

    Args:
        code: Contract to fill.
        vals: Price panel ``(dates, contracts)``; modified in place.
        filled: Boolean panel marking backfilled cells; modified in place.
        col: Column index per contract code.
        dates_d: Panel dates as ``datetime64[D]``.
        mat_d: Maturity per contract.
        tolerance_bdays: Anchor tolerance in business days.

    Returns:
        Status tag: ``filled``, ``no_data``, ``bad_anchor``, ``no_proxy``, ``bad_base`` or ``nothing``.
    """
    k = col[code]
    finite = np.isfinite(vals[:, k])
    if not finite.any():
        return "no_data"
    i0 = int(np.argmax(finite))
    anchor = float(vals[i0, k])
    if anchor <= 0:
        return "bad_anchor"
    kp = col.get(same_month_previous_year(code))
    if kp is None:
        return "no_proxy"
    pcol = vals[:, kp]
    base = _proxy_base(pcol, i0, dates_d, tolerance_bdays)
    if not base > 0:
        return "bad_base"
    target = (np.arange(len(dates_d)) < i0) & (dates_d <= mat_d[code]) & np.isfinite(pcol) & (pcol > 0)
    if not target.any():
        return "nothing"
    vals[target, k] = anchor * pcol[target] / base
    filled[target, k] = True
    return "filled"


def _backfill_root(df: pd.DataFrame, spec: ContractSpec, tolerance_bdays: int) -> pd.DataFrame:
    """Backfill and rank one product.

    Args:
        df: Clean actual rows of the product.
        spec: The product.
        tolerance_bdays: Anchor tolerance in business days.

    Returns:
        Long frame with all result columns (``position`` as integer, unsorted).
    """
    panel = df.pivot(index="base_date", columns="contract", values="price").sort_index()
    mats = {c: np.datetime64(spec.maturity(c)) for c in panel.columns}
    codes = sorted(panel.columns, key=lambda c: (mats[c], c))
    panel = panel[codes]
    dates = panel.index
    dates_d = dates.to_numpy().astype("datetime64[D]")
    vals = panel.to_numpy(dtype=float, copy=True)
    filled = np.zeros(vals.shape, dtype=bool)
    col = {c: i for i, c in enumerate(codes)}

    counts: dict[str, int] = {}
    for code in codes:
        tag = _fill_contract(code, vals, filled, col, dates_d, mats, tolerance_bdays)
        counts[tag] = counts.get(tag, 0) + 1
    log.info("backfill %s: %s", spec.root, ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    years = [parse_code(c).year for c in codes]
    ucodes, umat = _universe(spec, min(int(dates[0].year), *years) - 1, max(years) + 1)
    uidx = {c: i for i, c in enumerate(ucodes)}
    first_live = np.searchsorted(umat, dates_d, side="left")  # first universe contract with maturity >= date
    cidx = np.array([uidx[c] for c in codes])
    mat_arr = np.array([mats[c] for c in codes], dtype="datetime64[D]")
    pos = cidx[None, :] - first_live[:, None] + 1
    # _clean drops post-expiry prices and fills stop at maturity; the live mask is a cheap safety net.
    keep = np.isfinite(vals) & (dates_d[:, None] <= mat_arr[None, :])
    di, ki = np.nonzero(keep)
    return pd.DataFrame(
        {
            "base_date": dates[di].astype("datetime64[ns]"),
            "position": pos[di, ki],
            "contract": np.array(codes, dtype=object)[ki],
            "maturity": pd.to_datetime(mat_arr[ki]).astype("datetime64[ns]"),
            "price": vals[di, ki],
            "source": np.where(filled[di, ki], _SRC_BACKFILLED, _SRC_ACTUAL),
        }
    )


def backfill_history(
    history: pd.DataFrame | None,
    spec: ContractSpec,
    n_positions: int | None = None,
    tolerance_bdays: int = DEFAULT_TOLERANCE_BDAYS,
) -> pd.DataFrame:
    """Backfill proxy prices and rank contracts into curve positions (see module docstring).

    Never raises on bad data: unusable rows are dropped and counted in the log.

    Args:
        history: Long frame of actual prices (``models.HISTORY_COLUMNS``). A previous result (``price`` column,
            ``source`` column) is accepted too and only its actual rows are used.
        spec: The product; its listing, expiry rule and ``position_prefix`` drive the ranking. Rows of other roots
            are dropped and counted in the log.
        n_positions: Keep only positions ``<prefix>01..<prefix><n>``; ``None`` keeps all.
        tolerance_bdays: Business days the proxy base date may precede the anchor.

    Returns:
        Frame with columns ``base_date`` (datetime64), ``position`` (``'SB01'``..), ``contract``, ``maturity``
        (datetime64), ``price`` and ``source`` (``'actual'`` or ``'backfilled'``), sorted by date then position.

    Raises:
        ContractError: If the product has no regular listing (``spec.backfill`` is false).
    """
    if not spec.backfill:
        raise ContractError(_no_backfill(spec))
    try:
        clean = _clean(history, spec)
        if clean.empty:
            return _empty()
        out = _backfill_root(clean, spec, tolerance_bdays)
    except Exception:
        log.exception("backfill: unexpected failure; returning an empty result")
        return _empty()
    if n_positions is not None:
        out = out[out["position"] <= n_positions]
    out = out.sort_values(["base_date", "position", "contract"], kind="mergesort").reset_index(drop=True)
    out["position"] = out["position"].map(lambda k: f"{spec.position_prefix}{k:02d}")
    return out[list(RESULT_COLUMNS)]


def _no_backfill(spec: ContractSpec) -> str:
    return f"{spec.root} has no regular listing: backfill is disabled (backfill = false)"


def to_wide(result: pd.DataFrame, value: str = "price") -> pd.DataFrame:
    """Pivot a backfill result to ``base_date x position`` for notebooks.

    Args:
        result: Output of :func:`backfill_history`.
        value: Column to spread (``"price"``, ``"source"``, ``"contract"`` or ``"maturity"``).

    Returns:
        Frame indexed by ``base_date`` with one column per position present in the data (``SB01``, ``SB02``, ...).
    """
    if result is None or result.empty or value not in result.columns:
        return pd.DataFrame()
    wide = result.pivot(index="base_date", columns="position", values=value).sort_index()
    wide = wide[sorted(wide.columns)]
    wide.columns.name = None
    return wide


def backfill_files(
    in_path: str | Path,
    out_path: str | Path,
    spec: ContractSpec,
    n_positions: int | None = None,
    tolerance_bdays: int = DEFAULT_TOLERANCE_BDAYS,
) -> pd.DataFrame:
    """Read a parquet history, backfill it and write the long result as parquet (atomic, via ``save_frame``).

    Failures are logged and an empty frame is returned (nothing is written, also when the result is empty).

    Args:
        in_path: Parquet file with ``models.HISTORY_COLUMNS``.
        out_path: Destination parquet file (parent folders are created).
        spec: The product, see :func:`backfill_history`.
        n_positions: Optional position cap, see :func:`backfill_history`.
        tolerance_bdays: See :func:`backfill_history`.

    Returns:
        The backfilled frame (empty on failure).

    Raises:
        ContractError: If the product has no regular listing.
    """
    if not spec.backfill:
        raise ContractError(_no_backfill(spec))
    history = load_frame(in_path)
    if history.empty:
        log.warning("backfill_files: no usable history in %s; nothing written", in_path)
        return _empty()
    result = backfill_history(history, spec, n_positions=n_positions, tolerance_bdays=tolerance_bdays)
    if result.empty:
        log.warning("backfill_files: empty backfill for %s; nothing written", in_path)
        return _empty()
    if not save_frame(result, out_path):
        return _empty()
    log.info("backfill_files: wrote %d rows to %s", len(result), out_path)
    return result

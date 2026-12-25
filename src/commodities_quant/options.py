"""Options on futures: Black-76 prices, Greeks and implied volatility on ``xp``.

European options on a futures price ``f``: strike ``k``, time to expiry ``t`` in years (ACT/365), volatility
``sigma``, continuously compounded rate ``r`` (default 0). Inputs broadcast. Invalid numbers (``f`` or ``k`` <= 0,
NaN) give NaN, never an exception; ``t <= 0`` gives the intrinsic value and ``sigma <= 0`` the discounted intrinsic
value. Host inputs return host (NumPy) arrays; CuPy inputs return CuPy arrays.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant.backend import array_module, is_device_array, resolve_device, to_numpy
from commodities_quant.errors import ConfigError
from commodities_quant.special import norm_cdf, norm_pdf

logger = logging.getLogger(__name__)

#: Whether the recorded benchmark (``scripts/bench_options.py``) found the GPU faster end to end for host inputs.
#: 2026-12-20, idle RTX 5060 Ti, best of 3 after a warm-up: implied_vol on 10^6 quotes CPU 28.04 s, GPU 1.65 s
#: (x17.0, equal within 1e-10).
OPTIONS_GPU_PAYS = True

#: Smallest broadcast size sent to the GPU when ``device=None`` and :data:`OPTIONS_GPU_PAYS`. implied_vol crosses over
#: near 10^5 quotes (65 536: CPU 0.53 s, GPU 0.83 s; 131 072: CPU 2.81 s, GPU 0.86 s); pricing wins from 65 536.
OPTIONS_GPU_MIN_SIZE = 131_072

GREEKS = ("delta", "gamma", "vega", "theta", "rho")


def _module(arrays: tuple[Any, ...], device: str | None) -> tuple[ModuleType, bool]:
    """Array module to compute with, and whether results go back to the host."""
    if any(is_device_array(a) for a in arrays):
        return array_module("gpu"), False
    if device is not None:
        return array_module(device), True
    size = int(np.prod(np.broadcast_shapes(*(np.shape(a) for a in arrays))))
    choice = resolve_device(None, gpu_pays=OPTIONS_GPU_PAYS and size >= OPTIONS_GPU_MIN_SIZE)
    return (np if choice == "cpu" else array_module(choice)), True


def _as(xp: ModuleType, value: Any, dtype: Any) -> Any:
    if is_device_array(value):
        return value.astype(dtype)
    return xp.asarray(np.asarray(value, dtype=dtype))


def _black76(
    f: Any,
    k: Any,
    t: Any,
    sigma: Any,
    r: Any,
    is_call: Any,
    xp: ModuleType,
    greeks: bool,
    only: tuple[str, ...] = GREEKS,
) -> dict[str, Any]:
    f, k, t, s, r = (_as(xp, v, np.float64) for v in (f, k, t, sigma, r))
    call = _as(xp, is_call, bool)
    f, k, t, s, r, call = xp.broadcast_arrays(f, k, t, s, r, call)
    finite = xp.isfinite(f) & xp.isfinite(k) & xp.isfinite(t) & xp.isfinite(s) & xp.isfinite(r)
    valid = finite & (f > 0) & (k > 0)
    alive = valid & (t > 0) & (s > 0)
    fs = xp.where(valid, f, 1.0)
    ks = xp.where(valid, k, 1.0)
    ts = xp.where(alive, t, 1.0)
    ss = xp.where(alive, s, 1.0)
    rs = xp.where(finite, r, 0.0)
    sq = xp.sqrt(ts)
    d1 = (xp.log(fs / ks) + 0.5 * ss * ss * ts) / (ss * sq)
    d2 = d1 - ss * sq
    df = xp.exp(-rs * xp.where(valid & (t > 0), t, 0.0))
    live = xp.where(
        call,
        df * (fs * norm_cdf(d1, xp) - ks * norm_cdf(d2, xp)),
        df * (ks * norm_cdf(-d2, xp) - fs * norm_cdf(-d1, xp)),
    )
    intrinsic = xp.where(call, xp.maximum(fs - ks, 0.0), xp.maximum(ks - fs, 0.0))
    expired = t <= 0
    dead = xp.where(expired, intrinsic, df * intrinsic)
    price = xp.where(alive, live, dead)
    out = {"price": xp.where(valid, price, xp.nan)}
    if not greeks:
        return out
    phi = norm_pdf(d1, xp)
    itm = xp.where(call, (fs > ks).astype(xp.float64), -(fs < ks).astype(xp.float64))
    values = {  # computed only when asked for (``only``)
        "delta": lambda: xp.where(alive, xp.where(call, df * norm_cdf(d1, xp), -df * norm_cdf(-d1, xp)), df * itm),
        "gamma": lambda: xp.where(alive, df * phi / (fs * ss * sq), 0.0),
        "vega": lambda: xp.where(alive, fs * df * phi * sq, 0.0),
        "theta": lambda: xp.where(alive, -fs * df * phi * ss / (2.0 * sq) + rs * price,
                                  xp.where(expired, 0.0, rs * price)),
        "rho": lambda: xp.where(expired, 0.0, -xp.where(valid, t, 0.0) * price),
    }  # fmt: skip
    for key in only:
        out[key] = xp.where(valid, values[key](), xp.nan)
    return out


def black76_price(
    f: Any, k: Any, t: Any, sigma: Any, r: Any = 0.0, is_call: Any = True, device: str | None = None
) -> Any:
    """Black-76 price of European options on futures.

    Args:
        f: Futures prices.
        k: Strikes.
        t: Years to expiry.
        sigma: Volatilities.
        r: Continuously compounded rates.
        is_call: True for calls, False for puts (bool or boolean array).
        device: ``"cpu"``, ``"gpu"``, ``"auto"``; None = by input (see the module doc).

    Returns:
        Prices, broadcast; NumPy for host inputs, CuPy for device inputs.
    """
    xp, host = _module((f, k, t, sigma, r, is_call), device)
    price = _black76(f, k, t, sigma, r, is_call, xp, greeks=False)["price"]
    return to_numpy(price) if host else price


def black76_greeks(
    f: Any, k: Any, t: Any, sigma: Any, r: Any = 0.0, is_call: Any = True, device: str | None = None
) -> dict[str, Any]:
    """Black-76 Greeks: delta, gamma, vega (per 1.00 vol), theta (per year, ``-dV/dT``), rho.

    Args:
        f: Futures prices.
        k: Strikes.
        t: Years to expiry.
        sigma: Volatilities.
        r: Continuously compounded rates.
        is_call: True for calls, False for puts.
        device: As in :func:`black76_price`.

    Returns:
        Greek name -> array (broadcast); expired options: delta of the intrinsic value, the others 0.
    """
    xp, host = _module((f, k, t, sigma, r, is_call), device)
    out = _black76(f, k, t, sigma, r, is_call, xp, greeks=True)
    return {k: (to_numpy(out[k]) if host else out[k]) for k in GREEKS}


#: Volatility bracket of :func:`implied_vol`; a price outside the prices at these vols gives NaN.
IV_LOW = 1e-6
IV_HIGH = 10.0
#: Iteration cap of the bracketed Newton solver.
IV_ITERATIONS = 100
_IV_TOL = 1e-15
#: Largest volatility error the premium's rounding may cause; beyond it the premium does not determine sigma (NaN).
IV_RESOLUTION = 1e-6


def implied_vol(
    price: Any, f: Any, k: Any, t: Any, r: Any = 0.0, is_call: Any = True, device: str | None = None
) -> Any:
    """Black-76 implied volatility of option premiums (vectorised, batch-invariant).

    The premium is undiscounted by ``e^{rt}`` and moved to the out-of-the-money option by put-call parity
    (``c - p = f - k`` undiscounted), then solved by Newton's method inside a shrinking bracket
    ``[IV_LOW, IV_HIGH]`` (bisection whenever a Newton step leaves it). An element stops when its step is below
    ``1e-15 * sigma`` and is never updated again, so its result does not depend on the batch it runs in.

    Args:
        price: Market (discounted) premiums.
        f: Futures prices.
        k: Strikes.
        t: Years to expiry.
        r: Continuously compounded rates.
        is_call: True for calls, False for puts.
        device: As in :func:`black76_price`.

    Returns:
        Volatilities; NaN where the premium is not bracketed by the prices at ``IV_LOW`` and ``IV_HIGH`` (at or
        below intrinsic, at or above the upper bound), where the premium's rounding alone would move sigma by more
        than :data:`IV_RESOLUTION` (deep in the money, almost no time value: the price does not determine sigma),
        ``t <= 0`` or invalid inputs.
    """
    xp, host = _module((price, f, k, t, r, is_call), device)
    price, f, k, t, r = (_as(xp, v, np.float64) for v in (price, f, k, t, r))
    call = _as(xp, is_call, bool)
    price, f, k, t, r, call = xp.broadcast_arrays(price, f, k, t, r, call)
    valid = xp.isfinite(price) & xp.isfinite(f) & xp.isfinite(k) & xp.isfinite(t) & xp.isfinite(r)
    valid &= (f > 0) & (k > 0) & (t > 0)
    fs = xp.where(valid, f, 1.0)
    ks = xp.where(valid, k, 1.0)
    ts = xp.where(valid, t, 1.0)
    und = xp.where(valid, price, 0.0) * xp.exp(xp.where(valid, r, 0.0) * ts)
    otm_call = ks >= fs
    target = xp.where(call == otm_call, und, xp.where(call, und - (fs - ks), und - (ks - fs)))

    def otm_price(sig: Any) -> Any:
        return _black76(fs, ks, ts, sig, 0.0, otm_call, xp, greeks=False)["price"]

    ok = valid & (target > otm_price(xp.full_like(fs, IV_LOW))) & (target < otm_price(xp.full_like(fs, IV_HIGH)))
    shape = fs.shape
    fs, ks, ts, otm_call = (xp.ravel(v) for v in (fs, ks, ts, otm_call))
    lo = xp.full(fs.shape, IV_LOW)
    hi = xp.full(fs.shape, IV_HIGH)
    sig = xp.clip(xp.sqrt(2.0 * np.pi / ts) * xp.ravel(target) / fs, IV_LOW, IV_HIGH)
    log_target = xp.log(xp.where(xp.ravel(ok), xp.ravel(target), 1.0))
    frozen = ~xp.ravel(ok)
    for _ in range(IV_ITERATIONS):
        # only the elements still iterating are evaluated; a frozen element is never touched again
        idx = xp.flatnonzero(~frozen)
        if idx.size == 0:
            break
        s_a, lo_a, hi_a = sig[idx], lo[idx], hi[idx]
        g = _black76(fs[idx], ks[idx], ts[idx], s_a, 0.0, otm_call[idx], xp, greeks=True, only=("vega",))
        model = g["price"]
        positive = model > 0
        # Newton on ln(price): nearly linear in the far wings, where the price itself is ~exp(-c / sigma^2)
        diff = xp.where(positive, xp.log(xp.where(positive, model, 1.0)) - log_target[idx], -xp.inf)
        hi_a = xp.where(diff > 0, s_a, hi_a)
        lo_a = xp.where(diff < 0, s_a, lo_a)
        slope = g["vega"] / xp.where(positive, model, 1.0)  # d ln(price) / d sigma
        steep = positive & (slope > 1e-3 * xp.abs(xp.where(positive, diff, 0.0)))  # step < 1000
        newton = s_a - xp.where(steep, diff, 0.0) / xp.where(steep, slope, 1.0)
        nxt = xp.where(steep & (newton > lo_a) & (newton < hi_a), newton, 0.5 * (lo_a + hi_a))
        sig[idx] = nxt
        lo[idx] = lo_a
        hi[idx] = hi_a
        frozen[idx] = (xp.abs(nxt - s_a) <= _IV_TOL * s_a) | (diff == 0)
    sig = sig.reshape(shape)
    fs, ks, ts, otm_call = (v.reshape(shape) for v in (fs, ks, ts, otm_call))
    # the premium's own rounding (about 8 eps x premium, parity included) must not move sigma by more than 1e-6
    noise = 8.0 * np.finfo(np.float64).eps * und
    vega = _black76(fs, ks, ts, sig, 0.0, otm_call, xp, greeks=True, only=("vega",))["vega"]
    resolved = noise <= IV_RESOLUTION * vega
    out = xp.where(ok & resolved, sig, xp.nan)
    return to_numpy(out) if host else out


# --- option quotes ---------------------------------------------------------------------------------------------------

#: Required columns of an option quotes file (``forward`` and ``rate`` are optional).
QUOTE_COLUMNS = ("base_date", "underlying", "contract", "expiry", "strike", "kind", "price")
DAYS_PER_YEAR = 365.0


def year_fraction(start: Any, end: Any) -> np.ndarray:
    """ACT/365 year fraction between dates.

    Args:
        start: Start dates (scalar, Series or array-like), broadcast against ``end`` by position.
        end: End dates.

    Returns:
        ``(end - start).days / 365`` as float64.
    """

    def dates(value: Any) -> np.ndarray:  # positional, never index-aligned
        return pd.DatetimeIndex(np.atleast_1d(pd.to_datetime(value))).to_numpy()

    days = np.floor((dates(end) - dates(start)) / np.timedelta64(1, "D"))  # whole days, like Timedelta.days
    return days / DAYS_PER_YEAR


def load_option_quotes(path: Path) -> pd.DataFrame:
    """Read option quotes (CSV or Parquet) and drop unusable rows (counted, logged).

    Args:
        path: The file; required columns :data:`QUOTE_COLUMNS`, optional ``forward``, ``rate``. ``kind`` is ``C`` or
            ``P``; ``price`` is the market premium in the strike's unit. A missing or unreadable file or a missing
            column raises ``ConfigError``.

    Returns:
        The usable quotes with parsed dates, numeric columns and a ``forward`` column (NaN where not given).

    Raises:
        ConfigError: If the file is missing or unreadable, or lacks a required column.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"option quotes file not found: {path}")
    try:
        frame = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read option quotes {path}: {exc}") from exc
    return validate_quotes(frame, str(path))


def validate_quotes(frame: pd.DataFrame, source: str = "frame") -> pd.DataFrame:
    """Parse option quotes and drop unusable rows (counted, logged).

    Args:
        frame: Columns :data:`QUOTE_COLUMNS`, optional ``forward``, ``rate``.
        source: Where the quotes came from (for messages).

    Returns:
        The usable quotes with parsed types (``forward`` NaN when absent).

    Raises:
        ConfigError: If a required column is missing.
    """
    missing = [c for c in QUOTE_COLUMNS if c not in frame.columns]
    if missing:
        raise ConfigError(f"option quotes {source} lack column(s) {', '.join(missing)}")
    out = frame.copy()
    for col in ("base_date", "expiry"):
        out[col] = pd.to_datetime(out[col], errors="coerce")
    if "forward" not in out.columns:
        out["forward"] = np.nan
    for col in ("strike", "price", "forward", *(("rate",) if "rate" in out.columns else ())):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["kind"] = out["kind"].astype(str).str.strip().str.upper()
    for col in ("underlying", "contract"):
        out[col] = out[col].astype(str).str.strip()
    bad = (
        ~out["kind"].isin(["C", "P"])
        | ~(out["strike"] > 0)
        | ~np.isfinite(out["price"])
        | (out["forward"] <= 0)
        | out["base_date"].isna()
        | out["expiry"].isna()
        | (out["expiry"] <= out["base_date"])
    )
    if bad.any():
        logger.warning("option quotes %s: dropped %d quote(s) (bad kind, strike, price, forward or expiry)", source,
                       int(bad.sum()))  # fmt: skip
    return out.loc[~bad].reset_index(drop=True)


def attach_forwards(quotes: pd.DataFrame, histories: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Fill missing forwards with the stored futures price of ``(base_date, contract)``.

    Args:
        quotes: Option quotes (:func:`load_option_quotes`).
        histories: Root -> futures history (``base_date``, ``contract``, ``last_price``).

    Returns:
        A new frame; forwards given in the quotes are kept; still missing ones stay NaN (counted, logged).
    """
    out = quotes.copy()
    if "forward" not in out.columns:
        out["forward"] = np.nan
    frames = [f[["base_date", "contract", "last_price"]] for f in histories.values() if f is not None and not f.empty]
    if frames:
        table = pd.concat(frames, ignore_index=True)
        table["base_date"] = pd.to_datetime(table["base_date"])
        table["contract"] = table["contract"].astype(str)
        table = table.drop_duplicates(["base_date", "contract"], keep="last")
        keys = out[["base_date", "contract"]].astype({"contract": str})
        found = keys.merge(table, how="left", on=["base_date", "contract"])["last_price"].to_numpy(dtype=float)
        out["forward"] = out["forward"].fillna(pd.Series(found, index=out.index))
    still = int(out["forward"].isna().sum())
    if still:
        logger.warning("attach_forwards: %d quote(s) without a forward (no stored price for the contract that day)",
                       still)  # fmt: skip
    return out


def implied_vols(
    quotes: pd.DataFrame, rate: float = 0.0, device: str | None = None, model: str = "black76", steps: int = 500
) -> pd.DataFrame:
    """Implied volatility of every quote.

    Args:
        quotes: Option quotes with ``forward``.
        rate: Continuously compounded rate where the quotes have no finite ``rate`` column value.
        device: As in :func:`black76_price` (``black76`` only; the American models run on the CPU).
        model: ``black76`` (European) or ``baw``, ``bjs``, ``tree`` (American). An American premium holds an
            early-exercise value, which ``black76`` reads as volatility.
        steps: Steps of the ``tree`` model.

    Returns:
        The quotes plus ``T`` (ACT/365 years), ``k`` (``ln(strike / forward)``), ``iv`` (NaN where undetermined,
        counted and logged) and ``otm`` (put below the forward, call at or above it).

    Raises:
        ConfigError: An unknown model, ``bachelier`` (its vol is in price units, not lognormal) or ``steps < 1``.
    """
    from commodities_quant.option_models import option_vol  # it builds on this module

    if model == "bachelier":
        raise ConfigError("bachelier vols are in price units; quotes take black76, baw, bjs or tree")
    out = quotes.copy()
    out["T"] = year_fraction(out["base_date"], out["expiry"])
    r = out["rate"].where(np.isfinite(out["rate"]), rate) if "rate" in out.columns else rate
    forward = out["forward"].to_numpy(dtype=float)
    strike = out["strike"].to_numpy(dtype=float)
    is_call = (out["kind"] == "C").to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["k"] = np.log(strike / forward)
    out["iv"] = option_vol(
        out["price"].to_numpy(dtype=float), forward, strike, out["T"].to_numpy(), np.asarray(r, dtype=float),
        is_call, model=model, steps=steps, device=device,
    )  # fmt: skip
    out["otm"] = np.where(is_call, strike >= forward, strike < forward)
    nan = int(out["iv"].isna().sum())
    if nan:
        logger.warning("implied_vols: %d of %d quote(s) without an implied vol", nan, len(out))
    return out

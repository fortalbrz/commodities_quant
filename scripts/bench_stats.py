"""Benchmark of the M6/M7 batched paths, CPU vs GPU, end to end (host frames in, host results out).

Sizes (a liquid universe, 20 years of business days):

- ``lead_lag_matrix``: 30 return series x 5000 rows, max_lag 10 (``LEADLAG_GPU_PAYS``);
- ``johansen``: 4 level series x 2500 rows, 999 wild-bootstrap replicates (``JOHANSEN_GPU_PAYS``);
- ``harmonic_seasonal`` and ``expanding_harmonic``: 30 series x 5000 rows (``DESEASON_GPU_PAYS``);
- ``seasonal_premium`` and ``expanding_premium``: 10 years of a 12-month curve, every contract out to 2 years
  (``CURVE_SEASON_GPU_PAYS``).

One warm-up, then the best of 3. Prints the timings and whether the results agree (1e-9 relative, NaN where NaN).
Needs an idle GPU.

Run: ``uv run python scripts/bench_stats.py``.
"""

from __future__ import annotations

import dataclasses
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant import gpu_available
from commodities_quant.cointegration import johansen
from commodities_quant.contracts import listed_contracts
from commodities_quant.curve_seasonality import expanding_premium, seasonal_premium
from commodities_quant.deseasonalize import expanding_harmonic, harmonic_seasonal
from commodities_quant.instruments import load_instruments
from commodities_quant.leadlag import lead_lag_matrix


def best_of_3(fn: Callable[[], Any]) -> tuple[float, Any]:
    """Best of 3 runs after one warm-up.

    Returns:
        ``(seconds, result of the last run)``.
    """
    fn()
    best, out = float("inf"), None
    for _ in range(3):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def agree(a: Any, b: Any, rtol: float = 1e-9) -> bool:
    """Whether two results hold the same numbers (NaN where NaN), field by field for dataclasses."""
    if dataclasses.is_dataclass(a):
        return all(agree(getattr(a, f.name), getattr(b, f.name), rtol) for f in dataclasses.fields(a))
    if isinstance(a, (pd.DataFrame, pd.Series, np.ndarray, float, int, np.floating, np.integer)):
        x = np.asarray(a, dtype=float)
        y = np.asarray(b, dtype=float)
        return x.shape == y.shape and bool(np.allclose(x, y, rtol=rtol, atol=1e-12, equal_nan=True))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(agree(x, y, rtol) for x, y in zip(a, b, strict=True))
    return a == b


def returns(n_series: int = 30, n_rows: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Returns where series i follows series i-1 by one day (a chain of leaders), weekdays."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n_rows + 1, n_series)) * 0.01
    e[1:, 1:] += 0.5 * e[:-1, :-1]
    days = pd.bdate_range("2006-01-02", periods=n_rows)
    return pd.DataFrame(e[1:], index=days, columns=[f"S{i:02d}" for i in range(n_series)])


def levels(n_series: int = 4, n_rows: int = 2500, seed: int = 1) -> pd.DataFrame:
    """Random-walk levels with one cointegrating relation (series 1 = series 0 + a stationary AR(1))."""
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.standard_normal((n_rows, n_series)), axis=0)
    gap = np.zeros(n_rows)
    for t in range(1, n_rows):
        gap[t] = 0.8 * gap[t - 1] + rng.standard_normal()
    walk[:, 1] = walk[:, 0] + gap
    return pd.DataFrame(walk, index=pd.bdate_range("2016-01-04", periods=n_rows), columns=list("ABCD")[:n_series])


def seasonal_series(n_series: int = 30, n_rows: int = 5000, seed: int = 2) -> pd.DataFrame:
    """Log prices: random walk plus an annual cycle of amplitude 0.05 with a random phase per series."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2006-01-02", periods=n_rows)
    u = ((days - pd.Timestamp("2000-01-01")).days / 365.25).to_numpy()[:, None]
    phase = rng.uniform(0, 2 * np.pi, n_series)
    cycle = 0.05 * np.cos(2 * np.pi * u + phase)
    walk = np.cumsum(0.01 * rng.standard_normal((n_rows, n_series)), axis=0)
    return pd.DataFrame(4.6 + walk + cycle, index=days, columns=[f"S{i:02d}" for i in range(n_series)])


def curve_history(root: str = "CL", years: int = 10, seed: int = 3) -> tuple[Any, pd.DataFrame]:
    """A stored-format curve history with a winter premium, every listed contract with 0 < tau <= 2 years."""
    spec = load_instruments()[root]
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2014-01-02", periods=261 * years)
    level = 4.3 + np.cumsum(0.01 * rng.standard_normal(len(days)))
    premium = {12: 0.02, 1: 0.03, 2: 0.02, 7: -0.01}
    rows = []
    for i, day in enumerate(days):
        for code in listed_contracts(day.date(), 3 * len(spec.months), spec):
            maturity = pd.Timestamp(spec.maturity(code))
            tau = (maturity - day).days / 365.25
            if 0 < tau <= 2.0:
                log_price = level[i] + 0.05 * tau + premium.get(maturity.month, 0.0) + 0.002 * rng.standard_normal()
                rows.append((day, code, maturity, float(np.exp(log_price))))
    frame = pd.DataFrame(rows, columns=["base_date", "contract", "maturity", "last_price"])
    return spec, frame


def compare(name: str, run: Callable[[str], Any], gpu: bool) -> None:
    """Time one function on the CPU and, when there is one, the GPU."""
    cpu_s, cpu_out = best_of_3(lambda: run("cpu"))
    line = f"{name}: cpu {cpu_s:.3f} s"
    if gpu:
        gpu_s, gpu_out = best_of_3(lambda: run("gpu"))
        line += f", gpu {gpu_s:.3f} s (x{cpu_s / gpu_s:.1f}; equal within 1e-9: {agree(cpu_out, gpu_out)})"
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def main() -> None:
    """Time CPU and GPU and report."""
    gpu = gpu_available()
    r = returns()
    compare("lead_lag_matrix 30 x 5000, lag 10", lambda d: lead_lag_matrix(r, 10, device=d), gpu)
    lv = levels()
    compare("johansen 4 x 2500, 999 bootstrap", lambda d: johansen(lv, bootstrap=999, device=d), gpu)
    s = seasonal_series()
    compare("harmonic_seasonal 30 x 5000", lambda d: harmonic_seasonal(s, device=d), gpu)
    compare("expanding_harmonic 30 x 5000", lambda d: expanding_harmonic(s, device=d), gpu)
    spec, hist = curve_history()
    sys.stdout.write(f"curve history: {len(hist):,} contract rows, {hist['base_date'].nunique():,} dates\n")
    compare("seasonal_premium 10y CL", lambda d: seasonal_premium(hist, spec, device=d), gpu)
    compare("expanding_premium 10y CL", lambda d: expanding_premium(hist, spec, device=d), gpu)
    if not gpu:
        sys.stdout.write("gpu: not available\n")


if __name__ == "__main__":
    main()

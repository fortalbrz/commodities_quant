"""Benchmark of implied vols and Monte Carlo VaR, CPU vs GPU, end to end (host arrays in, host results out).

Representative sizes from the M4 spec: (a) ``implied_vol`` on 10^6 random quotes; (b) ``monte_carlo_var`` on a book
of 10 roots with 10 futures and 200 options, 100 000 paths. One warm-up, then the best of 3. Prints the timings and
whether the results agree (implied vols 1e-10 absolute, VaR/ES 1e-9 relative). Needs an idle GPU.

Run: ``uv run python scripts/bench_options.py``.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant import gpu_available
from commodities_quant.options import black76_price, implied_vol
from commodities_quant.risk import book, monte_carlo_var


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


def quotes(n: int = 1_000_000, seed: int = 5) -> tuple[np.ndarray, ...]:
    """Random quotes: log-moneyness in [-0.5, 0.5], 1 week to 2 years, vols 5 % to 100 %, calls and puts."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(50, 1500, n)
    k = f * np.exp(rng.uniform(-0.5, 0.5, n))
    t = rng.uniform(7 / 365, 2.0, n)
    call = rng.random(n) < 0.5
    price = black76_price(f, k, t, rng.uniform(0.05, 1.0, n), 0.0, is_call=call, device="cpu")
    return price, f, k, t, call


def risk_case(n_roots: int = 10, n_options: int = 200, seed: int = 1) -> tuple[Any, pd.DataFrame]:
    """A book of one future per root plus options on random roots, and 500 dates of correlated returns."""
    rng = np.random.default_rng(seed)
    roots = [f"R{i}" for i in range(n_roots)]
    days = pd.bdate_range(end="2026-12-08", periods=500)
    mix = rng.normal(0, 0.3, (n_roots, n_roots)) + np.eye(n_roots)
    returns = pd.DataFrame(rng.normal(0, 0.01, (500, n_roots)) @ mix.T * 0.5, index=days, columns=roots)
    on = rng.integers(0, n_roots, n_options)
    portfolio = pd.DataFrame(
        {
            "underlying": roots + [roots[i] for i in on],
            "kind": ["F"] * n_roots + list(rng.choice(["C", "P"], n_options)),
            "strike": [np.nan] * n_roots + list(100.0 * np.exp(rng.uniform(-0.2, 0.2, n_options))),
            "expiry": [pd.NaT] * n_roots + list(days[-1] + pd.to_timedelta(rng.integers(10, 400, n_options), "D")),
            "quantity": rng.normal(0, 1000, n_roots + n_options),
            "forward": 100.0,
            "vol": [np.nan] * n_roots + list(rng.uniform(0.15, 0.5, n_options)),
        }
    )
    return book(portfolio, days[-1], dict.fromkeys(roots, "US$/bbl")), returns


def main() -> None:
    """Time CPU and GPU and report."""
    gpu = gpu_available()
    args = quotes()
    cpu_s, cpu_iv = best_of_3(lambda: implied_vol(*args[:4], 0.0, args[4], device="cpu"))
    sys.stdout.write(f"implied_vol, {len(args[0]):,} quotes: cpu {cpu_s:.2f} s" + "\n")
    if gpu:
        gpu_s, gpu_iv = best_of_3(lambda: implied_vol(*args[:4], 0.0, args[4], device="gpu"))
        same = bool(np.array_equal(np.isnan(cpu_iv), np.isnan(gpu_iv))) and bool(
            np.nanmax(np.abs(cpu_iv - gpu_iv)) <= 1e-10
        )
        sys.stdout.write(f"  gpu {gpu_s:.2f} s  (x{cpu_s / gpu_s:.1f}; equal within 1e-10: {same})" + "\n")
    the_book, returns = risk_case()
    paths = 100_000

    def mc(device: str) -> Any:
        return monte_carlo_var(the_book, returns, 0.99, 1, 500, n_paths=paths, seed=0, device=device)

    cpu_s, cpu_mc = best_of_3(lambda: mc("cpu"))
    n_pos = len(the_book.forward)
    sys.stdout.write(f"monte_carlo_var, {paths:,} paths x {n_pos} positions: cpu {cpu_s:.2f} s" + "\n")
    if gpu:
        gpu_s, gpu_mc = best_of_3(lambda: mc("gpu"))
        same = bool(np.isclose(gpu_mc.var, cpu_mc.var, rtol=1e-9) and np.isclose(gpu_mc.es, cpu_mc.es, rtol=1e-9))
        sys.stdout.write(f"  gpu {gpu_s:.2f} s  (x{cpu_s / gpu_s:.1f}; equal within 1e-9: {same})" + "\n")
    else:
        sys.stdout.write("gpu: not available" + "\n")


if __name__ == "__main__":
    main()

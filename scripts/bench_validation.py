"""Benchmark of the validation bootstrap, CPU vs GPU, end to end (host returns in, results out).

Representative size: T=5000 rows, K=100 trials, B=2000 bootstrap replicates, 16 blocks for the PBO. Each of
``reality_check``, ``bootstrap_ci`` and ``pbo`` is run once to warm up, then the best of 3. Prints the timings and
whether the devices agree (1e-8 relative). The index draws are the same on every device, so results match to rounding.

Run: ``uv run python scripts/bench_validation.py`` on an idle machine.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from commodities_quant import gpu_available
from commodities_quant.validation import bootstrap_ci, pbo, reality_check

ROWS, TRIALS, BOOT, BLOCKS = 5000, 100, 2000, 16


def trials(seed: int = 0) -> pd.DataFrame:
    """Seeded noise returns with one weak edge."""
    x = np.random.default_rng(seed).normal(0.0, 0.01, size=(ROWS, TRIALS))
    x[:, 0] += 0.0004
    return pd.DataFrame(x, columns=[f"t{i}" for i in range(TRIALS)])


def timed(fn: Callable[[], Any]) -> tuple[float, Any]:
    """Best of 3 runs after one warm-up.

    Returns:
        ``(seconds, result)``.
    """
    fn()
    best, out = float("inf"), None
    for _ in range(3):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def main() -> None:
    """Time CPU and GPU for the three routines and report."""
    frame = trials()
    series = frame["t0"]
    jobs = {
        "reality_check": lambda d: reality_check(frame, n_boot=BOOT, seed=1, device=d),
        "bootstrap_ci": lambda d: bootstrap_ci(series, n_boot=BOOT, seed=1, device=d),
        "pbo": lambda d: pbo(frame, n_blocks=BLOCKS, device=d),
    }
    sys.stdout.write(f"rows: {ROWS}, trials: {TRIALS}, replicates: {BOOT}, blocks: {BLOCKS}\n")
    for name, job in jobs.items():
        cpu_s, cpu = timed(lambda job=job: job("cpu"))
        line = f"{name:14s} cpu: {cpu_s:6.2f} s"
        if gpu_available():
            gpu_s, gpu = timed(lambda job=job: job("gpu"))
            if name == "reality_check":
                same = np.isclose(gpu.p_consistent, cpu.p_consistent, rtol=1e-8) and np.isclose(
                    gpu.statistic_spa, cpu.statistic_spa, rtol=1e-8
                )
            elif name == "bootstrap_ci":
                same = np.allclose(gpu.sharpe_samples, cpu.sharpe_samples, rtol=1e-8)
            else:
                same = np.allclose(gpu.logits, cpu.logits, atol=1e-9)
            line += f"   gpu: {gpu_s:6.2f} s  (x{cpu_s / gpu_s:.1f}; agree: {bool(same)})"
        else:
            line += "   gpu: not available"
        sys.stdout.write(line + "\n")


if __name__ == "__main__":
    main()

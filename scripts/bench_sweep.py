"""Benchmark of the momentum sweep, CPU vs GPU, end to end (host panel in, DataFrame out).

Representative size from the M3 spec: N=20 assets, T=5000 rows, P=256 combinations (16 lookbacks x 4 skips x 4 vol
windows). One warm-up, then the best of 3. Prints the timings and whether the results agree (1e-9 relative).

Run: ``uv run python scripts/bench_sweep.py``.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from commodities_quant import gpu_available
from commodities_quant.panel import asset_panel
from commodities_quant.sweep import momentum_sweep


def synthetic_panel(n_assets: int = 20, n_days: int = 5000, seed: int = 0):
    """Seeded random-walk returns on weekdays, rolling every 63rd row."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2005-01-03", periods=n_days)
    frames = {
        f"A{i:02d}": pd.DataFrame(
            {"base_date": days, "ret": rng.normal(0.0001, 0.01, n_days), "rolled": np.arange(n_days) % 63 == 62}
        )
        for i in range(n_assets)
    }
    return asset_panel(frames)


def timed(panel, device: str) -> tuple[float, pd.DataFrame]:
    """Best of 3 end-to-end runs after one warm-up.

    Returns:
        ``(seconds, result)``.
    """
    grid = {
        "lookbacks": tuple(range(20, 340, 20)),
        "skips": (0, 5, 10, 15),
        "vol_windows": (20, 40, 60, 120),
    }
    costs = dict.fromkeys(panel.pnl.columns, 2e-4)
    momentum_sweep(panel, **grid, costs=costs, device=device)  # warm-up
    best, out = float("inf"), pd.DataFrame()
    for _ in range(3):
        t0 = time.perf_counter()
        out = momentum_sweep(panel, **grid, costs=costs, device=device)
        best = min(best, time.perf_counter() - t0)
    return best, out


def main() -> None:
    """Time CPU and GPU and report."""
    panel = synthetic_panel()
    cpu_s, cpu = timed(panel, "cpu")
    sys.stdout.write(f"combinations: {len(cpu)}, assets: {panel.pnl.shape[1]}, rows: {panel.pnl.shape[0]}" + "\n")
    sys.stdout.write(f"cpu: {cpu_s:.2f} s" + "\n")
    if not gpu_available():
        sys.stdout.write("gpu: not available" + "\n")
        return
    gpu_s, gpu = timed(panel, "gpu")
    num = [c for c in cpu.columns if c not in {"lookback", "skip", "vol_window"}]
    same = np.allclose(gpu[num], cpu[num], rtol=1e-9, atol=1e-12, equal_nan=True)
    sys.stdout.write(f"gpu: {gpu_s:.2f} s  (speed-up x{cpu_s / gpu_s:.1f}; results equal within 1e-9: {same})" + "\n")


if __name__ == "__main__":
    main()

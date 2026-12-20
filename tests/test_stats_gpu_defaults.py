"""Pins the recorded GPU benchmark of the M6/M7 paths (scripts/bench_stats.py)."""

from __future__ import annotations

from commodities_quant import cointegration, curve_seasonality, deseasonalize, leadlag


def test_benchmarked_gpu_defaults() -> None:
    # 2026-12-20, idle RTX 5060 Ti: only the deseasonalization batches clearly win (expanding_harmonic x5.1,
    # harmonic_seasonal x1.5); lead-lag x1.2 and the curve premiums x1.1-1.2 are ties, and johansen is 5x slower.
    assert deseasonalize.DESEASON_GPU_PAYS is True
    assert leadlag.LEADLAG_GPU_PAYS is False
    assert cointegration.JOHANSEN_GPU_PAYS is False
    assert curve_seasonality.CURVE_SEASON_GPU_PAYS is False

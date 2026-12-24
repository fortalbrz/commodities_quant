"""Validation: validate_trials, the report and the device default."""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd
import pytest

from commodities_quant import validation
from commodities_quant.panel import asset_panel
from commodities_quant.sweep import sweep_returns
from commodities_quant.validation import ValidationReport, _verdict, bootstrap_ci, pbo, reality_check, validate_trials
from tests.helpers import synthetic_frames

TABLE_COLUMNS = ["annual_sharpe", "psr", "pvalue", "p_holm", "p_bhy", "haircut_holm", "haircut_bhy"]


def _trials(seed: int, rows: int = 1500, cols: int = 60, edge: float = 0.0) -> pd.DataFrame:
    x = np.random.default_rng(seed).normal(0.0, 0.01, size=(rows, cols))
    x[:, 0] += edge * 0.01  # column 0 carries the planted edge (in daily sigmas)
    return pd.DataFrame(x, columns=[f"t{i}" for i in range(cols)])


FAST = {"n_boot": 300, "n_blocks": 8, "device": "cpu"}


def test_report_planted_edge_is_robust() -> None:
    report = validate_trials(_trials(1, edge=0.2), seed=1, **FAST)
    assert isinstance(report, ValidationReport)
    assert report.verdict == "robust"
    assert report.best == "t0"
    assert report.dsr.dsr >= 0.95
    assert report.pbo.pbo < 0.5
    assert report.spa.p_consistent < 0.05
    assert report.ci.sharpe_lo > 0
    assert (report.n_trials, report.n_obs) == (60, 1500)
    assert list(report.table.columns) == TABLE_COLUMNS
    assert len(report.table) == 60
    assert report.table.loc["t0", "annual_sharpe"] == report.table["annual_sharpe"].max()
    row = list(report.table.index).index("t0")
    assert report.table["p_holm"].to_numpy()[row] < 0.05
    assert report.table["haircut_holm"].to_numpy()[row] < 0.5


def test_report_pure_noise_is_not_robust() -> None:
    pbos = []
    for seed in range(5):
        report = validate_trials(_trials(10 + seed), seed=seed, **FAST)
        assert report.verdict != "robust"
        pbos.append(report.pbo.pbo)
        assert (report.table["p_holm"] > 0.05).all()  # nothing survives the multiplicity of 60 trials
    assert 0.3 <= float(np.mean(pbos)) <= 0.7


def test_report_common_sample_and_ragged_nan(caplog) -> None:
    frame = _trials(2, rows=800, cols=12, edge=0.1)
    frame.iloc[:50, 3] = np.nan  # a long lookback starts later
    frame.iloc[:120, 5] = np.nan
    frame["dead"] = np.nan
    with caplog.at_level(logging.INFO, logger="commodities_quant.validation"):
        report = validate_trials(frame, seed=1, **FAST)
    assert report.n_obs == 680  # the intersection of the finite rows
    assert report.first_row == 120
    assert report.n_trials == 12
    assert "dead" not in report.table.index
    assert "left out" in caplog.text


def test_report_degenerate_inputs(caplog) -> None:  # Review Focus 1 and 2
    cases = {
        "one column": _trials(3, rows=400, cols=1),
        "too few rows": _trials(4, rows=10, cols=5),
        "all flat": pd.DataFrame(np.zeros((300, 4))),
        "empty": pd.DataFrame({"a": pd.Series(dtype=float)}),
    }
    for name, frame in cases.items():
        report = validate_trials(frame, **FAST)
        assert report.verdict == "inconclusive", name
        assert math.isnan(report.dsr.dsr), name
        assert math.isnan(report.pbo.pbo), name
        assert math.isnan(report.spa.p_consistent), name
        assert math.isnan(report.ci.sharpe), name
    flat_mixed = _trials(5, rows=600, cols=8, edge=0.1)
    flat_mixed["flat"] = 0.0
    assert validate_trials(flat_mixed, **FAST).n_trials == 8


def test_report_table_matches_the_pieces() -> None:
    frame = _trials(6, rows=900, cols=15, edge=0.1)
    report = validate_trials(frame, seed=2, **FAST)
    sr = frame.mean() / frame.std()
    np.testing.assert_allclose(report.table["annual_sharpe"], sr * math.sqrt(252), rtol=1e-12)
    np.testing.assert_allclose(report.table["pvalue"], 1 - report.table["psr"], atol=1e-12)
    assert (report.table["p_holm"] >= report.table["pvalue"] - 1e-12).all()
    assert (report.table["p_bhy"] >= report.table["p_holm"].min() - 1e-12).all()
    assert report.dsr.annual_sharpe == pytest.approx(report.table["annual_sharpe"].max())
    assert report.ci.sharpe == pytest.approx(report.table["annual_sharpe"].max())


def test_report_deterministic_and_seed_sensitive() -> None:
    frame = _trials(7, rows=700, cols=10, edge=0.08)
    a, b = validate_trials(frame, seed=3, **FAST), validate_trials(frame, seed=3, **FAST)
    pd.testing.assert_frame_equal(a.table, b.table)
    assert a.spa == b.spa
    np.testing.assert_array_equal(a.ci.sharpe_samples, b.ci.sharpe_samples)
    other = validate_trials(frame, seed=4, **FAST)
    assert not np.array_equal(a.ci.sharpe_samples, other.ci.sharpe_samples)


def test_report_n_trials_override_lowers_dsr() -> None:
    frame = _trials(8, rows=900, cols=10, edge=0.1)
    base = validate_trials(frame, seed=1, **FAST)
    many = validate_trials(frame, n_trials=5000, seed=1, **FAST)
    assert many.dsr.n_trials == 5000
    assert many.dsr.dsr < base.dsr.dsr
    assert many.n_trials == 10  # the report counts the columns it tested


def test_report_on_a_sweep_keeps_the_grid_labels() -> None:
    panel = asset_panel(synthetic_frames(6, 1500, seed=8, drift=0.0002))
    rets = sweep_returns(panel, lookbacks=(21, 63, 126), skips=(0, 5), vol_windows=(20, 60), device="cpu")
    report = validate_trials(rets, seed=1, **FAST)
    assert list(report.table.index.names) == ["lookback", "skip", "vol_window"]
    assert report.best in set(report.table.index)
    assert report.n_obs == int(rets.notna().all(axis=1).sum())  # the common sample: the longest lookback starts last
    assert report.n_obs < len(rets)
    assert report.verdict in {"robust", "overfit", "inconclusive"}


@pytest.mark.parametrize(
    ("dsr", "pbo", "p", "expected"),
    [
        (0.99, 0.10, 0.01, "robust"),
        (0.50, 0.70, 0.40, "overfit"),
        (0.99, 0.70, 0.40, "inconclusive"),
        (0.99, 0.10, 0.20, "inconclusive"),
        (0.95, 0.50, 0.05, "inconclusive"),  # DSR >= 0.95 holds; PBO < 0.5 and p < 0.05 are strict
        (0.949, 0.50, 0.05, "overfit"),  # none holds at the boundary
        (math.nan, 0.10, 0.01, "inconclusive"),
    ],
)
def test_verdict_rules(dsr, pbo, p, expected) -> None:
    assert _verdict(dsr, pbo, p) == expected


def test_validation_gpu_default_recorded() -> None:
    # 2026-12-24, RTX 5060 Ti: bootstrap_ci x3.1 to x3.9, but a new process pays 0.5 to 0.8 s for its first GPU call, so
    # the GPU breaks even near 10^7 resampled values (rows x replicates).
    assert validation.VALIDATION_GPU_PAYS is True
    assert validation.VALIDATION_GPU_MIN_CELLS == 10_000_000


def _requested(monkeypatch) -> list[str]:
    """Record the devices asked for; everything is computed on the CPU."""
    seen: list[str] = []

    def fake(device: str = "auto"):
        seen.append(device)
        return np

    monkeypatch.setattr(validation, "array_module", fake)
    return seen


def test_bootstrap_ci_default_device_depends_on_the_size(monkeypatch) -> None:
    seen = _requested(monkeypatch)
    returns = np.random.default_rng(0).normal(0.0, 0.01, 100)
    monkeypatch.setattr(validation, "VALIDATION_GPU_MIN_CELLS", 2000)
    bootstrap_ci(returns, n_boot=19)
    bootstrap_ci(returns, n_boot=20)
    bootstrap_ci(returns, n_boot=19, device="gpu")  # an explicit device always wins
    bootstrap_ci(returns, n_boot=20, device="cpu")
    monkeypatch.setattr(validation, "VALIDATION_GPU_PAYS", False)
    bootstrap_ci(returns, n_boot=20)
    assert seen == ["cpu", "auto", "gpu", "cpu", "cpu"]


def test_reality_check_and_pbo_default_to_the_cpu(monkeypatch) -> None:
    seen = _requested(monkeypatch)
    monkeypatch.setattr(validation, "VALIDATION_GPU_MIN_CELLS", 1)
    frame = pd.DataFrame(np.random.default_rng(0).normal(0.0, 0.01, (100, 4)))
    reality_check(frame, n_boot=20)
    pbo(frame, n_blocks=4)
    reality_check(frame, n_boot=20, device="gpu")
    pbo(frame, n_blocks=4, device="gpu")
    assert seen == ["cpu", "cpu", "gpu", "gpu"]


def test_validate_trials_passes_the_device_to_every_routine(monkeypatch) -> None:
    seen = _requested(monkeypatch)
    validate_trials(_trials(0, rows=100, cols=4), n_boot=20, n_blocks=4, device="gpu")
    assert seen == ["gpu", "gpu", "gpu"]

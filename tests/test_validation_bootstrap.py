"""Validation: stationary bootstrap, Reality Check / SPA, bootstrap intervals."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError, gpu_available
from commodities_quant.validation import (
    BootstrapCI,
    SPAResult,
    _boot_means,
    _rows,
    bootstrap_ci,
    reality_check,
    stationary_indices,
)


def _noise(seed: int, rows: int, cols: int, edge: dict[int, float] | None = None) -> pd.DataFrame:
    x = np.random.default_rng(seed).normal(0.0, 0.01, size=(rows, cols))
    for col, mean_in_sigmas in (edge or {}).items():
        x[:, col] += mean_in_sigmas * 0.01
    return pd.DataFrame(x, columns=[f"s{i}" for i in range(cols)])


# --- the stationary bootstrap ------------------------------------------------------------------------------------


def test_indices_range_dtype_and_seed() -> None:
    idx = stationary_indices(300, 50, 8, seed=3)
    assert idx.shape == (50, 300)
    assert idx.dtype == np.int64
    assert idx.min() >= 0
    assert idx.max() < 300
    np.testing.assert_array_equal(idx, stationary_indices(300, 50, 8, seed=3))
    assert not np.array_equal(idx, stationary_indices(300, 50, 8, seed=4))


def test_indices_mean_block_length() -> None:
    n, mean_block = 2000, 10
    idx = stationary_indices(n, 400, mean_block, seed=5)
    cont = (idx[:, 1:] == (idx[:, :-1] + 1) % n).mean()  # a step continues the block with prob 1 - p + p / n
    p_hat = (1 - cont) / (1 - 1 / n)
    assert 1 / p_hat == pytest.approx(mean_block, rel=0.10)


def test_rows_depend_only_on_their_replicate_number() -> None:
    """Chunk and worker invariance: replicate b is a function of (seed, b), not of the others drawn with it."""
    full = stationary_indices(120, 12, 5, seed=9)
    np.testing.assert_array_equal(_rows(9, 3, 7, 120, 5), full[3:7])
    np.testing.assert_array_equal(_rows(9, 11, 12, 120, 5), full[11:12])


def test_block_of_one_is_iid() -> None:
    idx = stationary_indices(400, 200, 1, seed=2)
    cont = (idx[:, 1:] == (idx[:, :-1] + 1) % 400).mean()
    assert cont == pytest.approx(1 / 400, abs=0.002)  # no block structure: only chance repeats


def test_count_matrix_mean_equals_gather() -> None:
    x = np.random.default_rng(1).normal(size=(150, 4))
    got = _boot_means(x, 40, 6, seed=7, xp=np, max_bytes=2**28)
    idx = stationary_indices(150, 40, 6, seed=7)
    ref = np.stack([x[i].mean(axis=0) for i in idx])
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)


def test_boot_means_chunking_invariant() -> None:  # Review Focus 4
    x = np.random.default_rng(2).normal(size=(200, 3))
    one = _boot_means(x, 64, 7, seed=1, xp=np, max_bytes=2**28)
    many = _boot_means(x, 64, 7, seed=1, xp=np, max_bytes=2000)  # a handful of replicates per chunk
    np.testing.assert_allclose(one, many, rtol=0, atol=1e-14)  # BLAS may group rows differently: rounding only


# --- Reality Check and SPA -----------------------------------------------------------------------------------------


def _reference(d: np.ndarray, idx: np.ndarray) -> dict[str, float]:
    """RC and SPA by plain loops over the same resamples (Hansen 2005, White 2000)."""
    n = d.shape[0]
    dbar = d.mean(axis=0)
    boot = np.array([d[i].mean(axis=0) for i in idx])
    z = math.sqrt(n) * (boot - dbar)
    omega = z.std(axis=0, ddof=1)
    v = math.sqrt(n) * dbar
    out = {"statistic_rc": v.max(), "pvalue_rc": float(np.mean(z.max(axis=1) >= v.max()))}
    t = float(max((v / omega).max(), 0.0))
    out["statistic_spa"] = t
    c = math.sqrt(2 * math.log(math.log(n)))
    gl = np.maximum(dbar, 0.0)
    gc = np.where(v / omega >= -c, dbar, 0.0)
    for name, g in (("p_lower", gl), ("p_consistent", gc), ("p_upper", dbar)):
        zs = (z + math.sqrt(n) * (dbar - g)) / omega
        stat = np.maximum(zs.max(axis=1), 0.0)
        out[name] = float(np.mean(stat > t))
    return out


@pytest.mark.parametrize("edge", [{}, {2: 0.25}])
def test_reality_check_equals_loop_reference(edge) -> None:
    frame = _noise(3, 180, 6, edge)
    got = reality_check(frame, n_boot=300, mean_block=6, seed=4, device="cpu")
    ref = _reference(frame.to_numpy(), stationary_indices(180, 300, 6, seed=4))
    for name, value in ref.items():
        assert getattr(got, name) == pytest.approx(value, abs=1e-10), name
    assert isinstance(got, SPAResult)
    assert (got.n_boot, got.mean_block, got.n_obs, got.n_trials) == (300, 6, 180, 6)


def test_reality_check_benchmark_shifts_the_differential() -> None:
    frame = _noise(5, 200, 4, {1: 0.3})
    bench = pd.Series(np.full(200, 0.003))
    got = reality_check(frame, benchmark=bench, n_boot=300, mean_block=5, seed=1, device="cpu")
    ref = _reference(frame.to_numpy() - 0.003, stationary_indices(200, 300, 5, seed=1))
    assert got.statistic_spa == pytest.approx(ref["statistic_spa"], abs=1e-10)
    assert got.p_consistent == pytest.approx(ref["p_consistent"], abs=1e-10)


def test_spa_best_and_ordering() -> None:
    for seed in range(20):
        r = reality_check(_noise(seed, 150, 8, {5: 0.1}), n_boot=200, seed=seed, device="cpu")
        assert r.p_lower <= r.p_consistent <= r.p_upper
        assert r.p_lower >= 0.0
        assert r.p_upper <= 1.0
    r = reality_check(_noise(0, 300, 8, {5: 0.4}), n_boot=200, seed=1, device="cpu")
    assert r.best == "s5"


def test_reality_check_size_and_power() -> None:
    rejects = sum(
        reality_check(_noise(100 + i, 250, 30), n_boot=300, seed=i, device="cpu").pvalue_rc < 0.05 for i in range(40)
    )
    assert rejects / 40 <= 0.12  # nominal 0.05: the test must not call noise a discovery
    edge = reality_check(_noise(7, 500, 30, {3: 0.2}), n_boot=1000, seed=2, device="cpu")
    assert edge.p_consistent < 0.05
    assert edge.pvalue_rc < 0.05
    assert edge.best == "s3"


def test_reality_check_chunking_invariant() -> None:  # Review Focus 4
    frame = _noise(8, 160, 5, {0: 0.2})
    one = reality_check(frame, n_boot=250, mean_block=5, seed=2, device="cpu")
    many = reality_check(frame, n_boot=250, mean_block=5, seed=2, device="cpu", max_bytes=3000)
    for name in ("statistic_rc", "statistic_spa", "pvalue_rc", "p_lower", "p_consistent", "p_upper"):
        assert getattr(one, name) == pytest.approx(getattr(many, name), abs=1e-9), name
    assert one.best == many.best


@pytest.mark.parametrize("edge", [{0: 0.18}, {}, {0: 0.1}])
def test_spa_p_value_close_to_arch(edge) -> None:
    arch_mc = pytest.importorskip("arch.bootstrap")
    frame = _noise(11, 500, 10, edge)
    ours = reality_check(frame, n_boot=4000, mean_block=8, seed=3, device="cpu")
    theirs = arch_mc.SPA(
        np.zeros(500), -frame.to_numpy(), block_size=8, reps=4000, bootstrap="stationary", studentize=True, seed=3
    )
    theirs.compute()
    for ours_p, key in ((ours.p_lower, "lower"), (ours.p_consistent, "consistent"), (ours.p_upper, "upper")):
        assert ours_p == pytest.approx(float(theirs.pvalues[key]), abs=0.07), (
            key
        )  # a different studentisation: approximate


def test_reality_check_degenerate_inputs(caplog) -> None:
    one_row = reality_check(pd.DataFrame({"a": [0.01]}), n_boot=50, device="cpu")
    assert math.isnan(one_row.p_consistent)
    flat = reality_check(pd.DataFrame(np.zeros((100, 3))), n_boot=50, device="cpu")
    assert math.isnan(flat.p_consistent)
    assert flat.n_trials == 0
    mixed = _noise(1, 120, 3)
    mixed["flat"] = 0.0
    got = reality_check(mixed, n_boot=100, seed=1, device="cpu")
    assert got.n_trials == 3
    assert np.isfinite(got.p_consistent)
    ragged = _noise(2, 120, 3)
    ragged.iloc[:30, 1] = np.nan
    assert reality_check(ragged, n_boot=100, seed=1, device="cpu").n_obs == 90  # the common sample


def test_reality_check_invalid_arguments() -> None:
    frame = _noise(1, 100, 3)
    with pytest.raises(ConfigError, match="n_boot"):
        reality_check(frame, n_boot=0)
    with pytest.raises(ConfigError, match="mean_block"):
        reality_check(frame, mean_block=0)
    with pytest.raises(ConfigError, match="benchmark"):
        reality_check(frame, benchmark=np.zeros(99))


@pytest.mark.skipif(not gpu_available(), reason="no usable CUDA device")
def test_reality_check_device_parity() -> None:
    frame = _noise(9, 400, 20, {4: 0.2})
    cpu = reality_check(frame, n_boot=500, seed=1, device="cpu")
    gpu = reality_check(frame, n_boot=500, seed=1, device="gpu")
    for name in ("statistic_rc", "statistic_spa", "pvalue_rc", "p_lower", "p_consistent", "p_upper"):
        assert getattr(gpu, name) == pytest.approx(getattr(cpu, name), rel=1e-8, abs=1e-12), name


# --- bootstrap intervals -------------------------------------------------------------------------------------------


def _drawdown(r: np.ndarray) -> float:
    cum = np.cumsum(r)
    return float((np.maximum(np.maximum.accumulate(cum), 0.0) - cum).max())


def test_bootstrap_ci_point_values_and_shape() -> None:
    r = pd.Series(np.random.default_rng(1).normal(0.0006, 0.01, 750))
    ci = bootstrap_ci(r, n_boot=500, seed=2, device="cpu")
    assert isinstance(ci, BootstrapCI)
    assert ci.sharpe == pytest.approx(r.mean() / r.std() * math.sqrt(252), rel=1e-12)
    assert ci.max_drawdown == pytest.approx(_drawdown(r.to_numpy()), rel=1e-12)
    assert ci.sharpe_samples.shape == (500,)
    assert ci.dd_samples.shape == (500,)
    assert ci.sharpe_lo < ci.sharpe < ci.sharpe_hi
    assert 0 <= ci.dd_lo <= ci.dd_hi
    assert (ci.level, ci.n_boot, ci.n_obs) == (0.95, 500, 750)
    assert (ci.dd_samples >= 0).all()


def test_bootstrap_ci_resample_statistics_equal_a_loop() -> None:
    r = np.random.default_rng(3).normal(0.0005, 0.01, 200)
    ci = bootstrap_ci(pd.Series(r), n_boot=60, mean_block=6, seed=5, device="cpu")
    idx = stationary_indices(200, 60, 6, seed=5)
    sharpe = [r[i].mean() / r[i].std(ddof=1) * math.sqrt(252) for i in idx]
    dd = [_drawdown(r[i]) for i in idx]
    np.testing.assert_allclose(ci.sharpe_samples, sharpe, rtol=1e-9)
    np.testing.assert_allclose(ci.dd_samples, dd, rtol=1e-9, atol=1e-12)


def test_bootstrap_ci_coverage() -> None:
    true_sharpe = 0.05 * math.sqrt(252) / 1.0  # mean 0.0005 over sd 0.01 per day
    hits = 0
    for i in range(150):
        r = pd.Series(np.random.default_rng(1000 + i).normal(0.0005, 0.01, 750))
        ci = bootstrap_ci(r, n_boot=300, level=0.90, seed=i, device="cpu")
        hits += ci.sharpe_lo <= true_sharpe <= ci.sharpe_hi
    assert 0.78 <= hits / 150 <= 0.97  # nominal 0.90


def test_bootstrap_ci_wider_with_less_data_and_higher_level() -> None:
    rng = np.random.default_rng(4)
    r = pd.Series(rng.normal(0.0005, 0.01, 1000))
    short = bootstrap_ci(r.iloc[:200], n_boot=400, seed=1, device="cpu")
    long = bootstrap_ci(r, n_boot=400, seed=1, device="cpu")
    assert short.sharpe_hi - short.sharpe_lo > long.sharpe_hi - long.sharpe_lo
    wide = bootstrap_ci(r, n_boot=400, level=0.99, seed=1, device="cpu")
    assert wide.sharpe_hi - wide.sharpe_lo > long.sharpe_hi - long.sharpe_lo


def test_bootstrap_ci_chunking_and_seed() -> None:
    r = pd.Series(np.random.default_rng(6).normal(0.0004, 0.01, 300))
    a = bootstrap_ci(r, n_boot=200, seed=3, device="cpu")
    b = bootstrap_ci(r, n_boot=200, seed=3, device="cpu", max_bytes=4000)
    np.testing.assert_allclose(a.sharpe_samples, b.sharpe_samples, rtol=1e-12)
    np.testing.assert_array_equal(a.dd_samples, b.dd_samples)
    assert not np.array_equal(a.sharpe_samples, bootstrap_ci(r, n_boot=200, seed=4, device="cpu").sharpe_samples)


def test_bootstrap_ci_degenerate_and_invalid(caplog) -> None:
    flat = bootstrap_ci(pd.Series(np.zeros(100)), n_boot=50, device="cpu")
    assert math.isnan(flat.sharpe)
    assert math.isnan(flat.sharpe_lo)
    short = bootstrap_ci(pd.Series([0.01, np.nan]), n_boot=50, device="cpu")
    assert math.isnan(short.sharpe)
    nan_in = pd.Series(np.random.default_rng(0).normal(0.0005, 0.01, 200))
    nan_in.iloc[5] = np.nan
    assert bootstrap_ci(nan_in, n_boot=50, device="cpu").n_obs == 199
    with pytest.raises(ConfigError, match="level"):
        bootstrap_ci(nan_in, level=1.0)
    with pytest.raises(ConfigError, match="n_boot"):
        bootstrap_ci(nan_in, n_boot=0)
    with pytest.raises(ConfigError, match="mean_block"):
        bootstrap_ci(nan_in, mean_block=0)


@pytest.mark.skipif(not gpu_available(), reason="no usable CUDA device")
def test_bootstrap_ci_device_parity() -> None:
    r = pd.Series(np.random.default_rng(8).normal(0.0004, 0.01, 800))
    cpu = bootstrap_ci(r, n_boot=400, seed=2, device="cpu")
    gpu = bootstrap_ci(r, n_boot=400, seed=2, device="gpu")
    np.testing.assert_allclose(gpu.sharpe_samples, cpu.sharpe_samples, rtol=1e-8)
    np.testing.assert_allclose(gpu.dd_samples, cpu.dd_samples, rtol=1e-8, atol=1e-12)


# --- review fixes: losers, block length, seed --------------------------------------------------------------------------


def test_spa_all_losers_is_not_significant() -> None:
    """Every trial loses: no evidence against H0, p must be large (arch gives about 0.8), never 0."""
    x = np.random.default_rng(0).normal(-0.002, 0.01, size=(500, 5))
    res = reality_check(pd.DataFrame(x), n_boot=2000, mean_block=8, seed=1, device="cpu")
    assert res.statistic_spa == 0.0
    assert res.p_lower > 0.5
    assert res.p_consistent > 0.5
    assert res.p_upper > 0.5


def test_block_longer_than_the_sample_is_clamped() -> None:
    x = pd.DataFrame(np.random.default_rng(1).normal(0.0, 0.01, size=(50, 3)))
    res = reality_check(x, n_boot=500, mean_block=10_000, seed=1, device="cpu")
    assert res.mean_block <= 25
    assert res.p_consistent > 0.05  # noise: the huge block must not manufacture significance
    ci = bootstrap_ci(x[0], n_boot=500, mean_block=10_000, seed=1, device="cpu")
    assert ci.mean_block <= 25
    assert ci.sharpe_hi > ci.sharpe_lo


def test_negative_seed_is_a_config_error() -> None:
    x = pd.DataFrame(np.random.default_rng(2).normal(0.0, 0.01, size=(300, 4)))
    with pytest.raises(ConfigError, match="seed"):
        reality_check(x, n_boot=50, seed=-1, device="cpu")
    with pytest.raises(ConfigError, match="seed"):
        bootstrap_ci(x[0], n_boot=50, seed=-1, device="cpu")


def test_constant_nonzero_series_has_no_ci() -> None:
    ci = bootstrap_ci(np.full(600, 0.003), n_boot=50, device="cpu")
    assert math.isnan(ci.sharpe)

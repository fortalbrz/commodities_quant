"""Validation: probability of backtest overfitting (CSCV) and purged splits."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError, gpu_available
from commodities_quant.validation import PBOResult, Split, pbo, purged_kfold, walk_forward


def _noise(seed: int, rows: int, cols: int, edge: dict[int, float] | None = None) -> pd.DataFrame:
    x = np.random.default_rng(seed).normal(0.0, 0.01, size=(rows, cols))
    for col, mean_in_sigmas in (edge or {}).items():
        x[:, col] += mean_in_sigmas * 0.01
    return pd.DataFrame(x, columns=[f"s{i}" for i in range(cols)])


def _sharpe(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=0) / x.std(axis=0, ddof=1)


def _bruteforce(values: np.ndarray, n_blocks: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CSCV by explicit loops over the combinations: logits, in-sample and out-of-sample Sharpe of the selected trial."""
    n, k = values.shape
    m = n // n_blocks
    blocks = [values[i * m : (i + 1) * m] for i in range(n_blocks)]
    logits, ins, oos = [], [], []
    for chosen in itertools.combinations(range(n_blocks), n_blocks // 2):
        rest = [b for b in range(n_blocks) if b not in chosen]
        train = np.concatenate([blocks[b] for b in chosen])
        test = np.concatenate([blocks[b] for b in rest])
        sel = int(np.argmax(_sharpe(train)))
        test_sharpe = _sharpe(test)
        rank = pd.Series(test_sharpe).rank(method="average")[sel]  # ascending: 1 = worst, ties share the mean rank
        omega = rank / (k + 1)
        logits.append(math.log(omega / (1 - omega)))
        ins.append(_sharpe(train)[sel])
        oos.append(test_sharpe[sel])
    return np.array(logits), np.array(ins), np.array(oos)


def test_pbo_matches_bruteforce_loop() -> None:
    frame = _noise(1, 8 * 60, 6, {2: 0.05})
    got = pbo(frame, n_blocks=8, device="cpu")
    logits, ins, oos = _bruteforce(frame.to_numpy(), 8)
    np.testing.assert_allclose(got.logits, logits, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(got.is_sharpe, ins, rtol=1e-9)
    np.testing.assert_allclose(got.oos_sharpe, oos, rtol=1e-9)
    assert got.pbo == pytest.approx(float(np.mean(logits <= 0)))
    assert got.prob_loss == pytest.approx(float(np.mean(oos < 0)))
    assert isinstance(got, PBOResult)


def test_pbo_combination_count() -> None:
    got = pbo(_noise(2, 16 * 20, 4), n_blocks=16, device="cpu")
    assert got.n_combinations == math.comb(16, 8)
    assert len(got.logits) == len(got.is_sharpe) == len(got.oos_sharpe) == 12870
    assert (got.n_blocks, got.n_trials) == (16, 4)


def test_pbo_noise_is_near_half() -> None:
    got = pbo(_noise(3, 1600, 40), n_blocks=16, device="cpu")
    assert 0.35 <= got.pbo <= 0.65  # no trial has skill: the in-sample winner is a coin toss out of sample


def test_pbo_planted_edge_is_low() -> None:
    got = pbo(_noise(4, 1600, 30, {7: 0.2}), n_blocks=16, device="cpu")
    assert got.pbo < 0.1
    assert got.prob_loss == 0.0
    assert np.median(got.oos_sharpe) > 0


def test_pbo_scale_invariant_and_deterministic() -> None:
    frame = _noise(5, 800, 10, {1: 0.05})
    a = pbo(frame, n_blocks=8, device="cpu")
    b = pbo(frame * 100.0, n_blocks=8, device="cpu")
    np.testing.assert_allclose(a.logits, b.logits, atol=1e-9)
    assert a.pbo == b.pbo
    np.testing.assert_array_equal(a.logits, pbo(frame, n_blocks=8, device="cpu").logits)


def test_pbo_trims_leading_rows() -> None:
    frame = _noise(6, 8 * 50 + 3, 5)
    full = pbo(frame, n_blocks=8, device="cpu")
    trimmed = pbo(frame.iloc[3:], n_blocks=8, device="cpu")
    np.testing.assert_allclose(full.logits, trimmed.logits, atol=1e-12)


def test_pbo_ties_and_flat_columns() -> None:  # Review Focus 2 and 3
    frame = _noise(7, 8 * 60, 5)
    frame["dup"] = frame["s0"]  # identical trials tie in every rank
    frame["flat"] = 0.0
    got = pbo(frame, n_blocks=8, device="cpu")
    assert got.n_trials == 6  # the flat column is left out
    assert 0.0 <= got.pbo <= 1.0
    assert np.isfinite(got.logits).all()
    logits, _, _ = _bruteforce(frame.drop(columns="flat").to_numpy(), 8)
    np.testing.assert_allclose(got.logits, logits, rtol=1e-9, atol=1e-12)  # average ranks for the tied pair


def test_pbo_short_or_single_trial_is_nan(caplog) -> None:  # Review Focus 1
    one = pbo(_noise(8, 400, 1), n_blocks=8, device="cpu")
    assert math.isnan(one.pbo)
    assert one.logits.size == 0
    short = pbo(_noise(9, 10, 5), n_blocks=8, device="cpu")
    assert math.isnan(short.pbo)
    assert "pbo" in caplog.text


def test_pbo_invalid_blocks() -> None:
    frame = _noise(10, 400, 4)
    for bad in (3, 7, 2, 22):
        with pytest.raises(ConfigError, match="n_blocks"):
            pbo(frame, n_blocks=bad)


@pytest.mark.skipif(not gpu_available(), reason="no usable CUDA device")
def test_pbo_device_parity() -> None:
    frame = _noise(11, 800, 25, {3: 0.05})
    cpu, gpu = pbo(frame, n_blocks=12, device="cpu"), pbo(frame, n_blocks=12, device="gpu")
    np.testing.assert_allclose(gpu.logits, cpu.logits, atol=1e-9)
    assert gpu.pbo == cpu.pbo


# --- purged splits ---------------------------------------------------------------------------------------------------


def test_kfold_without_purge_partitions() -> None:
    splits = purged_kfold(103, n_splits=5)
    assert len(splits) == 5
    tests = np.concatenate([sp.test for sp in splits])
    np.testing.assert_array_equal(np.sort(tests), np.arange(103))
    for sp in splits:
        np.testing.assert_array_equal(np.sort(np.concatenate([sp.train, sp.test])), np.arange(103))
        assert abs(len(sp.test) - 103 / 5) < 1
    assert isinstance(splits[0], Split)


def _excluded(n: int, k: int, horizon: int, embargo: int, fold: int) -> tuple[np.ndarray, np.ndarray]:
    sp = purged_kfold(n, k, horizon, embargo)[fold]
    a, b = int(sp.test[0]), int(sp.test[-1])
    gone = np.arange(max(a - horizon, 0), min(b + horizon + embargo, n - 1) + 1)
    return sp.train, gone


@pytest.mark.parametrize(
    ("horizon", "embargo", "fold", "first_cut", "last_cut"),
    [(3, 5, 2, 37, 67), (6, 2, 2, 34, 67), (3, 5, 0, 0, 27), (3, 5, 4, 77, 99), (0, 0, 2, 40, 59)],
)
def test_kfold_excluded_rows_exact(horizon, embargo, fold, first_cut, last_cut) -> None:
    train, gone = _excluded(100, 5, horizon, embargo, fold)
    assert gone[0] == first_cut
    assert gone[-1] == last_cut
    np.testing.assert_array_equal(train, np.setdiff1d(np.arange(100), gone))


def test_kfold_no_label_overlap_for_random_settings() -> None:
    rng = np.random.default_rng(3)
    for _ in range(30):
        n, k = int(rng.integers(40, 300)), int(rng.integers(2, 9))
        h, e = int(rng.integers(0, 8)), int(rng.integers(0, 8))
        for sp in purged_kfold(n, k, h, e):
            a, b = int(sp.test[0]), int(sp.test[-1])
            for i in sp.train:  # a train label [i, i + h] never touches a test label span [a, b + h]
                assert i + h < a or i > b + h
            assert not np.intersect1d(sp.train, sp.test).size
            after = sp.train[sp.train > b]
            assert after.size == 0 or after.min() > b + h + e


def test_walk_forward_rolling_order_and_purge() -> None:
    splits = walk_forward(100, train_size=40, test_size=10, horizon=3)
    assert [int(sp.test[0]) for sp in splits] == [40, 50, 60, 70, 80, 90]
    for sp in splits:
        start = int(sp.test[0])
        assert int(sp.train[-1]) == start - 3 - 1  # the last `horizon` train rows are purged
        assert int(sp.train[0]) == start - 40  # a rolling window of 40 rows ending at the test start
        assert len(sp.test) == 10
        assert sp.train.max() < sp.test.min()


def test_walk_forward_expanding_and_step() -> None:
    splits = walk_forward(100, 30, 10, step=20, expanding=True)
    assert [int(sp.test[0]) for sp in splits] == [30, 50, 70, 90]
    assert all(int(sp.train[0]) == 0 for sp in splits)
    assert [len(sp.train) for sp in splits] == [30, 50, 70, 90]
    last = walk_forward(100, 40, 10)[-1]
    assert int(last.test[-1]) == 99  # the last window ends exactly at the sample's end


def test_splits_are_sorted_int64() -> None:
    for sp in [*purged_kfold(60, 4, 2, 2), *walk_forward(60, 20, 5, horizon=1)]:
        assert sp.train.dtype == np.int64
        assert sp.test.dtype == np.int64
        assert (np.diff(sp.train) > 0).all()
        assert (np.diff(sp.test) > 0).all()


def test_splits_invalid_arguments() -> None:
    for kwargs in ({"n_splits": 1}, {"n_splits": 200}, {"horizon": -1}, {"embargo": -1}):
        with pytest.raises(ConfigError):
            purged_kfold(100, **kwargs)
    for train, test, step, horizon in (
        (0, 5, None, 0),
        (10, 0, None, 0),
        (10, 5, 0, 0),
        (10, 5, None, 10),
        (98, 5, None, 0),  # the first window does not fit
    ):
        with pytest.raises(ConfigError):
            walk_forward(100, train, test, step=step, horizon=horizon)


def test_embargo_starts_after_the_test_labels_end() -> None:
    """Lopez de Prado: the embargo follows the last test label (b + horizon), it does not overlap the purge."""
    base = purged_kfold(100, 5, horizon=10)
    more = purged_kfold(100, 5, horizon=10, embargo=5)
    assert len(more[1].train) == len(base[1].train) - 5
    assert int(more[1].train[more[1].train > 39].min()) == 39 + 10 + 5 + 1  # fold 2 is rows 20..39

"""Regimes: a Gaussian hidden Markov model filtered forward, and a CUSUM change-point detector."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.regime import RegimeResult, cusum, hmm_filter

MEANS, SIGMAS = (0.0005, -0.001), (0.005, 0.02)
STAY = (0.98, 0.95)


def _simulate(n: int = 5000, seed: int = 0) -> tuple[pd.Series, np.ndarray]:
    rng = np.random.default_rng(seed)
    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        state[t] = state[t - 1] if rng.random() < STAY[state[t - 1]] else 1 - state[t - 1]
    x = np.array(MEANS)[state] + np.array(SIGMAS)[state] * rng.standard_normal(n)
    return pd.Series(x, index=pd.bdate_range("2005-01-03", periods=n)), state


def test_hmm_recovers_the_simulated_parameters() -> None:
    x, _ = _simulate()
    res = hmm_filter(x, n_states=2, fit_rows=3500)
    assert isinstance(res, RegimeResult)
    np.testing.assert_allclose(res.sigmas, SIGMAS, rtol=0.15)  # state 0 is the calm one
    np.testing.assert_allclose(res.means, MEANS, atol=0.0012)
    np.testing.assert_allclose(np.diag(res.trans), STAY, atol=0.03)
    np.testing.assert_allclose(res.trans.sum(axis=1), 1.0)


def test_filtered_probabilities_track_the_true_state_out_of_sample() -> None:
    x, state = _simulate(seed=1)
    res = hmm_filter(x, fit_rows=3500)
    assert np.allclose(res.prob.sum(axis=1), 1.0)
    late = slice(3500, None)
    guess = res.prob.iloc[late].to_numpy().argmax(axis=1)
    assert (guess == state[late]).mean() > 0.85
    assert res.in_sample.iloc[:3500].all()
    assert not res.in_sample.iloc[3500:].any()


def test_filtering_uses_no_future_rows() -> None:
    x, _ = _simulate(n=4200, seed=2)
    full = hmm_filter(x, fit_rows=3000)
    short = hmm_filter(x.iloc[:3600], fit_rows=3000)
    pd.testing.assert_frame_equal(full.prob.iloc[:3600], short.prob)  # rows after t never change the probability at t


def test_hmm_tolerates_nan_and_short_input(caplog) -> None:
    x, _ = _simulate(n=1500, seed=3)
    x.iloc[100:110] = np.nan
    res = hmm_filter(x, fit_rows=1000)
    assert np.isfinite(res.prob.to_numpy()).all()
    tiny = hmm_filter(x.iloc[:30], fit_rows=100)  # shorter than the fit window
    assert tiny.prob.isna().all().all()
    assert "regime" in caplog.text


def test_hmm_argument_errors() -> None:
    x, _ = _simulate(n=400)
    for kwargs in ({"n_states": 1}, {"n_states": 9}, {"fit_rows": 5}, {"n_iter": 0}):
        with pytest.raises(ConfigError):
            hmm_filter(x, **kwargs)


def test_cusum_flags_a_planted_shift_quickly_and_rarely_otherwise() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 0.01, 800)
    x[500:] += 0.02  # a two-sigma level shift
    out = cusum(pd.Series(x), k=0.5, h=5.0)
    flags = out["signal"]
    first = int(np.flatnonzero((flags != 0).to_numpy() & (np.arange(800) >= 500))[0])
    assert first - 500 <= 15
    assert flags.iloc[500 + first - 500] == 1
    noise_alarms = [
        int((cusum(pd.Series(np.random.default_rng(s).normal(0, 0.01, 250)))["signal"] != 0).sum()) for s in range(5)
    ]
    assert max(noise_alarms) <= 1


def test_cusum_uses_only_past_statistics() -> None:
    x = pd.Series(np.random.default_rng(1).normal(0, 0.01, 400))
    full, short = cusum(x), cusum(x.iloc[:300])
    pd.testing.assert_frame_equal(full.iloc[:300], short)
    with pytest.raises(ConfigError):
        cusum(x, k=-1.0)


def test_hmm_state_does_not_collapse_onto_exact_zero_returns() -> None:
    """Unchanged-settlement days (return exactly 0) must not become a zero-variance 'calm' state (review fix)."""
    rng = np.random.default_rng(4)
    x = rng.normal(0.0, 0.01, 4000)
    x[rng.random(4000) < 0.05] = 0.0
    res = hmm_filter(pd.Series(x, index=pd.bdate_range("2005-01-03", periods=4000)), n_states=3, fit_rows=3000)
    assert res.sigmas.min() > 0.05 * x.std()

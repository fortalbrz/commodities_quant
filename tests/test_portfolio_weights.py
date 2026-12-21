"""Shrunk covariance and risk weights: Ledoit-Wolf, inverse volatility, risk parity (ERC), hierarchical risk parity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.panel import asset_panel
from commodities_quant.portfolio import covariance_at, hrp, hrp_order, inverse_vol, ledoit_wolf, risk_parity


def _lw_reference(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf 2004 (scaled identity) written the long way, with loops over observations."""
    t, p = x.shape
    x = x - x.mean(axis=0)  # ruff: ignore[non-augmented-assignment]
    s = x.T @ x / t
    mu = np.trace(s) / p
    d2 = np.sum((s - mu * np.eye(p)) ** 2) / p
    b2 = sum(np.sum((np.outer(r, r) - s) ** 2) for r in x) / (t * t * p)
    b2 = min(b2, d2)
    a2 = d2 - b2
    return (b2 / d2) * mu * np.eye(p) + (a2 / d2) * s, b2 / d2


def test_ledoit_wolf_matches_the_long_formula() -> None:
    x = np.random.default_rng(0).normal(size=(60, 8)) @ np.random.default_rng(1).normal(size=(8, 8))
    cov, shrink = ledoit_wolf(x)
    ref, ref_shrink = _lw_reference(x)
    np.testing.assert_allclose(cov, ref, rtol=1e-10)
    assert shrink == pytest.approx(ref_shrink)
    assert 0.0 <= shrink <= 1.0
    assert np.trace(cov) == pytest.approx(np.trace(np.cov(x.T, ddof=0)))  # the trace is kept


def test_ledoit_wolf_shrinks_more_when_observations_are_few_and_is_positive_definite() -> None:
    rng = np.random.default_rng(2)
    load = rng.normal(size=(25, 25))  # a real covariance structure, so full shrinkage is not the right answer
    few, many = rng.normal(size=(30, 25)) @ load, rng.normal(size=(3000, 25)) @ load
    c_few, s_few = ledoit_wolf(few)
    _, s_many = ledoit_wolf(many)
    assert s_few > 0.3 > s_many
    assert (
        np.linalg.eigvalsh(c_few).min() > 0
    )  # the sample covariance of 30 x 25 is nearly singular, the shrunk one is not


def test_ledoit_wolf_degenerate_inputs(caplog) -> None:
    cov, shrink = ledoit_wolf(np.random.default_rng(0).normal(size=(50, 1)))
    assert cov.shape == (1, 1)
    assert shrink == 0.0
    flat_cov, flat_shrink = ledoit_wolf(np.zeros((50, 3)))
    assert np.allclose(flat_cov, 0.0)
    assert flat_shrink == 0.0
    nan_cov, _ = ledoit_wolf(np.full((2, 3), np.nan))
    assert np.isnan(nan_cov).all()
    assert "complete row" in caplog.text
    holes = np.random.default_rng(3).normal(size=(100, 3))
    holes[5, 1] = np.nan
    assert np.isfinite(ledoit_wolf(holes)[0]).all()  # the incomplete row is dropped, not propagated


def test_covariance_at_uses_only_the_trailing_window() -> None:
    rng = np.random.default_rng(4)
    days = pd.bdate_range("2015-01-05", periods=600)
    frames = {c: pd.DataFrame({"base_date": days, "ret": rng.normal(0, 0.01, 600)}) for c in "ABC"}
    panel = asset_panel(frames)
    cov = covariance_at(panel, 400, window=252)
    future = {c: f.assign(ret=np.where(np.arange(600) > 400, 9.0, f["ret"])) for c, f in frames.items()}
    pd.testing.assert_frame_equal(cov, covariance_at(asset_panel(future), 400, window=252))
    assert list(cov.index) == ["A", "B", "C"]
    assert covariance_at(panel, 5, window=252).isna().all().all()  # not enough history
    with pytest.raises(ConfigError, match="window"):
        covariance_at(panel, 400, window=1)


def _cov(sd, corr) -> np.ndarray:
    sd = np.asarray(sd, dtype=float)
    return np.outer(sd, sd) * np.asarray(corr, dtype=float)


def test_inverse_vol_and_zero_variance_assets() -> None:
    w = inverse_vol(_cov([0.1, 0.2, 0.4], np.eye(3)))
    np.testing.assert_allclose(w, np.array([4, 2, 1]) / 7)
    w0 = inverse_vol(np.diag([0.01, 0.0, 0.04]))
    assert w0[1] == 0.0
    assert w0.sum() == pytest.approx(1.0)


def test_risk_parity_equalises_risk_contributions() -> None:
    rng = np.random.default_rng(5)
    a = rng.normal(size=(6, 6))
    cov = a @ a.T + 0.1 * np.eye(6)
    w = risk_parity(cov)
    assert w.sum() == pytest.approx(1.0)
    assert (w > 0).all()
    rc = w * (cov @ w)
    assert rc.std() / rc.mean() < 1e-6
    np.testing.assert_allclose(risk_parity(np.diag([1.0, 4.0, 9.0])), inverse_vol(np.diag([1.0, 4.0, 9.0])), rtol=1e-6)


def test_hrp_two_blocks() -> None:
    corr = np.array([[1, 0.9, 0, 0], [0.9, 1, 0, 0], [0, 0, 1, 0.9], [0, 0, 0.9, 1]])
    w = hrp(_cov([0.1, 0.1, 0.1, 0.1], corr))
    np.testing.assert_allclose(w, 0.25, atol=1e-9)
    w2 = hrp(_cov([0.1, 0.1, 0.2, 0.2], corr))  # the second block is twice as volatile
    assert w2.sum() == pytest.approx(1.0)
    assert w2[:2].sum() > w2[2:].sum()
    assert (w2 > 0).all()


def test_hrp_is_independent_of_the_asset_order() -> None:
    rng = np.random.default_rng(6)
    a = rng.normal(size=(7, 7))
    cov = a @ a.T + np.eye(7)
    perm = rng.permutation(7)
    np.testing.assert_allclose(hrp(cov)[perm], hrp(cov[np.ix_(perm, perm)]), atol=1e-9)


@pytest.mark.parametrize("fn", [inverse_vol, risk_parity, hrp])
def test_weights_edge_cases(fn) -> None:
    assert fn(np.array([[0.04]])).tolist() == [1.0]
    nan = np.full((3, 3), np.nan)
    assert np.isnan(fn(nan)).all()
    two = fn(_cov([0.1, 0.3], np.array([[1, 0.5], [0.5, 1]])))
    assert two.sum() == pytest.approx(1.0)
    series = fn(pd.DataFrame(np.diag([1.0, 2.0]), index=["a", "b"], columns=["a", "b"]))
    assert list(series.index) == ["a", "b"]


def test_hrp_order_puts_correlated_assets_next_to_each_other() -> None:
    corr = np.array([[1, 0, 0.9, 0], [0, 1, 0, 0.9], [0.9, 0, 1, 0], [0, 0.9, 0, 1]])
    order = hrp_order(_cov([0.1] * 4, corr))
    assert sorted(order) == [0, 1, 2, 3]
    pos = {a: i for i, a in enumerate(order)}
    assert abs(pos[0] - pos[2]) == 1
    assert abs(pos[1] - pos[3]) == 1
    names = pd.DataFrame(_cov([0.1] * 4, corr), index=list("abcd"), columns=list("abcd"))
    assert sorted(hrp_order(names)) == list("abcd")  # a frame gives the labels
    assert hrp_order(np.full((3, 3), np.nan)) == []

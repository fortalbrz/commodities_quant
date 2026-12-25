"""American options on futures: Bjerksund-Stensland 2002 against a tree, a quadrature of its own rule and Black-76."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from commodities_quant import option_models
from commodities_quant.option_models import baw_price, bjs_price, price_option
from commodities_quant.options import black76_price
from commodities_quant.special import norm_cdf

K = 100.0
#: Both sides of the strike; the 20 % limit of the documented claim is a node.
MONEYNESS = np.array([1 / 2.5, 1 / 2.08, 1 / 1.75, 1 / 1.4, 1 / 1.2, 1 / 1.1, 1.0, 1.1, 1.2, 1.4, 1.75, 2.08, 2.5])
#: Maturities, rates and vols lie at or next to the worst cases of a finer scan (rates by 0.25 %, vols by 1 to 5 %, trees of
#: 600 to 4000 steps; 2026-12-25).
MATURITIES = (0.14, 0.5, 1.0, 3.0)
RATES = (0.01, 0.0225, 0.0425, 0.0625, 0.095)
VOLS = (0.15, 0.30, 0.60)
STEPS = 300
#: The tree (mean of ``STEPS`` and ``STEPS + 1``) is an approximation: its own error is below 0.02 % of the strike.
TREE_NOISE = 0.02
#: Largest shortfall below the tree in per cent of the strike, over all maturities up to the key: within 20 % of the
#: money, and anywhere. The scan measured 0.150, 0.205, 0.721 near and 1.27, 2.38, 5.12 anywhere. The worst cases lie
#: before the exercise trigger, most of them at a vol of 60 %.
NEAR_THE_MONEY = {0.5: 0.16, 1.0: 0.21, 3.0: 0.73}
ANYWHERE = {0.5: 1.3, 1.0: 2.4, 3.0: 5.2}
#: Largest shortfall in per cent of the option's own price (options worth at least 1 % of the strike); measured 3.20.
OF_THE_PRICE = 3.25


def _grid() -> tuple[np.ndarray, ...]:
    rows = [(m * K, t, s, r) for m, t, s, r in itertools.product(MONEYNESS, MATURITIES, VOLS, RATES)]
    return tuple(np.array(c) for c in zip(*rows, strict=True))


def _tree(f, t, s, r, is_call, steps=STEPS) -> np.ndarray:
    """Mean of two trees with an even and an odd number of steps: their errors have opposite signs."""
    pair = [price_option(f, K, t, s, r, is_call, model="tree", steps=n).price for n in (steps, steps + 1)]
    return np.mean(pair, axis=0)


@pytest.fixture(scope="module")
def tree() -> np.ndarray:
    """Tree prices of the grid: a row of calls and a row of puts."""
    f, t, s, r = _grid()
    return np.array([_tree(f, t, s, r, c) for c in (True, False)])


@pytest.fixture(scope="module")
def gaps(tree) -> np.ndarray:
    """``tree - bjs`` in per cent of the strike."""
    f, t, s, r = _grid()
    return (tree - np.array([bjs_price(f, K, t, s, r, c) for c in (True, False)])) / K * 100.0


def test_bjs_is_a_lower_bound(gaps) -> None:
    assert gaps.min() > -TREE_NOISE  # never above the tree by more than the tree's own error


def _near() -> np.ndarray:
    return np.abs(np.log(_grid()[0] / K)) <= np.log(1.2) + 1e-12


def test_the_shortfall_below_the_tree_is_the_documented_one(gaps, tree) -> None:
    t, near = _grid()[1], _near()
    assert np.isclose(_grid()[0][near].max(), 120.0)  # the claim is measured up to its own limit
    for where, limits in ((near, NEAR_THE_MONEY), (np.full(t.shape, True), ANYWHERE)):
        for horizon, documented in limits.items():
            assert 0.85 * documented < gaps[:, where & (t <= horizon)].max() < documented, horizon
    of_the_price = (gaps / np.maximum(tree / K * 100.0, 1.0)).max() * 100.0
    assert 0.9 * OF_THE_PRICE < of_the_price < OF_THE_PRICE


def test_which_formula_is_closer_depends_on_the_expiry(gaps, tree) -> None:
    f, t, s, r = _grid()
    baw = np.abs(tree - np.array([baw_price(f, K, t, s, r, c) for c in (True, False)])) / K * 100.0
    bjs = np.abs(gaps)
    intrinsic = np.array([np.maximum(f - K, 0.0), np.maximum(K - f, 0.0)])
    live = tree - intrinsic > 1e-3 * K / 100.0  # exercised options are priced exactly by both
    for maturity in (0.14, 0.5, 1.0):
        rows = live & (t == maturity)
        assert baw[rows].mean() < bjs[rows].mean()
    rows = live & (t == 3.0)
    assert (bjs < baw)[rows].mean() > 0.6
    rows = live & _near() & (t >= 1.0)
    assert bjs[rows].mean() < baw[rows].mean()


def test_the_tree_noise_allowance_is_justified() -> None:
    f, t, s, r = (x[::37] for x in _grid())
    for is_call in (True, False):
        coarse, fine = (_tree(f, t, s, r, is_call, steps=n) for n in (STEPS, 4 * STEPS))
        assert np.abs(coarse - fine).max() / K * 100.0 < TREE_NOISE


def test_bjs_is_at_least_european_and_at_least_intrinsic() -> None:
    f, t, s, r = _grid()
    for is_call in (True, False):
        price = bjs_price(f, K, t, s, r, is_call)
        assert np.all(price >= black76_price(f, K, t, s, r, is_call))
        assert np.all(price >= np.maximum((f - K) if is_call else (K - f), 0.0))


@pytest.mark.parametrize("is_call", [True, False])
def test_no_discounting_is_black76_and_the_limit_is_continuous(is_call) -> None:
    f = np.array([60.0, 95.0, 100.0, 130.0])
    european = black76_price(f, K, 1.0, 0.3, 0.0, is_call)
    np.testing.assert_array_equal(bjs_price(f, K, 1.0, 0.3, 0.0, is_call), european)
    for r in (1e-12, 1e-8, 1e-5):  # the formula itself runs here; the American premium is at most of order r
        np.testing.assert_allclose(bjs_price(f, K, 1.0, 0.3, r, is_call), european, atol=100.0 * r + 1e-9)
    negative = black76_price(f, K, 1.0, 0.3, -0.01, is_call)
    np.testing.assert_array_equal(bjs_price(f, K, 1.0, 0.3, -0.01, is_call), negative)


def _hit(x: np.ndarray, level: float, t: float, s: float, r: float) -> np.ndarray:
    """``E[exp(-r tau); tau <= t]`` for a driftless future at ``x`` first touching ``level`` above it."""
    m, nu = np.log(level / x) / s, -0.5 * s
    root = np.sqrt(nu * nu + 2.0 * r)
    a = norm_cdf((root * t - m) / np.sqrt(t), np)
    b = norm_cdf((-root * t - m) / np.sqrt(t), np)
    return np.exp(m * (nu - root)) * a + np.exp(m * (nu + root)) * b


def _killed_density(x: np.ndarray, y: np.ndarray, level: float, t: float, s: float) -> np.ndarray:
    """Density in ``ln y`` at ``t`` of a future started at ``x`` that has not touched ``level``."""
    sd, drift = s * np.sqrt(t), -0.5 * s * s * t
    z = (np.log(y / x) - drift) / sd
    image = (np.log(y / x) - drift - 2.0 * np.log(level / x)) / sd
    phi = np.exp(-0.5 * z * z) - np.exp(-np.log(level / x) - 0.5 * image * image)  # weight (level / x)^(2 mu / s^2)
    return phi / (sd * np.sqrt(2.0 * np.pi))


def _nodes(lo: float, hi: float, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    return np.exp(0.5 * (hi - lo) * (x + 1.0) + lo), 0.5 * (hi - lo) * w


def _two_step_value(x: float, t: float, s: float, r: float) -> float:
    """The 2002 exercise rule valued by quadrature: exercise at ``i2`` before ``t1``, at ``i1`` after it (strike 1)."""
    t1 = 0.5 * (np.sqrt(5.0) - 1.0) * t
    beta = 0.5 + np.sqrt(0.25 + 2.0 * r / s**2)
    b_inf = beta / (beta - 1.0)
    i1, i2 = (1.0 + (b_inf - 1.0) * (1.0 - np.exp(-2.0 * s * np.sqrt(u) / (b_inf - 1.0))) for u in (t1, t))
    rest = t - t1

    def late(y: np.ndarray) -> np.ndarray:
        z, w = _nodes(0.0, np.log(i1))
        paid = (_killed_density(y[:, None], z, i1, rest, s) * (z - 1.0) * w).sum(axis=1)
        return (i1 - 1.0) * _hit(y, i1, rest, s, r) + np.exp(-r * rest) * paid

    low, w_low = _nodes(np.log(x) - 10.0 * s * np.sqrt(t1), np.log(i1))
    high, w_high = _nodes(np.log(i1), np.log(i2))
    at_t1 = (_killed_density(np.array(x), low, i2, t1, s) * late(low) * w_low).sum()
    at_t1 += (_killed_density(np.array(x), high, i2, t1, s) * (high - 1.0) * w_high).sum()
    return float((i2 - 1.0) * _hit(np.array(x), i2, t1, s, r) + np.exp(-r * t1) * at_t1)


@pytest.mark.parametrize("x", [0.6, 0.9, 1.0, 1.1])
@pytest.mark.parametrize(("t", "s", "r"), [(0.25, 0.3, 0.05), (1.0, 0.2, 0.08), (3.0, 0.4, 0.10), (1.0, 0.15, 0.20)])
def test_the_closed_form_is_the_value_of_its_exercise_rule(x, t, s, r) -> None:
    closed = option_models._bjs_rule(*(np.array([v]) for v in (x, t, s, r)))  # before the floors
    assert closed[0] == pytest.approx(_two_step_value(x, t, s, r), abs=1e-7)


def test_far_out_of_the_money_and_extreme_inputs_stay_finite_and_ordered() -> None:
    f = np.array([1e-6, 1.0, 10.0, 50.0])
    for s, r in ((0.01, 0.10), (0.05, 0.20), (0.3, 0.05), (3.0, 0.5)):
        price = bjs_price(f, K, 1.0, s, r, True)
        assert np.all(np.isfinite(price))
        assert np.all(np.diff(price) >= 0)
        assert np.all(price <= f)
        np.testing.assert_array_less(price[:2] / K, 0.02)


def test_put_and_call_are_mirror_images() -> None:
    f = np.array([70.0, 100.0, 140.0])
    np.testing.assert_allclose(
        bjs_price(f, K, 0.7, 0.3, 0.06, False), bjs_price(K, f, 0.7, 0.3, 0.06, True), rtol=1e-14
    )


def test_beyond_the_trigger_the_option_is_worth_its_intrinsic_value() -> None:
    assert bjs_price(40.0, 100.0, 1.0, 0.3, 0.08, False) == pytest.approx(60.0, abs=1e-12)
    assert bjs_price(250.0, 100.0, 1.0, 0.3, 0.08, True) == pytest.approx(150.0, abs=1e-12)


def test_arrays_broadcast_and_scalars_give_floats() -> None:
    out = bjs_price(
        np.array([[90.0], [110.0]]), np.array([95.0, 100.0, 105.0]), 0.5, 0.3, 0.05, np.array([True, False, True])
    )
    assert out.shape == (2, 3)
    assert isinstance(bjs_price(100.0, 95.0, 0.5, 0.3, 0.05), float)
    assert out[1, 1] == bjs_price(110.0, 100.0, 0.5, 0.3, 0.05, False)
    assert bjs_price(np.array([]), K, 0.5, 0.3, 0.05).shape == (0,)
    f = np.linspace(60, 140, 5000)
    full = bjs_price(f, K, 1.0, 0.3, 0.05, False)
    parts = np.concatenate([bjs_price(f[i : i + 700], K, 1.0, 0.3, 0.05, False) for i in range(0, 5000, 700)])
    np.testing.assert_array_equal(full, parts)  # independent of the batch


def test_expiry_zero_vol_and_bad_rows(caplog) -> None:
    assert bjs_price(100.0, 90.0, 0.0, 0.3, 0.05, True) == 10.0
    assert bjs_price(100.0, 90.0, 1.0, 0.0, 0.05, True) == 10.0
    bad = [(np.nan, K, 1.0, 0.2), (K, np.nan, 1.0, 0.2), (K, K, np.nan, 0.2), (K, K, 1.0, np.nan), (-5.0, K, 1.0, 0.2),
           (K, K, 1.0, -0.2), (K, K, -1.0, 0.2)]  # fmt: skip
    for f, k, t, s in bad:
        assert np.isnan(bjs_price(f, k, t, s, 0.05))
    assert np.isnan(bjs_price(K, K, 1.0, 0.2, np.nan))
    assert "invalid" in caplog.text
    out = bjs_price(np.array([100.0, np.nan]), K, 1.0, 0.2, 0.05)
    assert np.isfinite(out[0])
    assert np.isnan(out[1])

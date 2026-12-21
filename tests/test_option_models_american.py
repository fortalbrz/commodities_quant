"""American options on futures: Barone-Adesi-Whaley against a binomial tree."""

from __future__ import annotations

import numpy as np
import pytest

from commodities_quant import ConfigError
from commodities_quant.option_models import american_tree, baw_price
from commodities_quant.options import black76_price

GRID = [
    (100.0, 100.0, 1.0, 0.30, 0.08),
    (100.0, 90.0, 0.5, 0.25, 0.05),
    (100.0, 110.0, 0.25, 0.40, 0.06),
    (60.0, 100.0, 2.0, 0.35, 0.10),
    (150.0, 100.0, 1.5, 0.20, 0.04),
]


@pytest.mark.parametrize("is_call", [True, False])
def test_baw_matches_the_tree_within_half_a_percent_of_the_strike(is_call) -> None:
    for f, k, t, s, r in GRID:
        tree = american_tree(f, k, t, s, r, is_call, steps=1500)
        assert baw_price(f, k, t, s, r, is_call) == pytest.approx(tree, abs=0.005 * k), (f, k, t, s, r)


def test_american_is_at_least_european_and_at_least_intrinsic() -> None:
    for f, k, t, s, r in GRID:
        for is_call in (True, False):
            eu = black76_price(f, k, t, s, r, is_call)
            am = baw_price(f, k, t, s, r, is_call)
            assert am >= eu - 1e-12
            assert am >= max((f - k) if is_call else (k - f), 0.0) - 1e-12


def test_no_discounting_means_no_early_exercise_premium() -> None:
    for is_call in (True, False):
        assert baw_price(100.0, 95.0, 1.0, 0.3, 0.0, is_call) == pytest.approx(
            black76_price(100.0, 95.0, 1.0, 0.3, 0.0, is_call)
        )
    assert american_tree(100.0, 95.0, 1.0, 0.3, 0.0, False, steps=600) == pytest.approx(
        black76_price(100.0, 95.0, 1.0, 0.3, 0.0, False), rel=2e-3
    )


def test_deep_in_the_money_put_is_exercised_early() -> None:
    p = baw_price(40.0, 100.0, 1.0, 0.3, 0.08, False)
    assert p == pytest.approx(60.0)  # at or beyond the critical price: worth the intrinsic value
    assert p > black76_price(40.0, 100.0, 1.0, 0.3, 0.08, False)


def test_arrays_expiry_and_zero_vol() -> None:
    f = np.array([80.0, 100.0, 120.0])
    out = baw_price(f, 100.0, 0.5, 0.3, 0.05, False)
    assert out.shape == (3,)
    assert np.all(np.diff(out) < 0)  # a put falls as the forward rises
    assert baw_price(100.0, 90.0, 0.0, 0.3, 0.05, True) == 10.0
    assert baw_price(100.0, 90.0, 1.0, 0.0, 0.0, True) == 10.0
    assert american_tree(100.0, 90.0, 0.0, 0.3, 0.05, True) == 10.0


def test_argument_errors() -> None:
    with pytest.raises(ConfigError, match="sigma"):
        baw_price(100.0, 100.0, 1.0, -0.1, 0.05)
    with pytest.raises(ConfigError, match="steps"):
        american_tree(100.0, 100.0, 1.0, 0.2, 0.05, steps=0)
    with pytest.raises(ConfigError, match="positive"):
        baw_price(-5.0, 100.0, 1.0, 0.2, 0.05)  # lognormal: a negative forward needs Bachelier


def test_large_arrays_are_priced_in_one_vectorised_pass() -> None:
    import time

    n = 20_000
    f = np.linspace(60.0, 140.0, n)
    start = time.perf_counter()
    out = baw_price(f, 100.0, 1.0, 0.3, 0.05, False)
    assert time.perf_counter() - start < 5.0  # the scalar loop needed about 40 ms per element
    assert out[0] == pytest.approx(baw_price(60.0, 100.0, 1.0, 0.3, 0.05, False))
    assert out[-1] == pytest.approx(baw_price(140.0, 100.0, 1.0, 0.3, 0.05, False))

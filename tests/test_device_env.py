"""``COMMODITIES_QUANT_DEVICE`` decides wherever ``device`` is left out, whatever the benchmarked default says."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

from commodities_quant import BackendError, backend, options, validation
from commodities_quant.backend import DEVICE_ENV, resolve_device
from commodities_quant.cointegration import johansen
from commodities_quant.curve_seasonality import expanding_premium
from commodities_quant.deseasonalize import harmonic_seasonal
from commodities_quant.instruments import load_instruments
from commodities_quant.leadlag import lead_lag_matrix
from commodities_quant.options import black76_price
from commodities_quant.panel import asset_panel
from commodities_quant.risk import book, monte_carlo_var
from commodities_quant.sweep import momentum_sweep
from commodities_quant.validation import bootstrap_ci, pbo, reality_check, validate_trials
from tests.conftest import seasonal_history
from tests.helpers import synthetic_frames
from tests.test_risk import AS_OF, UNITS, futures, returns

ZC = load_instruments()["ZC"]
RNG = np.random.default_rng(0)
NOISE = pd.DataFrame(RNG.normal(0.0, 0.01, (120, 4)), columns=list("abcd"))
WALK = pd.DataFrame(
    100.0 + RNG.normal(0.0, 1.0, (900, 2)).cumsum(axis=0),
    index=pd.bdate_range("2020-01-01", periods=900),
    columns=["x", "y"],
)


CALLS: dict[str, Callable[[], Any]] = {
    "momentum_sweep": lambda: momentum_sweep(asset_panel(synthetic_frames(2, 300, seed=1)), (21,), (0,), (20,)),
    "black76_price": lambda: black76_price(np.full(50, 100.0), 100.0, 0.5, 0.3, 0.0),
    "monte_carlo_var": lambda: monte_carlo_var(book(futures(), AS_OF, UNITS), returns(), n_paths=500, seed=1),
    "harmonic_seasonal": lambda: harmonic_seasonal(WALK),
    "expanding_premium": lambda: expanding_premium(seasonal_history(ZC, years=1), ZC, min_dates=100),
    "lead_lag_matrix": lambda: lead_lag_matrix(NOISE),
    "johansen": lambda: johansen(WALK, bootstrap=20),
    "bootstrap_ci": lambda: bootstrap_ci(NOISE["a"], n_boot=20),
    "reality_check": lambda: reality_check(NOISE, n_boot=20),
    "pbo": lambda: pbo(NOISE, n_blocks=4),
    "validate_trials": lambda: validate_trials(NOISE, n_boot=20, n_blocks=4),
}


class _GpuAskedError(Exception):
    """The code looked for a GPU."""


@pytest.fixture
def gpu_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any look for a GPU raises; the size thresholds are out of the way."""

    def ask() -> bool:
        raise _GpuAskedError

    monkeypatch.setattr(backend, "gpu_available", ask)
    monkeypatch.setattr(options, "OPTIONS_GPU_MIN_SIZE", 1)
    monkeypatch.setattr(validation, "VALIDATION_GPU_MIN_CELLS", 1)


@pytest.mark.parametrize("name", CALLS)
def test_cpu_in_the_environment_never_looks_for_a_gpu(name: str, gpu_probe: None, monkeypatch) -> None:
    monkeypatch.setenv(DEVICE_ENV, "cpu")
    CALLS[name]()


@pytest.mark.parametrize("name", CALLS)
def test_gpu_in_the_environment_is_not_ignored(name: str, gpu_probe: None, monkeypatch) -> None:
    monkeypatch.setenv(DEVICE_ENV, "gpu")
    with pytest.raises(_GpuAskedError):
        CALLS[name]()


@pytest.mark.parametrize(
    ("device", "env", "pays", "expected"),
    [
        (None, None, True, "auto"),
        (None, None, False, "cpu"),
        (None, "auto", False, "cpu"),
        (None, "cpu", True, "cpu"),
        (None, " GPU ", False, "gpu"),
        ("cpu", "gpu", True, "cpu"),
        ("gpu", "cpu", False, "gpu"),
        ("auto", "cpu", False, "auto"),
    ],
)
def test_resolve_device_precedence(device, env, pays, expected, monkeypatch) -> None:
    if env is not None:
        monkeypatch.setenv(DEVICE_ENV, env)
    assert resolve_device(device, gpu_pays=pays) == expected


def test_an_unknown_device_in_the_environment_is_an_error(monkeypatch) -> None:
    monkeypatch.setenv(DEVICE_ENV, "tpu")
    with pytest.raises(BackendError, match="tpu"):
        reality_check(NOISE, n_boot=20)

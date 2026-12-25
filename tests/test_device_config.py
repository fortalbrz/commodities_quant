"""``device`` in ``config.toml`` reaches every calculation of the services and the HTTP API."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pandas as pd
import pytest

from commodities_quant import backend, options, services, validation
from commodities_quant.config import Settings
from commodities_quant.storage import save_history
from tests.conftest import seasonal_history
from tests.test_device_env import _GpuAskedError
from tests.test_services import _portfolio

QUOTES = pd.DataFrame(
    [("2026-12-08", "ZS", "ZSF27", "2026-12-24", k, c, 25.0, 1000.0) for c in "CP" for k in (990.0, 1000.0, 1010.0)],
    columns=["base_date", "underlying", "contract", "expiry", "strike", "kind", "price", "forward"],
)
PRICE = {"f": 100.0, "k": 100.0, "t": 0.5, "sigma": 0.3, "greeks": True}


def _price(settings: Settings, **body: Any) -> None:
    from fastapi.testclient import TestClient

    from commodities_quant.api import create_app

    TestClient(create_app(settings)).post("/v1/options/price", json=PRICE | body)


# Every service that computes on a device; True: it also takes a ``device`` argument.
CALLS: dict[str, tuple[Callable[..., Any], bool]] = {
    "sweep_run": (lambda s, **k: services.sweep_run(s, ["ZS", "ZC"], [5], [0], [10], **k), True),
    "validate_run": (lambda s, **k: services.validate_run(s, ["ZS", "ZC"], [5, 10], [0], [10], n_boot=20, **k), True),
    "quotes_with_vols": (lambda s, **k: services.quotes_with_vols(s, QUOTES, **k), True),
    "surface_from_quotes": (lambda s: services.surface_from_quotes(s, QUOTES), False),
    "risk_run": (lambda s, **k: services.risk_run(s, _portfolio(), window=60, paths=100, methods="mc", **k), True),
    "leadlag_run": (lambda s: services.leadlag_run(s, "ZS", "ZC", max_lag=2), False),
    "coint_run": (lambda s, **k: services.coint_run(s, ["ZS", "ZC"], bootstrap=5, **k), True),
    "deseason_run": (lambda s: services.deseason_run(s, "ZC"), False),
    "curve_season_run": (lambda s: services.curve_season_run(s, "ZC"), False),
    "POST /v1/options/price": (_price, True),
}


@pytest.fixture
def probed(seeded: Settings, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Stored data long enough for every service; any look for a GPU raises, size thresholds out of the way."""

    def ask() -> bool:
        raise _GpuAskedError

    spec = seeded.spec("ZC")
    save_history(seasonal_history(spec, years=3), seeded.history_path("ZC"))
    save_history(seasonal_history(seeded.spec("ZS"), years=3, seed=5), seeded.history_path("ZS"))
    monkeypatch.setattr(backend, "gpu_available", ask)
    monkeypatch.setattr(options, "OPTIONS_GPU_MIN_SIZE", 1)
    monkeypatch.setattr(validation, "VALIDATION_GPU_MIN_CELLS", 1)
    return seeded


@pytest.mark.parametrize("name", CALLS)
def test_cpu_in_the_config_never_looks_for_a_gpu(name: str, probed: Settings) -> None:
    CALLS[name][0](replace(probed, device="cpu"))


@pytest.mark.parametrize("name", CALLS)
def test_gpu_in_the_config_is_not_ignored(name: str, probed: Settings) -> None:
    with pytest.raises(_GpuAskedError):
        CALLS[name][0](replace(probed, device="gpu"))


@pytest.mark.parametrize("name", [n for n, (_, takes_device) in CALLS.items() if takes_device])
def test_the_device_argument_wins_over_the_config(name: str, probed: Settings) -> None:
    CALLS[name][0](replace(probed, device="gpu"), device="cpu")


@pytest.mark.parametrize("kernel", ["cross_correlation", "hayashi_yoshida"])
def test_both_lead_lag_estimators_get_the_configured_device(kernel: str, seeded: Settings, monkeypatch) -> None:
    seen: list[str | None] = []
    real = getattr(services, kernel)

    def spy(*args: Any, device: str | None = None, **kwargs: Any) -> Any:
        seen.append(device)
        return real(*args, device=device, **kwargs)

    monkeypatch.setattr(services, kernel, spy)
    services.leadlag_run(replace(seeded, device="cpu"), "ZS", "ZC", max_lag=2)
    assert seen == ["cpu"]


@pytest.mark.parametrize(
    ("configured", "device", "expected"),
    [("auto", None, None), ("cpu", None, "cpu"), ("gpu", None, "gpu"), ("gpu", "cpu", "cpu"), ("cpu", "auto", "auto")],
)
def test_device_for(seeded: Settings, configured: str, device: str | None, expected: str | None) -> None:
    assert replace(seeded, device=configured).device_for(device) == expected

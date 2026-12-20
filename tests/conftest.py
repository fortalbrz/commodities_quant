"""Shared fixtures."""

from __future__ import annotations

import pytest

from commodities_quant.instruments import load_instruments


@pytest.fixture(autouse=True)
def _no_package_env(monkeypatch):
    """Tests never see the developer's COMMODITIES_QUANT_* variables.

    With COMMODITIES_QUANT_DEVICE set, an invalid-config test became a valid live ``fetch`` that wrote into ./data.
    """
    for name in ("COMMODITIES_QUANT_DEVICE", "COMMODITIES_QUANT_CONFIG", "COMMODITIES_QUANT_HOME"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def instruments():
    """The built-in instrument specs.

    Returns:
        Mapping root -> ContractSpec.
    """
    return load_instruments()

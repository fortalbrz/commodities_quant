"""Shared fixtures."""

from __future__ import annotations

import pytest

from commodities_quant.instruments import load_instruments


@pytest.fixture(scope="session")
def instruments():
    """The built-in instrument specs.

    Returns:
        Mapping root -> ContractSpec.
    """
    return load_instruments()

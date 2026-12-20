"""Tests for the error hierarchy."""

import pytest

from commodities_quant import CommoditiesQuantError


def test_error_is_exception() -> None:
    with pytest.raises(CommoditiesQuantError):
        raise CommoditiesQuantError("boom")

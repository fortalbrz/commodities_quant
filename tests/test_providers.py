"""Tests for the provider registry."""

from __future__ import annotations

import pytest

from commodities_quant import ConfigError
from commodities_quant.providers import PROVIDERS, build_provider
from commodities_quant.providers.b3 import B3Provider
from commodities_quant.providers.b3_mirror import B3MirrorProvider
from commodities_quant.providers.csv_drop import CsvProvider
from commodities_quant.providers.yahoo import YahooProvider


def test_registry_holds_the_free_providers():
    assert dict(PROVIDERS) == {
        "yahoo": YahooProvider,
        "b3": B3Provider,
        "b3_mirror": B3MirrorProvider,
        "csv": CsvProvider,
    }
    with pytest.raises(TypeError):
        PROVIDERS["x"] = YahooProvider  # type: ignore[index]


def test_build_provider_passes_options():
    provider = build_provider("yahoo", {"timeout": 5.0, "n": 3})
    assert isinstance(provider, YahooProvider)
    assert provider.n == 3
    assert build_provider("csv", {"path": "x.csv"}).path.name == "x.csv"
    assert build_provider("b3_mirror", {"pause": 0.0}).b3.pause == 0.0


def test_unknown_provider_name_raises_config_error():
    with pytest.raises(ConfigError, match="unknown provider 'bloomberg'"):
        build_provider("bloomberg", {})


def test_bad_options_raise_config_error():
    with pytest.raises(ConfigError, match="yahoo"):
        build_provider("yahoo", {"colour": "red"})
    with pytest.raises(ConfigError, match="csv"):
        build_provider("csv", {})


def test_custom_factories():
    sentinel = object()
    assert build_provider("fake", {}, factories={"fake": lambda: sentinel}) is sentinel

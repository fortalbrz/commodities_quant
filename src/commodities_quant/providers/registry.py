"""Provider registry: names used in ``instruments.toml`` / ``config.toml`` -> factories."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

from commodities_quant.errors import ConfigError
from commodities_quant.providers.b3 import B3Provider
from commodities_quant.providers.b3_mirror import B3MirrorProvider
from commodities_quant.providers.base import Provider
from commodities_quant.providers.csv_drop import CsvProvider
from commodities_quant.providers.yahoo import YahooProvider

#: Provider name -> factory taking the provider's options as keyword arguments.
PROVIDERS: Mapping[str, Callable[..., Provider]] = MappingProxyType(
    {"yahoo": YahooProvider, "b3": B3Provider, "b3_mirror": B3MirrorProvider, "csv": CsvProvider},
)


def build_provider(
    name: str,
    options: Mapping[str, Any],
    factories: Mapping[str, Callable[..., Any]] = PROVIDERS,
) -> Any:
    """Instantiate a provider by name.

    Args:
        name: Provider name, a key of ``factories``.
        options: Constructor keyword arguments (``[providers.<name>]`` of ``config.toml``).
        factories: Name -> factory (``PROVIDERS`` by default; injectable for tests and the CLI).

    Returns:
        The provider.

    Raises:
        ConfigError: If the name is unknown or the factory rejects the options.
    """
    try:
        factory = factories[name]
    except KeyError:
        raise ConfigError(f"unknown provider {name!r} (known: {', '.join(sorted(factories))})") from None
    try:
        return factory(**dict(options))
    except TypeError as exc:
        raise ConfigError(f"invalid options for provider {name!r}: {exc}") from None

"""Exception hierarchy: everything the package raises derives from :class:`CommoditiesQuantError`."""


class CommoditiesQuantError(Exception):
    """Base class of every error raised by commodities-quant."""


class BackendError(CommoditiesQuantError):
    """Invalid compute-device choice, or a GPU was required but none is usable."""


class ContractError(CommoditiesQuantError, ValueError):
    """Malformed contract code, unknown product root, or an operation the product does not support."""


class ConfigError(CommoditiesQuantError):
    """Invalid configuration or instrument metadata (``config.toml``, ``instruments.toml``)."""

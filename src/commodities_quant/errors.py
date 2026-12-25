"""Exception hierarchy: everything the package raises derives from :class:`CommoditiesQuantError`."""


class CommoditiesQuantError(Exception):
    """Base class of every error raised by commodities-quant."""


class BackendError(CommoditiesQuantError):
    """Invalid compute-device choice, or a GPU was required but none is usable."""


class ContractError(CommoditiesQuantError, ValueError):
    """Malformed contract code, unknown product root, or an operation the product does not support."""


class ConfigError(CommoditiesQuantError):
    """Invalid configuration or instrument metadata (``config.toml``, ``instruments.toml``)."""


class UnitError(ConfigError):
    """Unknown price or quantity unit, or a conversion across dimensions or currencies."""


class DependencyError(CommoditiesQuantError, ImportError):
    """An optional dependency (an extra such as ``stats``) is not installed."""


class LicenseError(CommoditiesQuantError):
    """The request would hand out prices of a paid vendor."""


class DataNotFoundError(CommoditiesQuantError):
    """Stored data that a call names is absent (no stored history for a root, no curve on a date, no backfill)."""

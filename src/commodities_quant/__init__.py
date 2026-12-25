"""Commodity futures research toolkit: curves and rolls, spreads, seasonality, signals, backtests, options and risk."""

from commodities_quant.backend import array_module, gpu_available, to_numpy
from commodities_quant.errors import (
    BackendError,
    CommoditiesQuantError,
    ConfigError,
    ContractError,
    DataNotFoundError,
    DependencyError,
    LicenseError,
    UnitError,
)

__all__ = [
    "BackendError",
    "CommoditiesQuantError",
    "ConfigError",
    "ContractError",
    "DataNotFoundError",
    "DependencyError",
    "LicenseError",
    "UnitError",
    "array_module",
    "gpu_available",
    "to_numpy",
]
__version__ = "1.1.2"

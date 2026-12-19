"""Commodity futures research toolkit: curves and rolls, spreads, seasonality, signals, backtests, options and risk."""

from commodities_quant.backend import array_module, gpu_available, to_numpy
from commodities_quant.errors import BackendError, CommoditiesQuantError

__all__ = ["BackendError", "CommoditiesQuantError", "array_module", "gpu_available", "to_numpy"]
__version__ = "0.0.1"

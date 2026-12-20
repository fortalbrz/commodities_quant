"""Data providers: free ones by default (Yahoo, B3, B3 mirror, CSV drop); paid ones plug in through the same protocol.

``PROVIDERS`` maps the names used in ``instruments.toml`` / ``config.toml`` to factories that take the
``[providers.<name>]`` options as keyword arguments. Piece 2 adds paid vendors here.
"""

from commodities_quant.providers.b3 import B3Provider
from commodities_quant.providers.b3_mirror import B3MirrorProvider
from commodities_quant.providers.base import ContractProvider, HistorySource, Provider
from commodities_quant.providers.csv_drop import CsvProvider
from commodities_quant.providers.registry import PROVIDERS, build_provider
from commodities_quant.providers.yahoo import YahooProvider

__all__ = [
    "PROVIDERS",
    "B3MirrorProvider",
    "B3Provider",
    "ContractProvider",
    "CsvProvider",
    "HistorySource",
    "Provider",
    "YahooProvider",
    "build_provider",
]

"""Exception hierarchy: everything the package raises derives from :class:`CommoditiesQuantError`."""


class CommoditiesQuantError(Exception):
    """Base class of every error raised by commodities-quant."""


class BackendError(CommoditiesQuantError):
    """Invalid compute-device choice, or a GPU was required but none is usable."""

"""``config.toml`` loading: data directory, device, provider options and instrument additions/overrides.

Search order: the ``path`` argument > ``$COMMODITIES_QUANT_CONFIG`` > ``./config.toml`` > built-in defaults (free
providers, the instruments of ``instruments.toml``). The file holds no secrets: paid-provider credentials are
environment variables. An invalid file raises :class:`ConfigError` before any work starts.
"""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from commodities_quant.backend import DEVICE_ENV, DEVICES
from commodities_quant.contracts import ContractSpec
from commodities_quant.errors import ConfigError, ContractError
from commodities_quant.instruments import get_spec, load_instruments
from commodities_quant.parameters import Parameters, builtin_parameters, load_parameters
from commodities_quant.spreads import SpreadSpec, get_spread, load_spreads
from commodities_quant.weather import WeatherGroup, load_weather_groups

CONFIG_ENV = "COMMODITIES_QUANT_CONFIG"
HOME_ENV = "COMMODITIES_QUANT_HOME"
CONFIG_NAME = "config.toml"
SOURCE_ENV = "COMMODITIES_QUANT_SOURCE"
#: Price stores: the free one, and one per paid vendor under ``<data_dir>/vendor/``. They are never merged.
SOURCES = ("free", "databento")
_KEYS = frozenset({"data_dir", "data_source", "device", "providers", "instruments", "spreads", "weather", "parameters"})


def _stem(root: str) -> str:
    """``root`` as a file-name stem: lower case; anything but letters, digits and ``_`` is a ``ContractError``.

    A root never names a path: this keeps an untrusted name (an HTTP request's) inside ``data_dir``.
    """
    stem = root.strip().lower()
    if not re.fullmatch(r"[a-z0-9_]+", stem):
        raise ContractError(f"invalid product root {root!r}")
    return stem


@dataclass(frozen=True)
class Settings:
    """Resolved configuration.

    Attributes:
        data_dir: Absolute directory holding ``curves/``, ``backfill/``, ``continuous/`` and ``carry/``. With a paid
            source it is that vendor's own directory, ``<data_dir>/vendor/<source>``.
        device: ``auto``, ``cpu`` or ``gpu`` (``COMMODITIES_QUANT_DEVICE`` overrides the file).
        instruments: Root -> :class:`ContractSpec`, built-ins merged with the file's ``[instruments]``.
        provider_options: Provider name -> constructor options (``[providers.<name>]``).
        source: The config file read, or None when running on defaults.
        spreads: Name -> :class:`SpreadSpec`, built-ins merged with the file's ``[spreads]``.
        weather: Name -> :class:`WeatherGroup`, built-ins with the file's ``[weather]`` groups replacing or adding.
        data_source: ``free``, or the paid vendor whose store is used (``COMMODITIES_QUANT_SOURCE`` overrides the file).
        parameters: Section -> key -> default of a calculation or download, the file's ``[parameters.<section>]`` on top
            of the package's ``parameters.toml``.
    """

    data_dir: Path
    device: str
    instruments: Mapping[str, ContractSpec]
    provider_options: Mapping[str, Mapping[str, Any]]
    source: Path | None
    spreads: Mapping[str, SpreadSpec] = field(default_factory=dict)
    weather: Mapping[str, WeatherGroup] = field(default_factory=dict)
    data_source: str = "free"
    parameters: Parameters = field(default_factory=builtin_parameters)

    def with_source(self, source: str) -> Settings:
        """These settings on another price store.

        Args:
            source: One of :data:`SOURCES`.

        Returns:
            The settings, with ``data_dir`` moved (``ConfigError`` for an unknown source).
        """
        name = source.strip().lower()
        if name not in SOURCES:
            raise ConfigError(f"data_source must be one of {SOURCES}, got {source!r}")
        return replace(self, data_source=name, data_dir=_store(self._free_dir, name))

    @property
    def _free_dir(self) -> Path:
        return self.data_dir if self.data_source == "free" else self.data_dir.parents[1]

    def device_for(self, device: str | None = None) -> str | None:
        """The device of a calculation: the caller's ``device`` if given, else the configured one.

        Args:
            device: ``"cpu"``, ``"gpu"``, ``"auto"`` or None (not chosen).

        Returns:
            ``device``, else ``self.device``, else None when that is ``"auto"`` (each routine then uses its benchmarked
            default).
        """
        if device is not None:
            return device
        return None if self.device == "auto" else self.device

    def spec(self, root: str) -> ContractSpec:
        """The instrument spec of ``root`` (case-insensitive).

        Args:
            root: Product root, e.g. ``"ZS"``.

        Returns:
            The spec (``ContractError`` for an unknown root).
        """
        return get_spec(self.instruments, root)

    def spread(self, name: str) -> SpreadSpec:
        """The spread ``name`` (case-insensitive).

        Args:
            name: Spread name, e.g. ``"crush"``.

        Returns:
            The spread (``ConfigError`` for an unknown name).
        """
        return get_spread(self.spreads, name)

    def spread_path(self, name: str, depth: int) -> Path:
        """Spread series of ``name`` at ``depth``: ``<data_dir>/spreads/<name>_c<depth>.parquet``.

        Args:
            name: Spread name.
            depth: Driver roll-cycle depth (1 = front).

        Returns:
            The parquet path.
        """
        return self.data_dir / "spreads" / f"{name.strip().lower()}_c{depth}.parquet"

    def history_path(self, root: str) -> Path:
        """Stored curve history of ``root``: ``<data_dir>/curves/<root>_curve_history.parquet``.

        Args:
            root: Product root.

        Returns:
            The parquet path.
        """
        return self.data_dir / "curves" / f"{_stem(root)}_curve_history.parquet"

    def backfill_path(self, root: str) -> Path:
        """Backfilled constant positions of ``root``: ``<data_dir>/backfill/<root>_backfilled.parquet``.

        Args:
            root: Product root.

        Returns:
            The parquet path.
        """
        return self.data_dir / "backfill" / f"{_stem(root)}_backfilled.parquet"

    def options_path(self, stem: str) -> Path:
        """Implied vols of a quotes file ``stem``: ``<data_dir>/options/<stem>_iv.parquet``.

        Args:
            stem: The quotes file's stem.

        Returns:
            The path.
        """
        return self.data_dir / "options" / f"{stem}_iv.parquet"

    def backtest_path(self, name: str) -> Path:
        """Backtest or sweep output ``name``: ``<data_dir>/backtests/<name>.parquet``.

        Args:
            name: Output name (the signal, or ``momentum_sweep``).

        Returns:
            The path.
        """
        return self.data_dir / "backtests" / f"{name}.parquet"

    def continuous_path(self, root: str, depth: int) -> Path:
        """Continuous series of ``root`` at ``depth``: ``<data_dir>/continuous/<root>_c<depth>.parquet``.

        Args:
            root: Product root.
            depth: Roll-cycle depth (1 = front).

        Returns:
            The parquet path.
        """
        return self.data_dir / "continuous" / f"{root.strip().lower()}_c{depth}.parquet"

    def public_path(self, source: str) -> Path:
        """Vintage store of a public source: ``<data_dir>/exogenous/<source>.parquet``, whatever the price source.

        Args:
            source: Source name, e.g. ``"cot"``.

        Returns:
            The parquet path.
        """
        return self._free_dir / "exogenous" / f"{source}.parquet"

    def carry_path(self, root: str) -> Path:
        """Roll yields of ``root``: ``<data_dir>/carry/<root>_carry.parquet``.

        Args:
            root: Product root.

        Returns:
            The parquet path.
        """
        return self.data_dir / "carry" / f"{root.strip().lower()}_carry.parquet"


def _store(free_dir: Path, source: str) -> Path:
    return free_dir if source == "free" else free_dir / "vendor" / source


def _locate(path: str | Path | None) -> Path | None:
    if path is not None:
        found = Path(path).expanduser()
        if not found.is_file():
            raise ConfigError(f"config file not found: {found}")
        return found.resolve()
    env = os.environ.get(CONFIG_ENV)
    if env:
        found = Path(env).expanduser()
        if not found.is_file():
            raise ConfigError(f"{CONFIG_ENV} points to a missing file: {found}")
        return found.resolve()
    local = Path(CONFIG_NAME)
    return local.resolve() if local.is_file() else None


def _read(source: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(source.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"{source}: invalid TOML: {exc}") from None


def _data_dir(table: Mapping[str, Any], source: Path | None) -> Path:
    if "data_dir" in table:
        value = table["data_dir"]
        if not isinstance(value, str) or not value:
            raise ConfigError(f"data_dir must be a non-empty string, got {value!r}")
        path = Path(value).expanduser()
        if not path.is_absolute() and source is not None:
            path = source.parent / path
        return path.resolve()
    home = os.environ.get(HOME_ENV)
    return (Path(home).expanduser() / "data").resolve() if home else Path("data").resolve()


def _is_path_key(key: str) -> bool:
    return key == "path" or key.endswith(("_path", "_dir"))


def _provider_options(providers: Mapping[str, Mapping[str, Any]], source: Path | None) -> dict[str, dict[str, Any]]:
    """Provider options, with relative path-like values (``path``, ``*_path``, ``*_dir``) resolved next to the file.

    Args:
        providers: ``[providers.<name>]`` tables.
        source: The config file, or None.

    Returns:
        A copy with resolved paths (as strings).
    """
    out: dict[str, dict[str, Any]] = {}
    for name, options in providers.items():
        resolved = dict(options)
        for key, value in options.items():
            if _is_path_key(key) and isinstance(value, str) and value:
                path = Path(value).expanduser()
                if not path.is_absolute() and source is not None:
                    path = source.parent / path
                resolved[key] = str(path.resolve())
        out[name] = resolved
    return out


def _device(table: Mapping[str, Any]) -> str:
    device = os.environ.get(DEVICE_ENV) or table.get("device", "auto")
    if device not in DEVICES:
        raise ConfigError(f"device must be one of {DEVICES}, got {device!r}")
    return device


def _tables(table: Mapping[str, Any], key: str) -> dict[str, Mapping[str, Any]]:
    value = table.get(key, {})
    if not isinstance(value, Mapping):
        raise ConfigError(f"{key} must be a table of tables ([{key}.<name>])")
    for name, sub in value.items():
        if not isinstance(sub, Mapping):
            raise ConfigError(f"{key}.{name} must be a table, got {sub!r}")
    return dict(value)


def load_settings(path: str | Path | None = None, data_source: str | None = None) -> Settings:
    """Find, read and validate the configuration.

    Args:
        path: Explicit config file; overrides ``$COMMODITIES_QUANT_CONFIG`` and ``./config.toml``.
        data_source: ``free`` or a paid vendor; overrides ``$COMMODITIES_QUANT_SOURCE`` and the file.

    Returns:
        The resolved settings. A relative ``data_dir`` (and relative path-like provider options: ``path``,
        ``*_path``, ``*_dir``) is resolved next to the config file; without a ``data_dir``
        key it is ``$COMMODITIES_QUANT_HOME/data``, else ``./data``.

    Raises:
        ConfigError: If an explicit file is missing or the file is invalid (TOML syntax, unknown key, bad device,
            malformed table or instrument metadata).
    """
    source = _locate(path)
    table = _read(source) if source is not None else {}
    unknown = set(table) - _KEYS
    if unknown:
        raise ConfigError(f"{source}: unknown key(s) {sorted(unknown)} (allowed: {sorted(_KEYS)})")
    providers = _tables(table, "providers")
    instruments = load_instruments(_tables(table, "instruments"))
    chosen = data_source or os.environ.get(SOURCE_ENV) or table.get("data_source", "free")
    settings = Settings(
        data_dir=_data_dir(table, source),
        device=_device(table),
        instruments=instruments,
        provider_options=MappingProxyType(
            {k: MappingProxyType(v) for k, v in _provider_options(providers, source).items()}
        ),
        source=source,
        spreads=load_spreads(_tables(table, "spreads"), instruments),
        weather=load_weather_groups(_tables(table, "weather")),
        parameters=load_parameters(_tables(table, "parameters")),
    )
    return settings.with_source(str(chosen))

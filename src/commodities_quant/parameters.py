"""Default parameters: ``parameters.toml`` of the package, overridden by ``[parameters.<section>]`` of ``config.toml``.

Precedence: the argument of a call > ``config.toml`` > the package file.
"""

from __future__ import annotations

import functools
import inspect
import math
import tomllib
from collections.abc import Callable, Iterable, Mapping
from importlib import resources
from types import MappingProxyType
from typing import Any

import pandas as pd

from commodities_quant.errors import ConfigError

#: Text that stands for "not set" (TOML has no null).
UNSET = "none"
#: Keys without a default that count something: a fraction makes no sense.
_WHOLE = frozenset({"fit_rows", "train_rows", "harmonics", "k_ar_diff"})
#: Names of command options and request fields that differ from the key.
_ALIASES = {
    "r": "rate",
    "states": "n_states",
    "lags": "k_ar_diff",
    "block": "mean_block",
    "blocks": "n_blocks",
    "method": "methods",
    "feature": "features",
}

type Parameters = Mapping[str, Mapping[str, Any]]


@functools.cache
def builtin_parameters() -> Parameters:
    """The package's defaults.

    Returns:
        Section -> key -> value.
    """
    text = resources.files("commodities_quant").joinpath("parameters.toml").read_text(encoding="utf-8")
    return MappingProxyType({name: MappingProxyType(keys) for name, keys in tomllib.loads(text).items()})


def checked(value: Any, default: Any, where: str, whole: bool = False) -> Any:
    """``value`` if its type fits ``default``: a ``"none"`` default also takes a number, and an integer is a float.

    Args:
        value: Given.
        default: What it replaces.
        where: Name for the message.
        whole: With a ``"none"`` default, take integers only.

    Returns:
        The value (``ConfigError`` when it does not fit).
    """
    number = isinstance(value, int | float) and not isinstance(value, bool)
    if number and not math.isfinite(value):
        raise ConfigError(f"{where} must be a finite number, got {value!r}")
    if default == UNSET:
        fits = value == UNSET or (type(value) is int if whole else number)
        wanted = f'{"an integer" if whole else "a number"} or "none"'
    elif isinstance(default, float):
        fits, wanted = number, "a number"
    else:
        fits, wanted = type(value) is type(default), f"of type {type(default).__name__}"
    if not fits:
        raise ConfigError(f"{where} must be {wanted}, got {value!r}")
    if isinstance(default, list):
        kind = type(default[0]) if default else str
        if any(type(v) is not kind for v in value) or (default and not value):
            raise ConfigError(f"{where} must be a list of {kind.__name__}, got {value!r}")
    return float(value) if isinstance(default, float) else value


def load_parameters(given: Mapping[str, Mapping[str, Any]]) -> Parameters:
    """The defaults with the tables of ``config.toml`` on top.

    Args:
        given: ``[parameters.<section>]`` tables.

    Returns:
        Section -> key -> value. ``ConfigError`` for an unknown section or key, or a value of another type.
    """
    out = {name: dict(keys) for name, keys in builtin_parameters().items()}
    for name, keys in given.items():
        if name not in out:
            raise ConfigError(f"unknown section [parameters.{name}] (known: {', '.join(sorted(out))})")
        for key, value in keys.items():
            if key not in out[name]:
                raise ConfigError(f"unknown key parameters.{name}.{key} (known: {', '.join(out[name])})")
            out[name][key] = checked(value, out[name][key], f"parameters.{name}.{key}", key in _WHOLE)
    return MappingProxyType({name: MappingProxyType(keys) for name, keys in out.items()})


def defaults_for(parameters: Parameters, section: str, names: Iterable[str]) -> dict[str, Any]:
    """The configured values of command options or request fields.

    Args:
        parameters: Of the settings.
        section: Section of the parameters.
        names: Names of the options or fields.

    Returns:
        Name -> value, without the names that have no key and the values that are not set.
    """
    keys = parameters[section]
    found = {name: keys.get(name, keys.get(_ALIASES.get(name, ""), UNSET)) for name in names}
    return {name: value for name, value in found.items() if value != UNSET}


def parameters_table(parameters: Parameters, section: str | None = None) -> pd.DataFrame:
    """Every parameter in force and where it comes from.

    Args:
        parameters: Of the settings.
        section: Only this section.

    Returns:
        Frame ``section, key, value, origin`` (``package`` or ``config.toml``). ``ConfigError`` for an unknown section.
    """
    builtin = builtin_parameters()
    if section is not None and section not in builtin:
        raise ConfigError(f"unknown section {section!r} (known: {', '.join(sorted(builtin))})")
    rows = [
        (name, key, value, "package" if value == builtin[name][key] else "config.toml")
        for name, keys in parameters.items()
        for key, value in keys.items()
        if section in {None, name}
    ]
    return pd.DataFrame(rows, columns=["section", "key", "value", "origin"], dtype=object)


def configured[R](section: str) -> Callable[[Callable[..., R]], Callable[..., R]]:
    """Fill the arguments a caller leaves out, or passes as None, from ``settings.parameters[section]``.

    Args:
        section: Section of the parameters.

    Returns:
        A decorator for functions with an argument ``settings``, a :class:`~commodities_quant.config.Settings` (None:
        the package's defaults). Keys of the section that are not arguments of the function are left to the function.
    """

    def decorate(function: Callable[..., R]) -> Callable[..., R]:
        signature = inspect.signature(function)

        @functools.wraps(function)
        def call(*args: Any, **kwargs: Any) -> R:
            bound = signature.bind(*args, **kwargs)
            settings: Any = bound.arguments.get("settings")
            parameters = settings.parameters if settings is not None else builtin_parameters()
            for key, value in parameters[section].items():
                if key in signature.parameters and bound.arguments.get(key) is None and value != UNSET:
                    bound.arguments[key] = value
            return function(*bound.args, **bound.kwargs)

        return call

    return decorate

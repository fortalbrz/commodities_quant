"""Default parameters: ``parameters.toml`` of the package, overridden by ``[parameters.<section>]`` of ``config.toml``.

Precedence: the argument of a call > ``config.toml`` > the package file.
"""

from __future__ import annotations

import functools
import inspect
import math
import tomllib
from collections.abc import Callable, Mapping
from importlib import resources
from types import MappingProxyType
from typing import Any

from commodities_quant.errors import ConfigError

#: Text that stands for "not set" (TOML has no null).
UNSET = "none"

type Parameters = Mapping[str, Mapping[str, Any]]


@functools.cache
def builtin_parameters() -> Parameters:
    """The package's defaults.

    Returns:
        Section -> key -> value.
    """
    text = resources.files("commodities_quant").joinpath("parameters.toml").read_text(encoding="utf-8")
    return MappingProxyType({name: MappingProxyType(keys) for name, keys in tomllib.loads(text).items()})


def _checked(value: Any, default: Any, where: str) -> Any:
    """``value`` if its type fits ``default``: a ``"none"`` default also takes a number, and an integer is a float."""
    number = isinstance(value, int | float) and not isinstance(value, bool)
    if number and not math.isfinite(value):
        raise ConfigError(f"{where} must be a finite number, got {value!r}")
    if default == UNSET:
        fits, wanted = number or value == UNSET, 'a number or "none"'
    elif isinstance(default, float):
        fits, wanted = number, "a number"
    else:
        fits, wanted = type(value) is type(default), f"of type {type(default).__name__}"
    if not fits:
        raise ConfigError(f"{where} must be {wanted}, got {value!r}")
    if isinstance(default, list) and any(type(v) is not type(default[0]) for v in value):
        raise ConfigError(f"{where} must be a list of {type(default[0]).__name__}, got {value!r}")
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
            out[name][key] = _checked(value, out[name][key], f"parameters.{name}.{key}")
    return MappingProxyType({name: MappingProxyType(keys) for name, keys in out.items()})


def configured[R](section: str) -> Callable[[Callable[..., R]], Callable[..., R]]:
    """Fill the arguments a caller leaves out, or passes as None, from ``settings.parameters[section]``.

    Args:
        section: Section of the parameters.

    Returns:
        A decorator for functions whose first argument is a :class:`~commodities_quant.config.Settings`. Keys of the
        section that are not arguments of the function are left to the function.
    """

    def decorate(function: Callable[..., R]) -> Callable[..., R]:
        signature = inspect.signature(function)

        @functools.wraps(function)
        def call(*args: Any, **kwargs: Any) -> R:
            bound = signature.bind(*args, **kwargs)
            settings: Any = next(iter(bound.arguments.values()))
            for key, value in settings.parameters[section].items():
                if key in signature.parameters and bound.arguments.get(key) is None and value != UNSET:
                    bound.arguments[key] = value
            return function(*bound.args, **bound.kwargs)

        return call

    return decorate

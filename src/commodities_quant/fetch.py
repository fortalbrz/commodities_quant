"""Priority fetch: run a product's providers in order and merge their histories (earlier providers win)."""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd

from commodities_quant.contracts import parse_code
from commodities_quant.errors import ConfigError, ContractError
from commodities_quant.models import HISTORY_COLUMNS, empty_history
from commodities_quant.providers import PROVIDERS, build_provider
from commodities_quant.storage import merge_history

if TYPE_CHECKING:
    from commodities_quant.config import Settings
    from commodities_quant.contracts import ContractSpec

logger = logging.getLogger(__name__)

#: Providers that cost money; :func:`commodities_quant.vendor_services.fetch_paid` asks the price first.
PAID_PROVIDERS = frozenset({"databento"})


@dataclass(frozen=True)
class FetchResult:
    """Outcome of :func:`fetch_history` (never an exception for provider failures).

    Attributes:
        history: Merged history (``HISTORY_COLUMNS``), unique on (base_date, contract).
        failed_dates: Report dates whose download failed in any provider (re-fetch them later), sorted.
        errors: One ``"<provider>: <message>"`` line per provider that raised.
    """

    history: pd.DataFrame
    failed_dates: tuple[dt.date, ...]
    errors: tuple[str, ...]


def fetch_history(
    spec: ContractSpec,
    start: dt.date,
    end: dt.date,
    settings: Settings,
    factories: Mapping[str, Callable[..., Any]] = PROVIDERS,
) -> FetchResult:
    """Fetch ``spec`` from each of its providers (``spec.providers``) and merge by priority.

    Every provider is built first (so a configuration error stops the run before any download), then run in order;
    on a (base_date, contract) conflict the earlier provider's row wins. A provider that raises is logged and
    reported in ``errors``; the others still run.

    Args:
        spec: The product.
        start: First base date.
        end: Last base date.
        settings: Supplies ``provider_options``.
        factories: Provider name -> factory (``PROVIDERS`` by default).

    Returns:
        The merged result.

    Raises:
        ConfigError: If the spec has no providers, a name is unknown or paid, options are invalid, or the settings are
            on a paid store.
    """
    if settings.data_source != "free":
        raise ConfigError(f"free providers cannot write into the paid store {settings.data_source!r}")
    if paid := PAID_PROVIDERS.intersection(spec.providers):
        name = min(paid)
        raise ConfigError(f"{spec.root}: {name} is paid and has its own store: use `fetch --provider {name}`")
    if not spec.providers:
        raise ConfigError(f"{spec.root}: no providers configured (set providers in [instruments.{spec.root}])")
    built = [
        (name, build_provider(name, settings.provider_options.get(name, {}), factories)) for name in spec.providers
    ]
    merged = empty_history()
    failed: set[dt.date] = set()
    errors: list[str] = []
    for name, provider in built:
        try:
            frame = _own_rows(provider.curve_history(spec, start, end), spec, name)
            if not frame.empty:
                logger.info("fetch: %s returned %d row(s) for %s", name, len(frame), spec.root)
                merged = merge_history(merged, frame, prefer="old")
        except Exception as exc:
            logger.exception("fetch: provider %s failed for %s", name, spec.root)
            errors.append(f"{name}: {exc}")
        finally:
            failed.update(getattr(provider, "failed_dates", []) or [])
    return FetchResult(history=merged, failed_dates=tuple(sorted(failed)), errors=tuple(errors))


def _own_rows(frame: pd.DataFrame | None, spec: ContractSpec, name: str) -> pd.DataFrame:
    """Check a provider's frame: the history columns must be present; rows of other roots are dropped (logged).

    Args:
        frame: What the provider returned.
        spec: The product fetched.
        name: Provider name, for the log.

    Returns:
        The rows of ``spec.root`` (possibly empty).

    Raises:
        ValueError: If columns of ``HISTORY_COLUMNS`` are missing (reported in ``errors`` by the caller).
    """
    if frame is None or frame.empty:
        return empty_history()
    missing = [c for c in HISTORY_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"returned a frame without column(s) {missing}")
    own = frame["contract"].astype(str).str.upper().map(_root_of) == spec.root
    if not own.all():
        logger.warning(
            "fetch: %s returned %d row(s) of other roots for %s; dropped", name, int((~own).sum()), spec.root
        )
    return frame.loc[own.to_numpy()]


def _root_of(code: str) -> str | None:
    try:
        return parse_code(code).root
    except ContractError:
        return None

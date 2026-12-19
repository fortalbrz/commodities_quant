"""Priority fetch: run a product's providers in order and merge their histories (earlier providers win)."""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.models import empty_history
from commodities_quant.providers import PROVIDERS, build_provider
from commodities_quant.storage import merge_history

if TYPE_CHECKING:
    from commodities_quant.config import Settings
    from commodities_quant.contracts import ContractSpec

logger = logging.getLogger(__name__)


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
        ConfigError: If the spec has no providers, a name is unknown or options are invalid.
    """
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
            frame = provider.curve_history(spec, start, end)
        except Exception as exc:
            logger.exception("fetch: provider %s failed for %s", name, spec.root)
            errors.append(f"{name}: {exc}")
            continue
        finally:
            failed.update(getattr(provider, "failed_dates", []) or [])
        if frame is not None and not frame.empty:
            logger.info("fetch: %s returned %d row(s) for %s", name, len(frame), spec.root)
            merged = merge_history(merged, frame, prefer="old")
    return FetchResult(history=merged, failed_dates=tuple(sorted(failed)), errors=tuple(errors))

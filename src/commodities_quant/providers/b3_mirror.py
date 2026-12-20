"""A product's settlements recovered from its B3 cross-listing (the spec's ``mirror``), e.g. CME ZS from B3 SJC.

B3's SJC settlement is the CME ZS settlement converted to US$ per 60 kg bag, so multiplying by the metadata factor
(and rounding to the ZS tick) yields ZS settlements, including contracts that already EXPIRED and that Yahoo no
longer serves. Coverage is bounded by B3's retention (about 18 months) and by the mirror's lifetime (SJC stops
trading about two weeks before ZS expires). Mirror rows are SETTLEMENT prices; Yahoo rows are closes.
"""

from __future__ import annotations

import datetime as dt
import logging
from typing import Any

import pandas as pd

from commodities_quant.contracts import ContractSpec
from commodities_quant.errors import ContractError
from commodities_quant.models import HISTORY_COLUMNS, empty_history
from commodities_quant.providers.b3 import B3Provider

logger = logging.getLogger(__name__)


def _target_code(code: str, mirror: ContractSpec, spec: ContractSpec) -> str | None:
    try:
        cid = mirror.contract(code)
    except ContractError:
        return None
    return spec.code(cid.year, cid.month)


def mirror_to_spec(frame: pd.DataFrame, spec: ContractSpec) -> pd.DataFrame:
    """Convert a history of ``spec.mirror.spec`` into ``spec``'s contracts, units and calendar.

    Args:
        frame: Long frame with ``HISTORY_COLUMNS`` of the mirror product (e.g. ``SJC<month><yy>``).
        spec: The target product; must have a ``mirror``.

    Returns:
        Frame with ``HISTORY_COLUMNS``: contracts of ``spec``, maturities from its expiry rule, prices multiplied by
        the mirror factor and rounded to its tick. Rows of another root, of a month ``spec`` does not list, dated
        after the target maturity, or dated on a day without a target session (the mirror then repeats a stale
        settlement) are dropped (logged). Empty when ``spec`` has no mirror.
    """
    mirror = spec.mirror
    if mirror is None or frame.empty:
        return empty_history()
    codes = frame["contract"].map(lambda c: _target_code(c, mirror.spec, spec))
    price = frame["last_price"].astype("float64") * mirror.factor
    if mirror.tick:
        price = (price / mirror.tick).round() * mirror.tick
    out = pd.DataFrame({"base_date": pd.to_datetime(frame["base_date"]), "contract": codes, "last_price": price})
    out = out.dropna(subset=["contract"])
    months = out["contract"].map(lambda c: spec.contract(c).month)
    out["maturity"] = pd.to_datetime(out["contract"].map(lambda c: pd.Timestamp(spec.maturity(c))))
    keep = months.isin(spec.months) & (out["base_date"] <= out["maturity"])
    if not keep.all():
        logger.info("b3_mirror: dropped %d row(s) outside the %s calendar", int((~keep).sum()), spec.root)
    session = out["base_date"].map(lambda d: spec.is_session(d.date())).astype(bool)
    stale = keep & ~session
    if stale.any():
        logger.info(
            "b3_mirror: dropped %d row(s) dated on %s holidays (stale carry-forward)", int(stale.sum()), spec.root
        )
    out = out.loc[keep & ~stale]
    out = out.astype({"base_date": "datetime64[ns]", "maturity": "datetime64[ns]", "last_price": "float64"})
    out["contract"] = out["contract"].astype(str)
    return out.loc[:, list(HISTORY_COLUMNS)].sort_values(["base_date", "maturity"]).reset_index(drop=True)


class B3MirrorProvider:
    """Provider of a product's settlements derived from the B3 files of its mirror (see the module docstring)."""

    name = "b3_mirror"

    def __init__(self, b3: B3Provider | None = None, **b3_options: Any) -> None:
        """Create the provider.

        Args:
            b3: B3 provider used for the mirror; a new :class:`B3Provider` with ``b3_options`` when omitted.
            **b3_options: Options of the default :class:`B3Provider` (``pause``, ``timeout``, ``retries`` ...).
        """
        self.b3 = b3 if b3 is not None else B3Provider(**b3_options)

    @property
    def failed_dates(self) -> list[dt.date]:
        """B3 report dates whose download failed during the last call (re-fetch them before B3 drops them)."""
        return list(self.b3.failed_dates)

    def curve_history(self, spec: ContractSpec, start: dt.date, end: dt.date) -> pd.DataFrame:
        """Stacked settlement curves of ``spec`` converted from its mirror's B3 settlements.

        Args:
            spec: The product; needs a ``mirror`` (else empty and logged, nothing downloaded).
            start: First report date.
            end: Last report date.

        Returns:
            History frame of ``spec``; empty when the spec has no mirror or B3 has nothing.
        """
        if spec.mirror is None:
            logger.warning("b3_mirror: no mirror for root %s; skipped", spec.root)
            return empty_history()
        return mirror_to_spec(self.b3.curve_history(spec.mirror.spec, start, end), spec)

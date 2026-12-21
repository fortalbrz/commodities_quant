"""Curve-shape factors from the stored per-contract history, and basis-momentum (Boons and Prado).

Slope is the annualised roll yield between the first two contracts of the held cycle, curvature the change of that
yield along the curve (``y(1,2) - y(2,3)``: positive when the curve is steeper at the front), and curve carry the mean
roll yield over the consecutive pairs, so it uses the whole curve instead of the front two contracts. Basis-momentum is
the trailing return of the first nearby minus that of the second nearby.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from commodities_quant.carry import roll_yield
from commodities_quant.contracts import ContractSpec
from commodities_quant.errors import ConfigError
from commodities_quant.panel import AssetPanel
from commodities_quant.signals.carry import carry_signal
from commodities_quant.signals.momentum import momentum

CURVE_COLUMNS = ("base_date", "slope", "curvature", "carry_curve")


def curve_factors(history: pd.DataFrame | None, spec: ContractSpec, n: int = 4) -> pd.DataFrame:
    """Slope, curvature and whole-curve carry per date.

    Args:
        history: Actual prices (``HISTORY_COLUMNS``).
        spec: The product.
        n: Contracts of the curve used (>= 3); carry is the mean of the ``n - 1`` consecutive roll yields that are
            finite, and needs at least two of them.

    Returns:
        Frame with :data:`CURVE_COLUMNS`, one row per date with prices (empty when nothing is usable). A missing
        contract gives NaN factors that need it, never a substitute contract.

    Raises:
        ConfigError: If ``n < 3``.
    """
    if n < 3:
        raise ConfigError(f"n must be >= 3 contracts, got {n}")
    pairs = [roll_yield(history, spec, near=k, far=k + 1) for k in range(1, n)]
    if pairs[0].empty:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in CURVE_COLUMNS})
    yields = pd.concat([p.set_index("base_date")["roll_yield"] for p in pairs], axis=1)
    out = pd.DataFrame(
        {
            "slope": yields.iloc[:, 0],
            "curvature": yields.iloc[:, 0] - yields.iloc[:, 1],
            "carry_curve": yields.mean(axis=1).where(yields.notna().sum(axis=1) >= 2),
        }
    )
    return out.reset_index()


def curve_signal(
    factors: Mapping[str, pd.DataFrame], panel: AssetPanel, column: str = "slope", window: int = 1
) -> pd.DataFrame:
    """One curve factor per asset on the panel's traded rows (no fill), trailing mean over ``window`` own rows.

    Args:
        factors: Asset -> :func:`curve_factors` frame.
        panel: The assets.
        column: ``slope``, ``curvature`` or ``carry_curve``.
        window: Trailing rows averaged (>= 1).

    Returns:
        Score frame on the panel; NaN for assets without a frame (logged).

    Raises:
        ConfigError: On an unknown ``column`` or ``window < 1``.
    """
    if column not in CURVE_COLUMNS[1:]:
        raise ConfigError(f"column must be one of {', '.join(CURVE_COLUMNS[1:])}, got {column!r}")
    frames = {a: f.rename(columns={column: "roll_yield"}) for a, f in factors.items() if column in f.columns}
    return carry_signal(frames, panel, window)


def basis_momentum(front: AssetPanel, second: AssetPanel, lookback: int = 252, skip: int = 0) -> pd.DataFrame:
    """``momentum(front) - momentum(second)``: the first nearby's trailing return minus the second nearby's.

    Args:
        front: Panel of the first-nearby series (``depth=1``).
        second: Panel of the second-nearby series (``depth=2``), same asset names.
        lookback: Window length back from ``t`` (rows).
        skip: Most recent rows left out.

    Returns:
        Score frame on the front panel; NaN for an asset the second panel lacks.
    """
    near = momentum(front, lookback, skip)
    far = momentum(second, lookback, skip).reindex(index=near.index, columns=near.columns)
    return near - far

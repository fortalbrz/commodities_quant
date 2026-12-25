"""Regime and machine-learning reports on one series or one panel, with in-sample and out-of-sample rows kept apart.

No I/O: :mod:`commodities_quant.services` loads the stored data and calls these.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.ml import MLResult, ridge_signal
from commodities_quant.panel import AssetPanel
from commodities_quant.regime import RegimeResult, cusum, hmm_filter

_YEAR = 252


@dataclass(frozen=True)
class WindowRule:
    """How the automatic training window is chosen.

    Attributes:
        full: Rows of a full window.
        full_history: Rows of history from which it is used; below, half the history.
        minimum: Smallest window.
        lookbacks: Lookbacks of the ridge features with a full window.
        short_lookbacks: And with a shorter one.
    """

    full: int = 756
    full_history: int = 1008
    minimum: int = 250
    lookbacks: Sequence[int] = (21, 63, 126, 252)
    short_lookbacks: Sequence[int] = (5, 21, 63)

    def __post_init__(self) -> None:
        """Check the rule."""
        if not (1 <= self.minimum <= self.full <= self.full_history):
            raise ConfigError(
                f"model_window needs 1 <= minimum <= full <= full_history, got {self.minimum}, {self.full}, "
                f"{self.full_history}"
            )


def fit_window(rows: int, rule: WindowRule | None = None) -> tuple[int, str]:
    """The training window for a history of ``rows`` rows.

    Args:
        rows: Rows available.
        rule: The rule (default: :class:`WindowRule`'s).

    Returns:
        ``(window, note)``: 756 rows when there are at least 1,008, otherwise half of them and at least 250. The note is
        empty for a full window.
    """
    rule = rule or WindowRule()
    if rows >= rule.full_history:
        return rule.full, ""
    window = min(rule.full, max(rule.minimum, rows // 2))
    if rows <= rule.minimum:
        return window, f"only {rows} rows; at least {rule.minimum} are needed to fit and more to test"
    return window, f"short history: {rows} rows, fitted on {window} instead of {rule.full}"


@dataclass(frozen=True)
class RegimeRun:
    """Outcome of :func:`regime_report`.

    Attributes:
        asset: Its name.
        result: The filtered HMM; state 0 is the calmest.
        shifts: The CUSUM of :func:`~commodities_quant.regime.cusum` (``signal`` is +1 or -1 where the mean shifted).
        states: Per state: ``mean`` and ``volatility`` a year, ``expected_days`` of a stay, and the share of the
            ``in_sample`` and ``out_of_sample`` rows whose most likely state it is.
        fit_rows: Rows the model was fitted on.
        as_of: Last row.
        note: Why the window is short, or empty.
    """

    asset: str
    result: RegimeResult
    shifts: pd.DataFrame
    states: pd.DataFrame
    fit_rows: int
    as_of: pd.Timestamp | None
    note: str


def regime_report(
    returns: pd.Series,
    asset: str,
    n_states: int = 2,
    fit_rows: int | None = None,
    k: float = 0.5,
    h: float = 5.0,
    rule: WindowRule | None = None,
) -> RegimeRun:
    """Volatility regimes and mean shifts of one return series.

    Args:
        returns: Daily returns by date.
        asset: Its name.
        n_states: Hidden states (2 to 4).
        fit_rows: Rows the HMM is fitted on, from the first (default: :func:`fit_window`).
        k: CUSUM allowance in standard deviations.
        h: CUSUM threshold in standard deviations.
        rule: Of the automatic window.

    Returns:
        The run; the states are NaN when the history is shorter than the window. ``ConfigError`` on bad arguments.
    """
    auto, note = fit_window(len(returns), rule)
    window = auto if fit_rows is None else fit_rows
    result = hmm_filter(returns, n_states=n_states, fit_rows=window)
    likely = result.prob.dropna().idxmax(axis=1)
    inside = result.in_sample.reindex(likely.index)
    share = {
        name: likely[rows]
        .value_counts(normalize=True)
        .reindex(range(n_states), fill_value=0.0 if rows.any() else np.nan)
        for name, rows in (("in_sample", inside), ("out_of_sample", ~inside))
    }
    with np.errstate(divide="ignore"):
        stay = 1.0 / (1.0 - np.diag(result.trans))
    states = pd.DataFrame(
        {"mean": result.means * _YEAR, "volatility": result.sigmas * math.sqrt(_YEAR), "expected_days": stay, **share},
        index=pd.RangeIndex(n_states, name="state"),
    )
    as_of = pd.Timestamp(returns.index[-1]) if len(returns) else None
    return RegimeRun(asset, result, cusum(returns, k=k, h=h), states, window, as_of, note if fit_rows is None else "")


@dataclass(frozen=True)
class MLRun:
    """Outcome of :func:`ml_report`.

    Attributes:
        result: Out-of-sample predictions and scores (None when no asset has data).
        train_rows: Rows of each training window.
        lookbacks: Lookbacks of the return features.
        first_prediction: First out-of-sample date (None when there is none).
        latest: Last prediction per asset, in standard deviations of the ``horizon``-day return.
        note: Why the window is short, or empty.
        assets: Assets used.
        skipped: Asset -> reason.
    """

    result: MLResult | None
    train_rows: int
    lookbacks: tuple[int, ...]
    first_prediction: pd.Timestamp | None
    latest: pd.Series
    note: str
    assets: list[str] = field(default_factory=list)
    skipped: Mapping[str, str] = field(default_factory=dict)

    @property
    def pred(self) -> pd.DataFrame:
        """The out-of-sample predictions (empty without a result)."""
        return self.result.pred if self.result is not None else pd.DataFrame()


def ml_report(
    panel: AssetPanel,
    extra: Mapping[str, pd.DataFrame] | None = None,
    horizon: int = 5,
    train_rows: int | None = None,
    step: int = 63,
    alpha: float = 10.0,
    skipped: Mapping[str, str] | None = None,
    rule: WindowRule | None = None,
) -> MLRun:
    """Walk-forward ridge predictions of a panel, up to its last row.

    Args:
        panel: The assets.
        extra: Feature name -> frame on the panel's dates and assets, known on each date.
        horizon: Rows predicted ahead.
        train_rows: Rows of each training window (default: :func:`fit_window`).
        step: Rows between refits.
        alpha: Ridge penalty per training sample.
        skipped: Passed through to the result.
        rule: Of the automatic window and the lookbacks.

    Returns:
        The run. ``ConfigError`` on bad arguments.
    """
    rule = rule or WindowRule()
    auto, note = fit_window(len(panel.pnl), rule)
    window = auto if train_rows is None else train_rows
    lookbacks = tuple(rule.lookbacks if window >= rule.full else rule.short_lookbacks)
    result = ridge_signal(panel, horizon, lookbacks, window, step, alpha, extra=extra, tail=True)
    some = result.pred.dropna(how="all")
    first = pd.Timestamp(some.index[0]) if len(some) else None
    latest = result.pred.iloc[-1] if len(result.pred) else pd.Series(dtype=float)
    shown = note if train_rows is None else ""
    return MLRun(
        result, window, lookbacks, first, latest, shown, list(map(str, panel.pnl.columns)), dict(skipped or {})
    )

"""A pooled ridge-regression signal, evaluated out of sample by purged walk-forward.

Features per asset and date are the trailing returns over several lookbacks divided by ``sigma * sqrt(lookback)``;
the label is the next ``horizon`` rows' pnl divided by the same-date ``sigma``. One model is fitted on all assets
together, on the rows ``[start - train_rows, start - horizon)`` (the last ``horizon`` rows are purged: their labels
reach into the test window), and predicts the next ``step`` rows; then it is refitted. Predictions before the first
window are NaN. Plain NumPy: the closed-form ridge on standardised features (no intercept penalty).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from commodities_quant.errors import ConfigError
from commodities_quant.panel import AssetPanel
from commodities_quant.signals._windows import per_asset, rolling_sum
from commodities_quant.signals.positions import rolling_sigma
from commodities_quant.validation import Split, walk_forward

logger = logging.getLogger(__name__)

MIN_TRAIN_ROWS = 100
MIN_SAMPLES = 50


@dataclass(frozen=True)
class MLResult:
    """Out-of-sample predictions and their evaluation.

    Attributes:
        pred: Predicted label (``horizon``-row return in sigma units) on the panel; NaN outside the test windows.
        ic: Pearson correlation of prediction and realised label over the out-of-sample rows (NaN if none).
        rank_ic: Mean over dates of the cross-sectional Spearman correlation (NaN with fewer than 3 assets).
        hit_rate: Share of out-of-sample rows where the prediction has the realised label's sign.
        r2_oos: ``1 - SSE / sum(label^2)``: against a zero forecast (negative = worse than predicting nothing).
        n_obs: Out-of-sample (asset, date) pairs scored.
        coef: Ridge coefficients per refit (standardised features), one row per refit.
        refits: First test row of each window.
        train_end: Last training row of each window.
    """

    pred: pd.DataFrame
    ic: float
    rank_ic: float
    hit_rate: float
    r2_oos: float
    n_obs: int
    coef: pd.DataFrame
    refits: list[int]
    train_end: list[int]


def _check(horizon: int, alpha: float, lookbacks: tuple[int, ...], train_rows: int, step: int) -> None:
    if horizon < 1 or not alpha >= 0 or step < 1 or train_rows < MIN_TRAIN_ROWS:
        raise ConfigError(
            f"need horizon >= 1, alpha >= 0, step >= 1, train_rows >= {MIN_TRAIN_ROWS}; "
            f"got {horizon}, {alpha}, {step}, {train_rows}"
        )
    if not lookbacks or len(set(lookbacks)) < len(lookbacks) or min(lookbacks) < 2:
        raise ConfigError(f"lookbacks must be distinct integers >= 2, got {lookbacks}")


def _ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    z = (x - mu) / sd
    ym = float(y.mean())
    w = np.linalg.solve(z.T @ z + alpha * len(z) * np.eye(z.shape[1]), z.T @ (y - ym))
    return w, mu, sd, ym


def _rank_ic(pred: pd.DataFrame, label: pd.DataFrame) -> float:
    both = pred.where(label.notna()), label.where(pred.notna())
    ok = both[0].notna().sum(axis=1) >= 3
    if not ok.any():
        return float("nan")
    return float(both[0][ok].rank(axis=1).corrwith(both[1][ok].rank(axis=1), axis=1).mean())


def _windows(n_rows: int, train_rows: int, step: int, horizon: int, tail: bool) -> list[Split]:
    out = walk_forward(n_rows, train_rows, step, horizon=horizon) if train_rows + step <= n_rows else []
    start = train_rows + step * len(out)
    if tail and start < n_rows:
        out.append(Split(np.arange(start - train_rows, start - horizon), np.arange(start, n_rows)))
    return out


def ridge_signal(
    panel: AssetPanel,
    horizon: int = 5,
    lookbacks: tuple[int, ...] = (21, 63, 126, 252),
    train_rows: int = 756,
    step: int = 63,
    alpha: float = 10.0,
    extra: Mapping[str, pd.DataFrame] | None = None,
    tail: bool = False,
) -> MLResult:
    """Walk-forward pooled ridge regression of the next ``horizon`` rows' return on trailing returns and other features.

    Args:
        panel: The assets.
        horizon: Rows the label looks ahead (>= 1).
        lookbacks: Trailing windows of the features (distinct, >= 2).
        train_rows: Rows of each training window (>= 100).
        step: Rows predicted between refits (>= 1); a final partial window is predicted only with ``tail``.
        alpha: Ridge penalty per training sample (>= 0).
        extra: Feature name -> frame of values known on each date, aligned to the panel's dates and assets. A row that
            lacks one of them is neither trained on nor predicted.
        tail: Also predict the rows after the last full step, with a model fitted right before them.

    Returns:
        :class:`MLResult`; predictions are NaN (and it is logged) when the panel is shorter than one window.
        ``ConfigError`` on invalid arguments.
    """
    _check(horizon, alpha, lookbacks, train_rows, step)
    n_rows = len(panel.pnl)
    sigma = rolling_sigma(panel, 60).where(lambda s: s > 0)
    feats = {
        f"r{lb}": per_asset(panel.pnl, panel.traded, lambda u, lb=lb: rolling_sum(u, lb, np)) / (sigma * lb**0.5)
        for lb in lookbacks
    }
    for name, frame in (extra or {}).items():
        if name in feats:
            raise ConfigError(f"extra feature {name!r} has the name of a return feature")
        feats[name] = frame.reindex(index=panel.pnl.index, columns=panel.pnl.columns)
    label = panel.pnl.fillna(0.0).rolling(horizon).sum().shift(-horizon) / sigma
    pred = pd.DataFrame(np.nan, index=panel.pnl.index, columns=panel.pnl.columns)
    names = list(feats)
    empty = pd.DataFrame(columns=names, dtype=float)
    needed = train_rows + (1 if tail else step)
    if needed > n_rows or train_rows <= horizon:
        logger.warning("ml: %d rows are fewer than one walk-forward window (%d); NaN", n_rows, needed)
        nan = float("nan")
        return MLResult(pred, nan, nan, nan, nan, 0, empty, [], [])
    cube = np.stack([feats[n].to_numpy(dtype=float) for n in names], axis=-1)  # (T, N, F)
    y_all = label.to_numpy(dtype=float)
    coefs, refits, ends = [], [], []
    for sp in _windows(n_rows, train_rows, step, horizon, tail):
        x, y = cube[sp.train].reshape(-1, len(names)), y_all[sp.train].reshape(-1)
        ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
        if ok.sum() < MIN_SAMPLES:
            logger.warning("ml: window at row %d has %d usable samples; skipped", sp.test[0], int(ok.sum()))
            continue
        w, mu, sd, ym = _ridge(x[ok], y[ok], alpha)
        xt = cube[sp.test]
        z = (xt - mu) / sd
        out = np.where(np.isfinite(xt).all(axis=-1), z @ w + ym, np.nan)
        pred.iloc[sp.test[0] : sp.test[-1] + 1] = out
        coefs.append(w)
        refits.append(int(sp.test[0]))
        ends.append(int(sp.train[-1]))
    coef = pd.DataFrame(coefs, index=panel.pnl.index[refits], columns=names) if coefs else empty
    p, a = pred.to_numpy(dtype=float), y_all
    ok = np.isfinite(p) & np.isfinite(a)
    n_obs = int(ok.sum())
    if n_obs < 2:
        return MLResult(pred, float("nan"), float("nan"), float("nan"), float("nan"), n_obs, coef, refits, ends)
    pv, av = p[ok], a[ok]
    ic = float(np.corrcoef(pv, av)[0, 1]) if pv.std() > 0 and av.std() > 0 else float("nan")
    hit = float((np.sign(pv) == np.sign(av)).mean())
    r2 = 1.0 - float(((av - pv) ** 2).sum() / (av**2).sum())
    return MLResult(pred, ic, _rank_ic(pred, label), hit, r2, n_obs, coef, refits, ends)

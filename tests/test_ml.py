"""Ridge signal evaluated by purged walk-forward: planted predictor vs noise, point in time, determinism."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.ml import MLResult, ridge_signal
from commodities_quant.panel import AssetPanel, asset_panel


def _world(trend: float, seed: int = 0, n_assets: int = 6, n: int = 2200) -> AssetPanel:
    """Returns = a persistent drift (AR(1), 0.985) of size ``trend`` x 1.2 % + noise; ``trend=0`` is pure noise."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2010-01-04", periods=n)
    frames = {}
    for i in range(n_assets):
        mean = np.zeros(n)
        if trend:
            shocks = rng.normal(0, trend * 0.012 * np.sqrt(1 - 0.985**2), n)
            for t in range(1, n):
                mean[t] = 0.985 * mean[t - 1] + shocks[t]
        frames[f"A{i}"] = pd.DataFrame({"base_date": days, "ret": mean + rng.normal(0, 0.012, n)})
    return asset_panel(frames)


def test_planted_predictor_has_positive_oos_ic_and_noise_does_not() -> None:
    signal, noise = ridge_signal(_world(0.15)), ridge_signal(_world(0.0))
    assert isinstance(signal, MLResult)
    assert signal.ic > 0.08
    assert signal.hit_rate > 0.52
    assert signal.r2_oos > 0.0
    assert abs(noise.ic) < 0.05
    assert noise.r2_oos < 0.005


def test_predictions_start_after_the_first_training_window() -> None:
    res = ridge_signal(_world(0.1), train_rows=500, step=50)
    assert res.pred.iloc[:500].isna().all().all()
    assert res.pred.iloc[500:550].notna().any().any()
    assert 0 < res.n_obs <= int(res.pred.notna().sum().sum())
    assert list(res.coef.columns) == ["r21", "r63", "r126", "r252"]
    assert len(res.coef) == len(res.refits)


def test_prediction_is_point_in_time() -> None:
    panel = _world(0.1, n=1500)
    full = ridge_signal(panel, train_rows=600, step=100, horizon=5)
    cut = asset_panel(
        {
            str(c): pd.DataFrame({"base_date": panel.pnl.index[:1100], "ret": panel.pnl[c].to_numpy()[:1100]})
            for c in panel.pnl
        }
    )
    short = ridge_signal(cut, train_rows=600, step=100, horizon=5)
    done = len(short.refits) * 100 + 600  # rows covered by whole test windows of the short panel
    assert len(short.refits) >= 4
    pd.testing.assert_frame_equal(full.pred.iloc[:done], short.pred.iloc[:done])


def test_training_is_purged_by_the_horizon() -> None:
    res = ridge_signal(_world(0.1), train_rows=500, step=100, horizon=10)
    assert all(
        last_train_row <= start - 10 - 1 for start, last_train_row in zip(res.refits, res.train_end, strict=True)
    )


def test_deterministic_and_short_input_is_an_error_free_nan() -> None:
    a, b = ridge_signal(_world(0.1)), ridge_signal(_world(0.1))
    pd.testing.assert_frame_equal(a.pred, b.pred)
    short = ridge_signal(_world(0.1, n=300))
    assert short.pred.isna().all().all()
    assert np.isnan(short.ic)


@pytest.mark.parametrize(
    "kwargs",
    [{"horizon": 0}, {"alpha": -1.0}, {"lookbacks": ()}, {"step": 0}, {"train_rows": 50}, {"lookbacks": (21, 21)}],
)
def test_bad_arguments(kwargs) -> None:
    with pytest.raises(ConfigError):
        ridge_signal(_world(0.0, n=800), **kwargs)


# --- extra features and the newest rows ------------------------------------------------------------------------------


def _with_driver(n: int = 900, seed: int = 0) -> tuple[AssetPanel, pd.DataFrame]:
    """Three assets whose next return follows a known driver that past returns do not show."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-01", periods=n)
    driver = pd.DataFrame(rng.normal(size=(n, 3)), index=days, columns=list("ABC"))
    ret = 0.01 * (0.4 * driver.shift(1).fillna(0.0) + rng.normal(size=(n, 3)))
    frames = {a: pd.DataFrame({"base_date": days, "ret": ret[a].to_numpy()}) for a in "ABC"}
    return asset_panel(frames), driver


def test_an_extra_feature_adds_what_returns_do_not_know() -> None:
    panel, driver = _with_driver()
    args = {"train_rows": 500, "horizon": 1}
    plain, rich = ridge_signal(panel, **args), ridge_signal(panel, extra={"driver": driver}, **args)
    assert abs(plain.ic) < 0.1
    assert rich.ic > 0.25
    assert "driver" in rich.coef.columns


def test_a_row_without_the_extra_feature_has_no_prediction() -> None:
    panel, driver = _with_driver()
    day = panel.pnl.index[700]
    driver.loc[day, "A"] = np.nan
    pred = ridge_signal(panel, train_rows=500, extra={"driver": driver.drop(columns="C")}).pred
    assert np.isnan(pred.loc[day, "A"])
    assert np.isfinite(pred.loc[day, "B"])
    assert pred["C"].isna().all()


def test_extra_feature_names_are_checked() -> None:
    panel, driver = _with_driver(n=600)
    with pytest.raises(ConfigError, match="r21"):
        ridge_signal(panel, train_rows=300, extra={"r21": driver})


def test_tail_predicts_the_newest_rows_and_changes_nothing_before() -> None:
    panel, _ = _with_driver(n=870)
    base = ridge_signal(panel, train_rows=500, step=100)
    full = ridge_signal(panel, train_rows=500, step=100, tail=True)
    assert base.pred.iloc[800:].isna().all().all()
    assert full.pred.iloc[800:].notna().all().all()
    pd.testing.assert_frame_equal(base.pred.iloc[:800], full.pred.iloc[:800])
    assert full.train_end[-1] == 800 - 5 - 1
    only = ridge_signal(panel, train_rows=820, step=100, tail=True)  # no full step at all
    assert only.refits == [820]

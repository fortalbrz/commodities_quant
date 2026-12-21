"""Exogenous signals from user-supplied files, aligned as of their release date (COT, fundamentals, weather)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.exogenous import (
    align_release,
    cot_pressure,
    cot_signal,
    degree_days,
    enso_regime,
    load_cot,
    seasonal_anomaly,
    stocks_to_use,
    surprise_z,
)
from commodities_quant.panel import asset_panel

DAYS = pd.bdate_range("2024-01-01", periods=60)


def _cot_raw(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-02", periods=n, freq="7D")  # Tuesdays
    rows = []
    for name in ("SOYBEANS - CHICAGO BOARD OF TRADE", "CORN - CHICAGO BOARD OF TRADE"):
        oi = rng.integers(400_000, 600_000, n)
        rows.append(
            pd.DataFrame(
                {
                    "Report_Date_as_YYYY-MM-DD": dates.strftime("%Y-%m-%d"),
                    "Market_and_Exchange_Names": name,
                    "Open_Interest_All": oi,
                    "Prod_Merc_Positions_Long_All": (oi * rng.uniform(0.1, 0.3, n)).astype(int),
                    "Prod_Merc_Positions_Short_All": (oi * rng.uniform(0.2, 0.4, n)).astype(int),
                    "M_Money_Positions_Long_All": (oi * rng.uniform(0.1, 0.3, n)).astype(int),
                    "M_Money_Positions_Short_All": (oi * rng.uniform(0.05, 0.2, n)).astype(int),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_align_release_shows_a_value_only_from_its_release_date() -> None:
    frame = pd.DataFrame({"date": ["2024-01-02", "2024-01-09"], "value": [1.0, 2.0]})
    out = align_release(frame, DAYS, value="value", date_col="date", lag_days=3)
    assert pd.isna(out.loc["2024-01-04"])  # Thursday: Tuesday data is released on Friday
    assert out.loc["2024-01-05"] == 1.0
    assert out.loc["2024-01-11"] == 1.0  # the 9th's data is released on the 12th
    assert out.loc["2024-01-12"] == 2.0
    assert out.index.equals(DAYS)


def test_align_release_explicit_release_column_wins_and_max_age() -> None:
    frame = pd.DataFrame(
        {"date": ["2024-01-02"], "released": ["2024-01-08"], "value": [5.0]},
    )
    out = align_release(frame, DAYS, "value", "date", release_col="released", lag_days=99, max_age_days=10)
    assert pd.isna(out.loc["2024-01-05"])
    assert out.loc["2024-01-08"] == 5.0
    assert out.loc["2024-01-18"] == 5.0
    assert pd.isna(out.loc["2024-01-19"])  # older than 10 days: stale


def test_align_release_duplicates_nan_and_schema() -> None:
    frame = pd.DataFrame({"date": ["2024-01-02", "2024-01-02", "2024-01-05"], "value": [1.0, 3.0, np.nan]})
    out = align_release(frame, DAYS, "value", "date")
    assert out.loc["2024-01-02"] == 3.0  # later row of the same release wins
    assert out.loc["2024-01-08"] == 3.0  # the NaN row never replaces a known value
    with pytest.raises(ConfigError, match="column"):
        align_release(frame, DAYS, "nope", "date")
    with pytest.raises(ConfigError, match="lag_days"):
        align_release(frame, DAYS, "value", "date", lag_days=-1)


def test_load_cot_maps_columns_and_checks_schema(tmp_path) -> None:
    raw = _cot_raw(5)
    path = tmp_path / "cot.csv"
    raw.to_csv(path, index=False)
    for source in (path, raw):
        out = load_cot(source)
        assert list(out.columns) == [
            "report_date",
            "market",
            "open_interest",
            "prod_long",
            "prod_short",
            "mm_long",
            "mm_short",
        ]
        assert pd.api.types.is_datetime64_any_dtype(out["report_date"])
        assert len(out) == 10
    with pytest.raises(ConfigError, match="Open_Interest_All"):
        load_cot(raw.drop(columns="Open_Interest_All"))
    with pytest.raises(ConfigError, match="not found"):
        load_cot(tmp_path / "missing.csv")
    renamed = raw.rename(columns={"Open_Interest_All": "oi"})
    assert len(load_cot(renamed, columns={"open_interest": "oi"})) == 10


def test_cot_pressure_exact() -> None:
    cot = pd.DataFrame(
        {
            "report_date": pd.to_datetime(["2024-01-02", "2024-01-09"]),
            "market": "SOYBEANS - CBOT",
            "open_interest": [1000, 0],
            "prod_long": [200, 1],
            "prod_short": [400, 1],
            "mm_long": [300, 1],
            "mm_short": [100, 1],
        }
    )
    out = cot_pressure(cot, "soybeans")
    assert out["hedging"].iloc[0] == pytest.approx(-0.2)
    assert out["speculative"].iloc[0] == pytest.approx(0.2)
    assert np.isnan(out["hedging"].iloc[1])  # no open interest: NaN, never inf
    with pytest.raises(ConfigError, match="market"):
        cot_pressure(cot, "wheat")


def test_cot_signal_is_a_centred_percentile_known_only_after_release() -> None:
    cot = load_cot(_cot_raw())
    days = pd.bdate_range("2018-01-01", "2021-12-31")
    panel = asset_panel(
        {"ZS": pd.DataFrame({"base_date": days, "ret": 0.0}), "ZC": pd.DataFrame({"base_date": days, "ret": 0.0})}
    )
    sig = cot_signal(cot, panel, {"ZS": "SOYBEANS", "ZC": "CORN"}, column="speculative", window=52)
    vals = sig.to_numpy()[np.isfinite(sig.to_numpy())]
    assert len(vals) > 1000
    assert ((vals >= -1.0) & (vals <= 1.0)).all()
    assert sig["ZS"].iloc[:10].isna().all()
    first = pd.Timestamp(str(sig["ZS"].first_valid_index()))
    assert first >= pd.Timestamp("2018-01-02") + pd.Timedelta(days=3)  # release lag
    short = cot_signal(
        cot[cot["report_date"] <= "2019-06-01"],
        panel,
        {"ZS": "SOYBEANS", "ZC": "CORN"},
        column="speculative",
        window=52,
    )
    common = short["ZS"].dropna().index
    pd.testing.assert_series_equal(
        sig["ZS"].loc[common[common <= "2019-06-04"]], short["ZS"].loc[common[common <= "2019-06-04"]]
    )


def test_cot_signal_unknown_market_is_nan_and_logged(caplog) -> None:
    cot = load_cot(_cot_raw(80))
    days = pd.bdate_range("2018-01-01", periods=300)
    panel = asset_panel({"GC": pd.DataFrame({"base_date": days, "ret": 0.0})})
    sig = cot_signal(cot, panel, {"GC": "GOLD"}, column="hedging", window=26)
    assert sig["GC"].isna().all()
    assert "GOLD" in caplog.text
    with pytest.raises(ConfigError, match="column"):
        cot_signal(cot, panel, {"GC": "GOLD"}, column="nope")


def test_stocks_to_use_and_seasonal_anomaly_exact() -> None:
    assert stocks_to_use(pd.Series([10.0, 5.0]), pd.Series([100.0, 0.0])).iloc[0] == pytest.approx(0.1)
    assert np.isnan(stocks_to_use(pd.Series([10.0, 5.0]), pd.Series([100.0, 0.0])).iloc[1])
    idx = pd.date_range("2018-01-31", periods=84, freq="ME")
    base = pd.Series(np.tile(np.arange(12.0), 7), index=idx)  # a perfect seasonal pattern
    anomaly = seasonal_anomaly(base, years=3)
    assert anomaly.iloc[:36].isna().all()  # needs 3 earlier years
    assert anomaly.iloc[36:].abs().max() == pytest.approx(0.0)
    bumped = base.copy()
    bumped.iloc[60] += 4.0
    assert seasonal_anomaly(bumped, years=3).iloc[60] == pytest.approx(4.0)
    assert seasonal_anomaly(bumped, years=3).iloc[:60].equals(anomaly.iloc[:60])  # past rows do not see the bump


def test_surprise_z_uses_only_past_surprises() -> None:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2015-01-31", periods=120, freq="ME")
    expected = pd.Series(100.0, index=idx)
    actual = expected + rng.normal(0, 2.0, 120)
    z = surprise_z(actual, expected, min_obs=12)
    assert z.iloc[:12].isna().all()
    assert abs(z.iloc[12:].std() - 1.0) < 0.25
    spike = actual.copy()
    spike.iloc[100] += 50.0
    z2 = surprise_z(spike, expected, min_obs=12)
    assert z2.iloc[100] > 5.0
    assert z2.iloc[:100].equals(z.iloc[:100])
    with pytest.raises(ConfigError, match="min_obs"):
        surprise_z(actual, expected, min_obs=1)


def test_degree_days_exact() -> None:
    dd = degree_days(pd.Series([0.0, 18.3, 30.0]), base=18.3)
    np.testing.assert_allclose(dd["hdd"], [18.3, 0.0, 0.0])
    np.testing.assert_allclose(dd["cdd"], [0.0, 0.0, 11.7])


def test_enso_regime_is_confirmed_only_after_a_run() -> None:
    oni = pd.Series(
        [0.1, 0.6, 0.7, 0.8, 0.9, 1.0, 0.4, -0.6, -0.7, -0.8, -0.9, -1.0, -1.1],
        index=pd.date_range("2020-01-31", periods=13, freq="ME"),
    )
    out = enso_regime(oni, threshold=0.5, min_run=5)
    assert out.tolist()[:4] == [0, 0, 0, 0]
    assert out.iloc[4] == 0  # only four months >= 0.5 so far
    assert out.iloc[5] == 1  # months 1-5 all >= 0.5: confirmed on the fifth
    assert out.iloc[6] == 0
    assert out.iloc[11] == -1
    assert out.iloc[12] == -1
    with pytest.raises(ConfigError, match="threshold"):
        enso_regime(oni, threshold=0.0)


def test_cot_scores_go_stale_and_wait_for_the_next_trading_day() -> None:
    """A table that ends must not feed a frozen score for years; Friday's release is usable from Monday (review fix)."""
    cot = load_cot(_cot_raw(120))
    days = pd.bdate_range("2018-01-01", "2024-12-31")
    panel = asset_panel({"ZS": pd.DataFrame({"base_date": days, "ret": 0.0})})
    sig = cot_signal(cot, panel, {"ZS": "SOYBEANS"}, column="hedging", window=26)["ZS"]
    last_report = cot["report_date"].max()
    assert sig.loc[last_report + pd.Timedelta(days=60) :].isna().all()
    friday = last_report - pd.Timedelta(days=7) + pd.Timedelta(days=3)  # the previous Tuesday's Friday release
    assert sig.loc[friday] == sig.loc[friday - pd.Timedelta(days=1)]  # not visible on the Friday itself


def test_seasonal_anomaly_never_looks_at_the_current_or_later_observations() -> None:
    idx = pd.date_range("2018-01-31", periods=60, freq="ME")
    s = pd.Series(np.random.default_rng(0).normal(size=60), index=idx)
    full = seasonal_anomaly(s, years=1, tol_days=400)
    cut = seasonal_anomaly(s.iloc[:40], years=1, tol_days=400)
    pd.testing.assert_series_equal(full.iloc[:40], cut)


def test_align_release_rejects_bad_indexes_with_config_errors() -> None:
    frame = pd.DataFrame({"date": ["2024-01-02"], "value": [1.0]})
    with pytest.raises(ConfigError, match="index"):
        align_release(frame, DAYS.tz_localize("UTC"), "value", "date")
    with pytest.raises(ConfigError, match="index"):
        align_release(frame, DAYS[::-1], "value", "date")
    ms = DAYS.astype("datetime64[ms]")
    assert align_release(frame, ms, "value", "date").notna().any()

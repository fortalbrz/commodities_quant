"""Risk: VaR/ES estimator, the book, historical and parametric VaR."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError, gpu_available
from commodities_quant.backtest import BacktestResult
from commodities_quant.options import black76_greeks
from commodities_quant.risk import (
    _scenario_block,
    _sqrt_cov,
    book,
    historical_var,
    load_portfolio,
    monte_carlo_var,
    parametric_var,
    risk_returns,
    var_es,
)
from commodities_quant.special import norm_pdf, norm_ppf
from commodities_quant.surface import VolSurface

AS_OF = pd.Timestamp("2026-12-01")
DAYS = pd.bdate_range(end=AS_OF, periods=600)
UNITS = {"A": "US$/bu", "B": "US$/bbl"}


def returns(n: int = 600, seed: int = 0, roots=("A", "B")) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.multivariate_normal([0, 0], [[1e-4, 4e-5], [4e-5, 2.25e-4]], n)[:, : len(roots)]
    return pd.DataFrame(x, index=DAYS[-n:], columns=list(roots))


def futures(qa: float = 100.0, qb: float = -50.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "underlying": ["A", "B"],
            "kind": ["F", "F"],
            "strike": np.nan,
            "expiry": pd.NaT,
            "quantity": [qa, qb],
            "forward": [10.0, 70.0],
        }
    )


def test_var_es_hand_numbers() -> None:
    pnl = np.array([-5, -1, 0, 2, 3, -10, 4, 1, -2, 6], dtype=float)
    assert var_es(pnl, 0.8) == (5.0, 7.5)
    assert var_es(pnl, 0.99) == (10.0, 10.0)
    assert var_es(-np.arange(100.0), 0.99) == (99.0, 99.0)  # ceil(100 * 0.01) = 1, not 2
    frame = pd.DataFrame({"net": pnl})
    assert var_es(BacktestResult(frame, pd.DataFrame()), 0.8) == (5.0, 7.5)
    assert var_es(pd.Series([np.nan, -1.0, 1.0]), 0.5) == (1.0, 1.0)
    for bad in (1.0, 0.0, 1.5):
        with pytest.raises(ConfigError, match="level"):
            var_es(pnl, bad)


def test_book_validation(tmp_path) -> None:
    with pytest.raises(ConfigError, match="forward"):
        book(futures().drop(columns="forward"), AS_OF, UNITS)
    with pytest.raises(ConfigError, match="kind"):
        book(futures().assign(kind=["F", "Z"]), AS_OF, UNITS)
    opt = pd.DataFrame(
        {
            "underlying": ["A"],
            "kind": ["C"],
            "strike": [np.nan],
            "expiry": [AS_OF + pd.Timedelta(days=30)],
            "quantity": [1.0],
            "forward": [10.0],
            "vol": [0.3],
        }
    )
    with pytest.raises(ConfigError, match="strike"):
        book(opt, AS_OF, UNITS)
    with pytest.raises(ConfigError, match="vol"):
        book(opt.assign(strike=10.0, vol=np.nan), AS_OF, UNITS)
    with pytest.raises(ConfigError, match="currenc"):
        book(futures(), AS_OF, {"A": "USc/bu", "B": "R$/bag"})
    with pytest.raises(ConfigError, match="unit"):
        book(futures(), AS_OF, {"A": "USc/bu"})
    cents = book(futures(), AS_OF, {"A": "USc/bu", "B": "US$/bbl"})
    assert cents.quantity.tolist() == [1.0, -50.0]  # 100 bu x 0.01 US$ per USc
    assert cents.currency == "USD"
    surf = VolSurface("A", AS_OF, (AS_OF + pd.Timedelta(days=73),), np.array([0.2]), np.array([10.0]),
                      (np.array([-0.1, 0.1]),), (np.array([0.31, 0.29]),))  # fmt: skip
    b = book(opt.assign(strike=10.0, vol=np.nan), AS_OF, UNITS, surfaces={"A": surf})
    assert b.sigma[0] == pytest.approx(0.30)
    path = tmp_path / "p.csv"
    futures().to_csv(path, index=False)
    assert list(load_portfolio(path)["kind"]) == ["F", "F"]
    with pytest.raises(ConfigError, match="not found"):
        load_portfolio(tmp_path / "none.csv")


def test_historical_linear_book() -> None:
    r = returns()
    b = book(futures(100.0, 0.0), AS_OF, UNITS)
    res = historical_var(b, r, level=0.99, horizon=1, window=500)
    pnl = 100 * 10 * np.expm1(r["A"].to_numpy()[-500:])
    assert (res.var, res.es) == pytest.approx(var_es(pnl, 0.99))
    assert res.n_scenarios == 500
    assert (res.method, res.currency, res.as_of) == ("historical", "USD", AS_OF)
    two = historical_var(b, r, level=0.99, horizon=2, window=500)
    x = r["A"].to_numpy()[-500:]
    assert two.n_scenarios == 499
    assert (two.var, two.es) == pytest.approx(var_es(1000 * np.expm1(x[1:] + x[:-1]), 0.99))


def test_parametric_linear_book() -> None:
    r = returns()
    b = book(futures(), AS_OF, UNITS)
    res = parametric_var(b, r, level=0.99, horizon=3, window=500)
    s = np.cov(r.to_numpy()[-500:].T, ddof=1)
    d = np.array([100 * 10.0, -50 * 70.0])
    sigma = math.sqrt(d @ s @ d * 3)
    z = float(norm_ppf(0.99, np))
    assert res.var == pytest.approx(z * sigma, rel=1e-12)
    assert res.es == pytest.approx(sigma * float(norm_pdf(z, np)) / 0.01, rel=1e-12)
    opt = pd.DataFrame(
        {
            "underlying": ["A"],
            "kind": ["P"],
            "strike": [10.0],
            "expiry": [AS_OF + pd.Timedelta(days=73)],
            "quantity": [10.0],
            "forward": [10.0],
            "vol": [0.3],
        }
    )
    po = parametric_var(book(opt, AS_OF, UNITS), r, window=500)
    delta = float(black76_greeks(10.0, 10.0, 0.2, 0.3, is_call=False)["delta"])
    assert po.var == pytest.approx(z * abs(10 * delta * 10.0) * math.sqrt(s[0, 0]), rel=1e-12)


def test_too_little_data() -> None:
    b = book(futures(), AS_OF, UNITS)
    short = historical_var(b, returns(50), level=0.99)
    assert math.isnan(short.var)
    assert "100" in short.note
    assert math.isnan(parametric_var(b, returns(20)).var)
    assert "30" in parametric_var(b, returns(20)).note


def test_expiring_options_revalue_at_intrinsic() -> None:  # Review Focus 1
    opt = pd.DataFrame({"underlying": ["A", "A"], "kind": ["C", "P"], "strike": [9.0, 10.5],
                        "expiry": [AS_OF, AS_OF + pd.Timedelta(days=3)], "quantity": [10.0, -5.0],
                        "forward": [10.0, 10.0], "vol": [0.3, 0.3]})  # fmt: skip
    b = book(opt, AS_OF, UNITS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = historical_var(b, returns(), horizon=5)
    assert math.isfinite(res.var)
    assert math.isfinite(res.es)


def test_mixed_calendars_common_dates(caplog) -> None:  # Review Focus 4
    a = pd.DataFrame({"base_date": DAYS, "ret": 0.001})
    b = pd.DataFrame({"base_date": DAYS.delete([10, 20, 30]), "ret": 0.002})
    b.loc[5, "ret"] = np.nan
    out = risk_returns({"A": a, "B": b}, AS_OF, window=1000)
    assert len(out) == 600 - 4
    assert list(out.columns) == ["A", "B"]
    np.testing.assert_allclose(out["A"], math.log1p(0.001))
    assert "4 date" in caplog.text


def test_returns_stop_at_as_of() -> None:
    a = pd.DataFrame({"base_date": DAYS, "ret": np.linspace(-0.01, 0.01, 600)})
    cut = DAYS[400]
    out = risk_returns({"A": a}, cut, window=1000)
    assert out.index.max() == cut
    b = book(futures(100.0, 0.0).iloc[:1], cut, UNITS)
    full = historical_var(b, returns(), level=0.95, window=100)
    b_late = book(futures(100.0, 0.0).iloc[:1], DAYS[-1], UNITS)
    late = historical_var(b_late, returns(), level=0.95, window=100)
    assert full.var != late.var  # a different as_of uses different dates
    assert full.n_scenarios == 100


# --- Monte Carlo -----------------------------------------------------------------------------------------------------


def option_book() -> pd.DataFrame:
    exp = AS_OF + pd.Timedelta(days=60)
    return pd.DataFrame(
        {"underlying": ["A", "A", "B", "B"], "kind": ["F", "C", "P", "C"], "strike": [np.nan, 10.5, 65.0, 75.0],
         "expiry": [pd.NaT, exp, exp, exp + pd.Timedelta(days=30)], "quantity": [100.0, -300.0, 40.0, -20.0],
         "forward": [10.0, 10.0, 70.0, 70.0], "vol": [np.nan, 0.3, 0.35, 0.32]}
    )  # fmt: skip


def test_mc_matches_parametric_on_linear_book() -> None:
    r = returns() * 0.1  # small moves: F (e^x - 1) ~ F x, so only sampling error separates the two methods
    b = book(futures(), AS_OF, UNITS)
    mc = monte_carlo_var(b, r, level=0.99, n_paths=400_000, seed=3, device="cpu")
    pa = parametric_var(b, r, level=0.99)
    assert mc.method == "monte_carlo"
    assert mc.n_scenarios == 400_000
    assert mc.var == pytest.approx(pa.var, rel=0.02)
    assert mc.es == pytest.approx(pa.es, rel=0.02)


def test_mc_invariant_to_memory_budget() -> None:
    b = book(option_book(), AS_OF, UNITS)
    big = monte_carlo_var(b, returns(), n_paths=150_000, seed=7, device="cpu", max_bytes=2**28)
    small = monte_carlo_var(b, returns(), n_paths=150_000, seed=7, device="cpu", max_bytes=2**16)
    assert (big.var, big.es) == (small.var, small.es)


def test_mc_paths_prefix() -> None:
    a = np.linalg.cholesky(np.array([[1e-4, 4e-5], [4e-5, 2.25e-4]]))
    np.testing.assert_array_equal(_scenario_block(a, 7, 1, 10), _scenario_block(a, 7, 1, 100)[:10])
    assert not np.array_equal(_scenario_block(a, 7, 0, 10), _scenario_block(a, 7, 1, 10))
    other = monte_carlo_var(book(option_book(), AS_OF, UNITS), returns(), n_paths=1000, seed=8, device="cpu")
    assert math.isfinite(other.var)


def test_mc_gpu_parity() -> None:
    if not gpu_available():
        pytest.skip("no usable CUDA device")
    b = book(option_book(), AS_OF, UNITS)
    cpu = monte_carlo_var(b, returns(), n_paths=100_000, seed=11, device="cpu")
    gpu = monte_carlo_var(b, returns(), n_paths=100_000, seed=11, device="gpu")
    assert gpu.var == pytest.approx(cpu.var, rel=1e-9)
    assert gpu.es == pytest.approx(cpu.es, rel=1e-9)


def test_non_pd_covariance(caplog) -> None:
    a = _sqrt_cov(np.array([[1.0, 2.0], [2.0, 1.0]]))  # eigenvalues 3 and -1
    np.testing.assert_allclose(a @ a.T, [[1.5, 1.5], [1.5, 1.5]], atol=1e-12)
    assert "eigen" in caplog.text
    r = returns()
    r["B"] = r["A"]  # singular covariance: Cholesky or the eigen root, either way finite
    res = monte_carlo_var(book(futures(), AS_OF, UNITS), r, n_paths=10_000, device="cpu")
    assert math.isfinite(res.var)
    with pytest.raises(ConfigError, match="n_paths"):
        monte_carlo_var(book(futures(), AS_OF, UNITS), r, n_paths=0)
    assert math.isnan(monte_carlo_var(book(futures(), AS_OF, UNITS), returns(20), n_paths=100).var)


# --- final review fixes ----------------------------------------------------------------------------------------------


def test_mc_memory_bounded_by_max_bytes() -> None:  # final review, Important 2
    import tracemalloc

    exp = AS_OF + pd.Timedelta(days=90)
    many = pd.DataFrame({"underlying": "A", "kind": "C", "strike": np.linspace(8, 12, 50), "expiry": exp,
                         "quantity": 1.0, "forward": 10.0, "vol": 0.3})  # fmt: skip
    b = book(many, AS_OF, UNITS)
    budget = 2**22  # about 260 rows of 50 options per revaluation call
    ref = monte_carlo_var(b, returns(), n_paths=20_000, seed=2, device="cpu", max_bytes=2**31)
    tracemalloc.start()
    res = monte_carlo_var(b, returns(), n_paths=20_000, seed=2, device="cpu", max_bytes=budget)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert (res.var, res.es) == (ref.var, ref.es)
    assert peak < 2 * budget + 8 * 20_000 * 4  # budget plus the host scenario block and the pnl vector


@pytest.mark.parametrize("bad", [-1.0, np.inf, -1.5])
def test_non_finite_returns_dropped(bad, caplog) -> None:  # final review, Important 3
    a = pd.DataFrame({"base_date": DAYS, "ret": np.random.default_rng(1).normal(0, 0.01, 600)})
    a.loc[300, "ret"] = bad
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = risk_returns({"A": a}, AS_OF, window=1000)
    assert len(out) == 599
    assert np.isfinite(out.to_numpy()).all()
    assert "1 date(s) dropped" in caplog.text


def test_non_finite_scenarios_give_a_note() -> None:  # final review, Important 3
    r = returns()
    r.iloc[200, 0] = -np.inf  # a caller's own returns frame
    b = book(futures(), AS_OF, UNITS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        results = [historical_var(b, r, 0.99, horizon=2), parametric_var(b, r), monte_carlo_var(b, r, n_paths=1000)]
    for res in results:
        assert math.isfinite(res.var)
    assert results[0].n_scenarios == 500 - 2 + 1  # the bad date is dropped, then the last 500 dates are used
    nan_book = book(futures().assign(forward=[10.0, 70.0]), AS_OF, UNITS)
    huge = r.copy()
    huge.iloc[-50:, 0] = 800.0  # exp overflows to inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = historical_var(nan_book, huge, 0.99)
    assert math.isnan(res.var) or math.isfinite(res.var)
    assert (res.note != "") == (not math.isfinite(res.var))


def test_mc_device_none_is_auto(monkeypatch) -> None:
    from commodities_quant import risk

    assert risk.MC_GPU_PAYS is True  # scripts/bench_options.py: the GPU wins even on small books
    asked: list[str] = []

    def fake(device: str):
        asked.append(device)
        return np

    monkeypatch.setattr(risk, "array_module", fake)
    monte_carlo_var(book(futures(), AS_OF, UNITS), returns(), n_paths=1000, seed=3)
    assert asked == ["auto"]


def test_a_negative_seed_is_refused() -> None:
    with pytest.raises(ConfigError, match="seed must be >= 0"):
        monte_carlo_var(book(futures(), AS_OF, UNITS), returns(), n_paths=10, seed=-1)

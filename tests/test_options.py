"""Black-76 prices, Greeks and implied vols on xp."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from commodities_quant import ConfigError, array_module, gpu_available, options
from commodities_quant.backend import is_device_array
from commodities_quant.options import (
    attach_forwards,
    black76_greeks,
    black76_price,
    implied_vol,
    implied_vols,
    load_option_quotes,
)


def _ref(f: float, k: float, t: float, s: float, r: float, call: bool) -> float:
    """Independent scalar Black-76 with libm's erfc."""

    def n(x: float) -> float:
        return 0.5 * math.erfc(-x / math.sqrt(2.0))  # erfc keeps tail accuracy

    d1 = (math.log(f / k) + 0.5 * s * s * t) / (s * math.sqrt(t))
    d2 = d1 - s * math.sqrt(t)
    df = math.exp(-r * t)
    return df * (f * n(d1) - k * n(d2)) if call else df * (k * n(-d2) - f * n(-d1))


def test_haug_reference() -> None:
    for call in (True, False):
        v = float(black76_price(19.0, 19.0, 0.75, 0.28, 0.10, is_call=call))
        assert abs(v - 1.7011) < 5e-5


def test_scalar_reference() -> None:
    for f in np.linspace(50, 150, 5):
        for t in (0.1, 1.0, 3.0):
            for s in (0.1, 0.3, 0.8):
                for call in (True, False):
                    got = float(black76_price(f, 100.0, t, s, 0.03, is_call=call))
                    assert got == pytest.approx(_ref(f, 100.0, t, s, 0.03, call), rel=1e-12, abs=1e-14 * f)


def test_put_call_parity() -> None:
    f = np.linspace(60, 140, 41)
    c = black76_price(f, 100.0, 0.7, 0.35, 0.05, is_call=True)
    p = black76_price(f, 100.0, 0.7, 0.35, 0.05, is_call=False)
    np.testing.assert_allclose(c - p, math.exp(-0.05 * 0.7) * (f - 100.0), rtol=0, atol=1e-12 * 140)


@pytest.mark.parametrize("call", [True, False])
def test_greeks_finite_differences(call) -> None:
    f, k, t, s, r = 103.0, 100.0, 0.8, 0.3, 0.04
    g = black76_greeks(f, k, t, s, r, is_call=call)

    def v(**kw):
        args = {"f": f, "k": k, "t": t, "sigma": s, "r": r} | kw
        return float(black76_price(args["f"], args["k"], args["t"], args["sigma"], args["r"], is_call=call))

    hf, hs, ht, hr = f * 1e-4, 1e-6, 1e-6, 1e-6
    assert float(g["delta"]) == pytest.approx((v(f=f + hf) - v(f=f - hf)) / (2 * hf), rel=1e-6)
    assert float(g["gamma"]) == pytest.approx((v(f=f + hf) - 2 * v() + v(f=f - hf)) / hf**2, rel=1e-5)
    assert float(g["vega"]) == pytest.approx((v(sigma=s + hs) - v(sigma=s - hs)) / (2 * hs), rel=1e-6)
    assert float(g["theta"]) == pytest.approx(-(v(t=t + ht) - v(t=t - ht)) / (2 * ht), rel=1e-6)
    assert float(g["rho"]) == pytest.approx((v(r=r + hr) - v(r=r - hr)) / (2 * hr), rel=1e-6)


def test_edge_cases_no_warnings() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = np.array([110.0, 90.0, 110.0, 90.0])
        call = np.array([True, True, False, False])
        for t in (0.0, -1.0):
            np.testing.assert_allclose(black76_price(f, 100.0, t, 0.2, 0.05, is_call=call), [10, 0, 0, 10])
            g = black76_greeks(f, 100.0, t, 0.2, 0.05, is_call=call)
            np.testing.assert_allclose(g["delta"], [1, 0, 0, -1])
            for key in ("gamma", "vega", "theta", "rho"):
                np.testing.assert_allclose(g[key], 0.0)
        zero_vol = black76_price(f, 100.0, 1.0, 0.0, 0.05, is_call=call)
        np.testing.assert_allclose(zero_vol, math.exp(-0.05) * np.array([10, 0, 0, 10]))
        bad = black76_price(np.array([0.0, -1.0, np.nan, 100.0]), np.array([100, 100, 100, 0.0]), 1.0, 0.2)
        assert np.isnan(bad).all()
        assert all(np.isnan(x).all() for x in black76_greeks(np.array([0.0]), 100.0, 1.0, 0.2).values())


def test_accepts_series_and_scalars() -> None:  # Review Focus 3
    out = black76_price(pd.Series([90.0, 100.0]), 100, 0.5, 0.2)
    assert isinstance(out, np.ndarray)
    assert out.shape == (2,)
    both = black76_price(100.0, 100.0, 0.5, 0.2, is_call=np.array([True, False]))
    assert both[0] == pytest.approx(both[1])


def test_gpu_parity() -> None:
    if not gpu_available():
        pytest.skip("no usable CUDA device")
    rng = np.random.default_rng(1)
    f, k = rng.uniform(50, 150, 1000), rng.uniform(50, 150, 1000)
    t, s = rng.uniform(0.01, 3, 1000), rng.uniform(0.05, 1, 1000)
    call = rng.random(1000) < 0.5
    cpu = black76_price(f, k, t, s, 0.02, is_call=call, device="cpu")
    gpu = black76_price(f, k, t, s, 0.02, is_call=call, device="gpu")
    assert isinstance(gpu, np.ndarray)
    np.testing.assert_allclose(gpu, cpu, rtol=1e-12, atol=1e-300)
    g_cpu = black76_greeks(f, k, t, s, 0.02, is_call=call)
    g_gpu = black76_greeks(f, k, t, s, 0.02, is_call=call, device="gpu")
    for key, val in g_cpu.items():
        np.testing.assert_allclose(g_gpu[key], val, rtol=1e-12, atol=1e-12)
    cp = array_module("gpu")
    dev = black76_price(cp.asarray(f), k, t, s)
    assert is_device_array(dev)


def _grid():
    sig, t, lk, call = np.meshgrid(
        np.linspace(0.01, 3, 25),
        np.array([1 / 365, 0.1, 1.0, 5.0]),
        np.linspace(-1, 1, 21),
        [True, False],
        indexing="ij",
    )
    return sig.ravel(), t.ravel(), 100.0 * np.exp(lk.ravel()), call.ravel()


def test_round_trip_grid() -> None:
    sig, t, k, call = _grid()
    price = black76_price(100.0, k, t, sig, 0.02, is_call=call)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        iv = implied_vol(price, 100.0, k, t, 0.02, is_call=call)
    vega = black76_greeks(100.0, k, t, sig, 0.0, is_call=call)["vega"]
    sharp = vega >= 1e-5 * 100.0  # below, rounding of the premium itself limits sigma (price eps / vega)
    assert sharp.sum() > 0.75 * sharp.size
    assert np.max(np.abs(iv[sharp] - sig[sharp])) <= 1e-10
    loose = ~sharp
    assert (np.isnan(iv[loose]) | (np.abs(iv[loose] - sig[loose]) <= 1e-6)).all()


def test_out_of_bounds_nan() -> None:
    df = math.exp(-0.02 * 0.5)
    prices = np.array([df * 9.0, df * 10.0, df * 110.0, 5.0, 5.0, np.nan])  # call F=110 K=100: intrinsic 10
    t = np.array([0.5, 0.5, 0.5, 0.0, -1.0, 0.5])
    iv = implied_vol(prices, 110.0, 100.0, t, 0.02, is_call=True)
    assert np.isnan(iv).all()
    put_cap = implied_vol(df * 100.0, 110.0, 100.0, 0.5, 0.02, is_call=False)  # put >= K (discounted)
    assert np.isnan(put_cap)


def test_batch_invariance() -> None:
    rng = np.random.default_rng(5)
    n = 10_000
    f, k = rng.uniform(50, 150, n), rng.uniform(50, 150, n)
    t, sig = rng.uniform(0.01, 3, n), rng.uniform(0.05, 1.5, n)
    call = rng.random(n) < 0.5
    price = black76_price(f, k, t, sig, 0.01, is_call=call)
    batch = implied_vol(price, f, k, t, 0.01, is_call=call)
    for i in (0, 17, 4321, n - 1):
        alone = implied_vol(price[i : i + 1], f[i : i + 1], k[i : i + 1], t[i : i + 1], 0.01, is_call=call[i : i + 1])
        assert alone[0] == batch[i] or (np.isnan(alone[0]) and np.isnan(batch[i]))


def test_wings_no_warnings() -> None:  # Review Focus 2
    k = 100.0 * np.exp(np.array([-3.0, 3.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for call in (True, False):
            price = black76_price(100.0, k, 1 / 365, 0.05, is_call=call)
            iv = implied_vol(price, 100.0, k, 1 / 365, is_call=call)
            assert (np.isnan(iv) | (np.abs(iv - 0.05) <= 1e-6)).all()


def test_implied_vol_gpu_parity() -> None:
    if not gpu_available():
        pytest.skip("no usable CUDA device")
    sig, t, k, call = _grid()
    price = black76_price(100.0, k, t, sig, 0.02, is_call=call)
    cpu = implied_vol(price, 100.0, k, t, 0.02, is_call=call, device="cpu")
    gpu = implied_vol(price, 100.0, k, t, 0.02, is_call=call, device="gpu")
    both = ~np.isnan(cpu)
    assert (np.isnan(gpu) == ~both).all()
    np.testing.assert_allclose(gpu[both], cpu[both], rtol=0, atol=1e-10)


# --- option quotes ---------------------------------------------------------------------------------------------------


def _quotes(sigma: float = 0.25, r: float = 0.01) -> pd.DataFrame:
    base, expiry, f = pd.Timestamp("2026-12-01"), pd.Timestamp("2027-02-19"), 1000.0
    strikes = np.array([900.0, 950.0, 1000.0, 1050.0, 1100.0])
    t = (expiry - base).days / 365
    rows = []
    for kind in ("C", "P"):
        price = black76_price(f, strikes, t, sigma, r, is_call=kind == "C")
        rows += [
            {
                "base_date": base,
                "underlying": "ZS",
                "contract": "ZSH27",
                "expiry": expiry,
                "strike": k,
                "kind": kind,
                "price": p,
                "forward": f,
            }
            for k, p in zip(strikes, price, strict=True)
        ]
    return pd.DataFrame(rows)


def test_load_quotes(tmp_path, caplog) -> None:
    good = _quotes()
    bad = good.iloc[:4].copy()
    bad["kind"] = ["X", "C", "C", "P"]
    bad.loc[bad.index[1], "strike"] = -1.0
    bad.loc[bad.index[2], "forward"] = 0.0
    bad.loc[bad.index[3], "expiry"] = bad.loc[bad.index[3], "base_date"]
    frame = pd.concat([good, bad], ignore_index=True)
    csv = tmp_path / "q.csv"
    frame.to_csv(csv, index=False)
    parquet = tmp_path / "q.parquet"
    frame.to_parquet(parquet)
    for path in (csv, parquet):
        out = load_option_quotes(path)
        assert len(out) == len(good)
        assert out["base_date"].dtype.kind == "M"
        assert out["expiry"].dtype.kind == "M"
    assert "4 quote" in caplog.text
    frame.drop(columns="price").to_csv(tmp_path / "noprice.csv", index=False)
    with pytest.raises(ConfigError, match="price"):
        load_option_quotes(tmp_path / "noprice.csv")
    with pytest.raises(ConfigError, match=r"missing\.csv"):
        load_option_quotes(tmp_path / "missing.csv")


def test_attach_forwards(caplog) -> None:
    q = _quotes().drop(columns="forward")
    q.loc[0, "contract"] = "ZSK27"  # no history row for it
    q["forward"] = np.nan
    q.loc[1, "forward"] = 999.0  # given forwards are kept
    hist = pd.DataFrame(
        {
            "base_date": [pd.Timestamp("2026-12-01")],
            "contract": ["ZSH27"],
            "maturity": [pd.Timestamp("2027-03-12")],
            "last_price": [1000.0],
        }
    )
    out = attach_forwards(q, {"ZS": hist})
    assert pd.isna(out.loc[0, "forward"])
    assert out.loc[1, "forward"] == 999.0
    assert (out.loc[2:, "forward"] == 1000.0).all()
    assert "1 quote" in caplog.text


def test_implied_vols() -> None:
    q = _quotes(0.25, 0.01)
    out = implied_vols(q, rate=0.01)
    np.testing.assert_allclose(out["iv"], 0.25, rtol=0, atol=1e-10)
    assert (out["T"] == (q["expiry"] - q["base_date"]).dt.days / 365).all()
    np.testing.assert_allclose(out["k"], np.log(q["strike"] / q["forward"]))
    expected_otm = ((q["kind"] == "P") & (q["strike"] < q["forward"])) | (
        (q["kind"] == "C") & (q["strike"] >= q["forward"])
    )
    assert out["otm"].tolist() == expected_otm.tolist()
    q["rate"] = 0.01
    np.testing.assert_allclose(implied_vols(q, rate=0.5)["iv"], 0.25, rtol=0, atol=1e-10)  # column wins


def test_converged_quotes_not_reevaluated(monkeypatch) -> None:
    rng = np.random.default_rng(5)
    n = 10_000
    f = rng.uniform(50, 1500, n)
    k = f * np.exp(rng.uniform(-0.5, 0.5, n))
    t = rng.uniform(7 / 365, 2.0, n)
    sigma = rng.uniform(0.05, 1.0, n)
    call = rng.random(n) < 0.5
    price = black76_price(f, k, t, sigma, is_call=call, device="cpu")
    expected = implied_vol(price, f, k, t, 0.0, call, device="cpu")
    sizes: list[int] = []
    inner = options._black76

    def counting(*args, **kwargs):
        sizes.append(int(np.size(args[3])))
        return inner(*args, **kwargs)

    monkeypatch.setattr(options, "_black76", counting)
    got = implied_vol(price, f, k, t, 0.0, call, device="cpu")
    np.testing.assert_array_equal(got, expected)
    loop = sizes[2:-1]  # after the two bracket prices, before the final vega
    assert 0.9 * n < loop[0] <= n  # unbracketed quotes start frozen
    assert sum(loop) < 15 * n  # every pass over all n quotes would be len(loop) * n
    assert min(loop) < n // 100


def test_year_fraction_broadcasts_scalar_start() -> None:  # final review, Important 1
    from commodities_quant.options import year_fraction

    np.testing.assert_allclose(year_fraction("2026-01-01", ["2026-02-01", "2026-03-01"]), [31 / 365, 59 / 365])
    ends = pd.Series(pd.to_datetime(["2026-01-11", "2026-01-21"]), index=[7, 9])
    starts = pd.Series(pd.to_datetime(["2026-01-01", "2026-01-01"]), index=[0, 1])
    np.testing.assert_allclose(year_fraction(starts, ends), [10 / 365, 20 / 365])
    assert float(year_fraction("2026-01-01", "2026-01-02")[0]) == pytest.approx(1 / 365)


def test_benchmarked_gpu_defaults() -> None:
    # scripts/bench_options.py on an idle RTX 5060 Ti: the GPU wins from ~10^5 quotes (implied_vol is slower at 65 536)
    assert options.OPTIONS_GPU_PAYS is True
    assert options.OPTIONS_GPU_MIN_SIZE == 131_072


def test_device_none_picks_gpu_only_for_large_inputs(monkeypatch) -> None:
    asked: list[str] = []

    def fake(device: str):
        asked.append(device)
        return np

    monkeypatch.setattr(options, "array_module", fake)
    small = np.full(options.OPTIONS_GPU_MIN_SIZE - 1, 100.0)
    black76_price(small, 100.0, 0.5, 0.3, 0.0)
    assert asked == []  # numpy without asking for a device
    black76_price(np.full(options.OPTIONS_GPU_MIN_SIZE, 100.0), 100.0, 0.5, 0.3, 0.0)
    assert asked == ["auto"]

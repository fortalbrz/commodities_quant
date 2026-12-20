"""Generator of notebooks/05_options_and_risk.ipynb: Black-76, implied vols, surfaces and VaR/ES (M4).

Run from the repo root::

    make nb-05
    uv run --group notebooks --all-extras python notebooks/_build/05_options_and_risk.py [--no-exec]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import ROOT, SETUP_CELL, build, code, md  # noqa: E402

CELLS = [
    md("""
    # Options and risk

    European options on futures (Black-76) with their Greeks and implied vols, vectorised on the GPU; an implied vol
    surface with arbitrage diagnostics; and value at risk / expected shortfall of a book of futures and options by
    three methods.

    | # | Section | Module(s) |
    |---|---|---|
    | 1 | Black-76 against a published value | `options` |
    | 2 | Greeks against finite differences | `options` |
    | 3 | Implied vol: a round trip on 10^6 quotes, CPU vs GPU | `options` |
    | 4 | A smile, a surface and a planted calendar violation | `options`, `surface` |
    | 5 | A ZS book on the seed data | `risk` |
    | 6 | The three methods on a long synthetic history; Monte Carlo convergence, CPU vs GPU | `risk` |
    | 7 | VaR and ES of a backtest | `risk`, `backtest` |
    | 8 | The command line | `commodities-quant iv`, `risk` |
    | 9 | Non-stop behaviour | everywhere |

    **Everything runs offline.** Only ZS has a long usable history in the seed (other roots share few dates with it),
    so section 6 uses a seeded synthetic two-root history for the statistics.
    """),
    code(SETUP_CELL),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. Black-76 against a published value

    **What.** `black76_price(f, k, t, sigma, r, is_call)` is the discounted Black (1976) price of a European option on
    a futures contract. Haug, *The Complete Guide to Option Pricing Formulas* (2nd ed., 2007), prices the option with
    F = K = 19, nine months, r = 10 %, vol 28 % at 1.7011 (call and put are equal at the money).
    """),
    code("""
    import time

    import numpy as np

    from commodities_quant import gpu_available
    from commodities_quant.options import black76_greeks, black76_price, implied_vol

    # GPU cells run when a GPU is usable; COMMODITIES_QUANT_DEVICE=cpu skips them (e.g. while another job holds it)
    DEVICES = ("cpu", "gpu") if gpu_available() and os.environ.get("COMMODITIES_QUANT_DEVICE") != "cpu" else ("cpu",)
    print("devices:", DEVICES)
    for call in (True, False):
        v = float(black76_price(19.0, 19.0, 0.75, 0.28, 0.10, is_call=call))
        print(f"{'call' if call else 'put '} {v:.6f}  (Haug: 1.7011)")
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. Greeks against finite differences

    **What.** `black76_greeks` returns price, delta, gamma, vega, theta (`-dV/dT`, per year) and rho in closed form.
    Each is compared here with a central difference of the price.
    """),
    code("""
    f, k, t, s, r = 100.0, 95.0, 0.4, 0.3, 0.05
    g = {name: float(v) for name, v in black76_greeks(f, k, t, s, r, is_call=False).items()}


    def p(**kw):
        a = dict(f=f, k=k, t=t, sigma=s, r=r) | kw
        return float(black76_price(a["f"], a["k"], a["t"], a["sigma"], a["r"], is_call=False))


    h = 1e-4
    fd = {
        "delta": (p(f=f + h) - p(f=f - h)) / (2 * h),
        "gamma": (p(f=f + h) - 2 * p() + p(f=f - h)) / h**2,
        "vega": (p(sigma=s + h) - p(sigma=s - h)) / (2 * h),
        "theta": -(p(t=t + h) - p(t=t - h)) / (2 * h),
        "rho": (p(r=r + h) - p(r=r - h)) / (2 * h),
    }
    table = pd.DataFrame({"closed form": {n: g[n] for n in fd}, "finite difference": fd})
    table["relative difference"] = (table["closed form"] / table["finite difference"] - 1).abs()
    table
    """),
    md("""
    **Takeaway.** Every Greek matches its central difference; the largest gap, gamma's 5.4e-05, is the error of the
    second difference itself (rounding of the price divided by h^2 = 1e-8), not of the closed form.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. Implied vol: a round trip on 10^6 quotes

    **What.** `implied_vol(price, f, k, t, r, is_call)` inverts Black-76 on the out-of-the-money side (put-call
    parity), with a bracketed Newton on the log of the price in [1e-6, 10]. A price outside the no-arbitrage bounds,
    or one whose vol the float64 price cannot resolve to 1e-6, gives NaN rather than a wrong number.

    **How.** 10^6 random quotes (log-moneyness in [-0.5, 0.5], 1 week to 2 years, vols 5 % to 100 %) are priced and
    inverted on the CPU and, when one is present, on the GPU.
    """),
    code("""
    rng = np.random.default_rng(5)
    n = 1_000_000
    F = rng.uniform(50, 1500, n)
    K = F * np.exp(rng.uniform(-0.5, 0.5, n))
    T = rng.uniform(7 / 365, 2.0, n)
    SIG = rng.uniform(0.05, 1.0, n)
    CALL = rng.random(n) < 0.5
    PRICE = black76_price(F, K, T, SIG, 0.0, is_call=CALL, device="cpu")
    VEGA = black76_greeks(F, K, T, SIG, 0.0, is_call=CALL, device="cpu")["vega"]

    iv_times, ivs = {}, {}
    for device in DEVICES:
        implied_vol(PRICE[:1000], F[:1000], K[:1000], T[:1000], 0.0, CALL[:1000], device=device)  # warm-up
        t0 = time.perf_counter()
        ivs[device] = implied_vol(PRICE, F, K, T, 0.0, CALL, device=device)
        iv_times[device] = time.perf_counter() - t0
    iv = ivs["cpu"]
    resolved = VEGA >= 1e-5 * F
    print(f"{n:,} quotes;", ", ".join(f"{d}: {s:.2f} s" for d, s in iv_times.items()))
    print(f"NaN vols: {np.isnan(iv).mean():.2%} of all quotes, {np.isnan(iv[resolved]).mean():.4%} where vega >= 1e-5 F")
    print(f"max |iv - sigma| where vega >= 1e-5 F: {np.nanmax(np.abs(iv - SIG)[resolved]):.2e}")
    if "gpu" in ivs:
        both = ~np.isnan(iv) & ~np.isnan(ivs["gpu"])
        print(f"CPU vs GPU: same NaN pattern: {bool((np.isnan(iv) == np.isnan(ivs['gpu'])).all())}, "
              f"max |difference| {np.abs(iv - ivs['gpu'])[both].max():.2e}")
    """),
    md("""
    **Takeaway.** 0.86 % of the 10^6 quotes come back NaN and none of them where vega >= 1e-5 F; there the largest
    error is 2.26e-11. When a GPU is present, the cell also prints its timing and its largest difference from the CPU.

    **Why NaN.** A deep in- or out-of-the-money quote with a short expiry has a vega so small that rounding in its
    price moves the vol by more than 1e-6; returning NaN there keeps a wrong vol out of a surface.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. A smile, a surface and a planted calendar violation

    **What.** Quotes in the file format (`base_date, underlying, contract, expiry, strike, kind, price`, optional
    `forward`, `rate`) go through `implied_vols` (adds `T`, `k = ln(K/F)`, `iv`, `otm`), and `vol_surface` keeps the
    out-of-the-money vol of each strike. The surface interpolates linearly in `k` within an expiry and linearly in
    total variance `vol^2 t` across expiries. `arbitrage()` lists calendar violations (total variance falling with
    time) and butterfly violations (call prices not decreasing and convex in the strike); it never repairs them.
    """),
    code("""
    from commodities_quant.options import implied_vols
    from commodities_quant.surface import vol_surface

    DATE = pd.Timestamp("2026-12-08")
    EXPIRIES = {"ZSF27": (pd.Timestamp("2026-12-24"), 1050.0), "ZSH27": (pd.Timestamp("2027-02-19"), 1065.0),
                "ZSK27": (pd.Timestamp("2027-04-23"), 1075.0)}


    def smile(k, atm, skew=-0.08, curve=0.35):
        return atm + skew * k + curve * k**2


    def quote_frame(atm_by_contract):
        rows = []
        for contract, (expiry, fwd) in EXPIRIES.items():
            t = (expiry - DATE).days / 365
            for strike in np.round(fwd * np.exp(np.linspace(-0.25, 0.25, 11)), 1):
                vol = smile(np.log(strike / fwd), atm_by_contract[contract])
                for kind in ("C", "P"):
                    price = float(black76_price(fwd, strike, t, vol, is_call=kind == "C"))
                    rows.append((DATE, "ZS", contract, expiry, strike, kind, price, fwd))
        return pd.DataFrame(rows, columns=["base_date", "underlying", "contract", "expiry", "strike", "kind", "price",
                                           "forward"])


    quotes = quote_frame({"ZSF27": 0.24, "ZSH27": 0.22, "ZSK27": 0.21})
    ivq = implied_vols(quotes)
    surf = vol_surface(ivq)
    print(f"{len(quotes)} quotes -> {len(surf.expiries)} expiries x {[len(k) for k in surf.ks]} strikes;",
          f"max |iv - planted| {np.abs(ivq['iv'] - smile(ivq['k'], ivq['contract'].map({'ZSF27': 0.24, 'ZSH27': 0.22, 'ZSK27': 0.21}))).max():.1e}")
    print("arbitrage violations:", len(surf.arbitrage()))

    kk = np.linspace(-0.3, 0.3, 61)
    fig = go.Figure()
    for tt in (0.02, 0.1, 0.2, 0.3):
        fig.add_scatter(x=kk, y=surf.vol(kk, tt), mode="lines", name=f"t = {tt}")
    for e, t_e, ks, vs in zip(surf.expiries, surf.t, surf.ks, surf.vols, strict=True):
        fig.add_scatter(x=ks, y=vs, mode="markers", name=f"quotes {e.date()} (t = {t_e:.3f})")
    fig.update_layout(title="ZS smile: quoted points and the interpolated surface", xaxis_title="k = ln(K / F)",
                      yaxis_title="implied vol")
    show(fig, height=420)
    """),
    code("""
    bad = vol_surface(implied_vols(quote_frame({"ZSF27": 0.24, "ZSH27": 0.22, "ZSK27": 0.15})))
    with captured_logs() as logs:
        arb = bad.arbitrage()
    print("\\n".join(logs))
    compared = len(np.union1d(bad.ks[1], bad.ks[2]))
    print(f"{len(arb)} violation(s) of {compared} compared points, k from {arb['k'].min():+.3f} to {arb['k'].max():+.3f}")
    arb.groupby(["kind", "expiry"]).agg(points=("k", "size"), worst=("amount", "max"))
    """),
    md("""
    **Takeaway.** The smile planted in the prices comes back from the quotes (largest error 2.3e-10) and the clean
    surface has no violation. Lowering the last expiry's ATM vol to 15 % (22 % before it) is reported as calendar
    arbitrage at 19 of the 21 compared points, k from -0.200 to +0.250; in the low-strike wing, where both vols are
    higher, the longer expiry's total variance still exceeds the shorter one's.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. A ZS book on the seed data

    **What.** A portfolio is a table (`underlying, kind, strike, expiry, quantity, forward`, optional `vol`, `rate`).
    `book(portfolio, as_of, units)` fixes it on its valuation date and converts quantities to the major currency of
    the price unit (ZS is quoted in US cents per bushel: 25,000 bu, five contracts, count as 250 dollar units). The risk factors are the daily log
    returns of each root's front continuous series (`risk_returns`); a scenario moves every forward of a root by the
    same return and options are revalued in full with their vol unchanged.
    """),
    code("""
    from commodities_quant.continuous import continuous_series
    from commodities_quant.instruments import load_instruments
    from commodities_quant.risk import book, historical_var, monte_carlo_var, parametric_var, risk_returns, var_es
    from commodities_quant.storage import load_history

    SPECS = load_instruments()
    with captured_logs() as logs:
        series = {r: continuous_series(load_history(DATA / "curves" / f"{r.lower()}_curve_history.parquet"), SPECS[r])
                  for r in ("ZS", "CL")}
        zs = risk_returns({"ZS": series["ZS"]}, "2030-01-01", window=500)
    AS_OF = zs.index.max()
    fwd = float(series["ZS"].loc[series["ZS"]["base_date"] == AS_OF, "price"].iloc[0])  # the front contract today
    expiry = AS_OF + pd.Timedelta(days=60)
    portfolio = pd.DataFrame({
        "underlying": ["ZS", "ZS", "ZS"], "kind": ["F", "C", "P"], "strike": [np.nan, round(fwd * 1.05), round(fwd * 0.95)],
        "expiry": [pd.NaT, expiry, expiry], "quantity": [25_000.0, -25_000.0, 25_000.0], "forward": fwd,
        "vol": [np.nan, 0.20, 0.22],
    })
    zs_book = book(portfolio, AS_OF, {"ZS": SPECS["ZS"].unit})
    print(f"{len(zs)} ZS return dates up to {AS_OF.date()}; forward {fwd:.2f} {SPECS['ZS'].unit}")
    futures_only = book(portfolio.iloc[:1], AS_OF, {"ZS": SPECS["ZS"].unit})
    rows = []
    for level in (0.95, 0.99):
        for res in (historical_var(zs_book, zs, level), parametric_var(zs_book, zs, level),
                    monte_carlo_var(zs_book, zs, level, n_paths=200_000, device="cpu")):
            rows.append(("collar", res.method, level, res.var, res.es, res.n_scenarios))
        res = historical_var(futures_only, zs, level)
        rows.append(("futures only", res.method, level, res.var, res.es, res.n_scenarios))
    out = pd.DataFrame(rows, columns=["book", "method", "level", "VaR (USD)", "ES (USD)", "scenarios"])
    out.round({"VaR (USD)": 0, "ES (USD)": 0})
    """),
    md("""
    **Takeaway.** The book is long five futures with a short call 5 % above and a long put 5 % below the forward (a
    collar). At 99 % its historical VaR is 3,766 USD against 8,418 USD for the futures alone: the put caps the loss.
    Parametric and Monte Carlo agree with each other (3,313 and 3,319 USD at 99 %) because both assume normal
    returns with the same covariance; the historical figure, from 390 dates, has fatter tails.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. The three methods on a long synthetic history

    **What.** 2,000 daily returns of two roots (`A` in US$/bu, `B` in US$/bbl) from a seeded Student-t (4 degrees of
    freedom, correlation 0.4), so the tails are fatter than normal. The book holds futures and options on both.

    - **historical:** full revaluation on the last `window` dates (overlapping `horizon`-day sums);
    - **parametric (delta-normal):** dollar deltas against the sample covariance, normal quantile;
    - **Monte Carlo:** Gaussian returns with the sample covariance, full revaluation, blocks of 65,536 paths each
      drawn from its own stream of the seed, so the result does not depend on the memory budget or the device.
    """),
    code("""
    rng = np.random.default_rng(42)
    days = pd.bdate_range(end="2026-12-08", periods=2000)
    z = rng.standard_t(4, size=(2000, 2)) / np.sqrt(2.0)
    z[:, 1] = 0.4 * z[:, 0] + np.sqrt(1 - 0.4**2) * z[:, 1]
    synth = pd.DataFrame(z * [0.012, 0.02], index=days, columns=["A", "B"])
    units = {"A": "US$/bu", "B": "US$/bbl"}
    exp1, exp2 = days[-1] + pd.Timedelta(days=45), days[-1] + pd.Timedelta(days=120)
    two = book(pd.DataFrame({
        "underlying": ["A", "A", "A", "B", "B"], "kind": ["F", "C", "P", "F", "C"],
        "strike": [np.nan, 10.5, 9.5, np.nan, 75.0], "expiry": [pd.NaT, exp1, exp2, pd.NaT, exp1],
        "quantity": [50_000.0, -100_000.0, 40_000.0, -2_000.0, 3_000.0], "forward": [10.0, 10.0, 10.0, 70.0, 70.0],
        "vol": [np.nan, 0.25, 0.28, np.nan, 0.35],
    }), days[-1], units)
    rows = []
    for horizon in (1, 10):
        for res in (historical_var(two, synth, 0.99, horizon, window=2000), parametric_var(two, synth, 0.99, horizon, 2000),
                    monte_carlo_var(two, synth, 0.99, horizon, 2000, n_paths=500_000, device="cpu")):
            rows.append((res.method, horizon, res.var, res.es, res.n_scenarios))
    pd.DataFrame(rows, columns=["method", "horizon (days)", "VaR 99 %", "ES 99 %", "scenarios"]).round(0)
    """),
    md("""
    **Takeaway.** At one day the three VaRs lie between 2,892 and 3,416 USD. At ten days the delta-normal VaR (9,910)
    is far below Monte Carlo (13,497): the book is net short options, whose losses grow faster than linearly with the
    move, and a delta cannot see that. The historical ES (5,500 at one day, 25,945 at ten) exceeds both Gaussian
    methods because the planted Student-t tails are fatter than normal.

    **Monte Carlo convergence.** Each estimate below uses its own seed.
    """),
    code("""
    conv = []
    for n_paths in (1_000, 10_000, 100_000, 300_000):
        vals = [monte_carlo_var(two, synth, 0.99, 1, 2000, n_paths=n_paths, seed=s, device="cpu").var for s in range(8)]
        conv.append((n_paths, np.mean(vals), np.std(vals, ddof=1)))
    conv = pd.DataFrame(conv, columns=["paths", "mean VaR 99 %", "std across 8 seeds"])
    fig = go.Figure(go.Scatter(x=conv["paths"], y=conv["std across 8 seeds"], mode="lines+markers"))
    fig.update_layout(title="Monte Carlo VaR: spread across seeds", xaxis_type="log", yaxis_type="log",
                      xaxis_title="paths", yaxis_title="std of VaR across seeds (USD)")
    show(fig, height=360)
    conv.round(1)
    """),
    md("""
    **Takeaway.** The spread across eight seeds falls from 168.2 USD at 1,000 paths to 5.6 USD at 300,000, roughly as
    1 / sqrt(paths) (a factor 3.2 per tenfold) within the noise of a standard deviation taken over eight seeds.
    """),
    code("""
    mc_times, mc = {}, {}
    for device in DEVICES:
        monte_carlo_var(two, synth, 0.99, 1, 2000, n_paths=10_000, device=device)  # warm-up
        t0 = time.perf_counter()
        mc[device] = monte_carlo_var(two, synth, 0.99, 1, 2000, n_paths=500_000, device=device)
        mc_times[device] = time.perf_counter() - t0
    print("500,000 paths x 5 positions;", ", ".join(f"{d}: {s:.2f} s" for d, s in mc_times.items()))
    for d, res in mc.items():
        print(f"  {d}: VaR {res.var:,.4f}  ES {res.es:,.4f}")
    """),
    md("""
    **Note on the timings.** The random numbers are always drawn on the host (so the paths are the same on every
    device); the GPU only revalues. Whether it pays is recorded by `scripts/bench_options.py` in `MC_GPU_PAYS` and
    `OPTIONS_GPU_PAYS`, which choose the default device.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 7. VaR and ES of a backtest

    **What.** `var_es(pnl, level)` accepts an array, a Series or a `BacktestResult` (its daily `net` pnl): losses are
    sorted and `n_tail = ceil(n (1 - level))`; VaR is the `n_tail`-th largest loss, ES the mean of the `n_tail` largest.
    """),
    code("""
    from commodities_quant.backtest import backtest
    from commodities_quant.panel import asset_panel
    from commodities_quant.signals import momentum, ts_sign, vol_target

    rng = np.random.default_rng(3)
    bdays = pd.bdate_range("2015-01-02", periods=2500)
    frames = {f"X{i}": pd.DataFrame({"base_date": bdays, "ret": rng.normal(0.0002 * (i - 2), 0.01, 2500),
                                     "rolled": np.arange(2500) % 63 == 62}) for i in range(5)}
    panel = asset_panel(frames)
    result = backtest(vol_target(ts_sign(momentum(panel, 126, 5)), panel, target=0.10), panel,
                      dict.fromkeys(panel.pnl.columns, 2e-4))
    for level in (0.95, 0.99):
        v, e = var_es(result, level)
        print(f"daily net pnl, level {level}: VaR {v:.5f}  ES {e:.5f}  (of {int(result.frame['net'].notna().sum())} days)")
    """),
    md("""
    **Takeaway.** The tail of a backtest is read straight from its daily net pnl: 0.00652 (VaR) and 0.00744 (ES) of
    notional at 99 % over 2,500 days, in the pnl's own unit.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 8. The command line

    **What.** `commodities-quant iv QUOTES` computes the vols of a quote file (forwards taken from the stored history
    when the file has none) and prints the ATM vol of each expiry; `commodities-quant risk PORTFOLIO` prints VaR and
    ES by the chosen methods, as of the last date on which every root has a return unless `--as-of` is given.
    """),
    code("""
    import os
    import subprocess


    def cli(*args: str) -> None:
        run = subprocess.run(
            [sys.executable, "-c", "from commodities_quant.cli import main; main()", *args],
            capture_output=True, text=True, cwd=ROOT, env={**os.environ, "NO_COLOR": "1"},
        )
        print(scrub(f"$ commodities-quant {' '.join(args)}   (exit {run.returncode})"))
        print(scrub((run.stdout or run.stderr).strip()))
        print()


    quotes.to_csv(TMP / "zs_chain.csv", index=False)
    portfolio.to_csv(TMP / "zs_book.csv", index=False)
    cli("iv", str(TMP / "zs_chain.csv"), "--output", str(TMP / "zs_chain_iv.parquet"))
    cli("risk", str(TMP / "zs_book.csv"), "--level", "0.95", "--paths", "100000", "--device", "cpu")
    portfolio.assign(underlying=["ZS", "ZS", "CL"]).to_csv(TMP / "mixed.csv", index=False)
    cli("risk", str(TMP / "mixed.csv"), "--method", "historical")
    """),
    md("""
    **Takeaway.** The command line gives the library's numbers for the same book (historical 1,949.65 and parametric
    2,342.78 USD at 95 %, as in section 5; Monte Carlo moves with 100,000 paths instead of 200,000), and exits 1 with
    the reason when no method can run: ZS and CL share 14 dates, fewer than the 100 scenarios a 99 % VaR needs.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 9. Non-stop behaviour

    **What.** A quote file with bad rows loads the good ones and counts the rest in the log; a price outside the
    no-arbitrage bounds gives a NaN vol, not an exception; too little history gives a NaN VaR with a note. Only
    configuration errors raise (a missing column, an option without a vol, a level outside (0, 1)).
    """),
    code("""
    from commodities_quant import ConfigError
    from commodities_quant.options import load_option_quotes

    messy = quotes.head(6).copy()
    messy.loc[1, "price"] = np.nan
    messy.loc[2, "strike"] = -5
    messy.loc[3, "kind"] = "X"
    messy.loc[4, "price"] = 2_000.0  # above the forward: no vol
    messy.to_csv(TMP / "messy.csv", index=False)
    with captured_logs() as logs:
        loaded = load_option_quotes(TMP / "messy.csv")
        vols = implied_vols(loaded)
    print("\\n".join(logs))
    print(vols[["strike", "kind", "price", "iv"]].round(4).to_string())
    print()
    with captured_logs() as logs:
        both = risk_returns({"ZS": series["ZS"], "CL": series["CL"]}, AS_OF, window=500)
        cl_book = book(portfolio.assign(underlying=["ZS", "CL", "CL"], forward=[fwd, 70.0, 70.0],
                                        strike=[np.nan, 75.0, 65.0]), AS_OF, {"ZS": SPECS["ZS"].unit, "CL": SPECS["CL"].unit})
        res = historical_var(cl_book, both, 0.99)
    print("\\n".join(logs))
    print(f"ZS + CL historical VaR: {res.var} ({res.note})")
    for bad in (lambda: var_es(np.ones(5), 1.0), lambda: book(portfolio.assign(vol=np.nan), AS_OF, {"ZS": "USc/bu"})):
        try:
            bad()
        except ConfigError as exc:
            print("ConfigError:", exc)
    """),
    md("""
    **Takeaway.** Bad rows and unresolvable prices are counted and visible; a VaR that the data cannot support comes
    back as NaN with the reason, and only wrong configuration stops the call.
    """),
]


if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "05_options_and_risk.ipynb")

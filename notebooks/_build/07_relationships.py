"""Generator of notebooks/07_relationships.ipynb: lead-lag, unit roots and cointegration (M6).

Run from the repo root::

    make nb-07
    uv run --group notebooks --all-extras python notebooks/_build/07_relationships.py [--no-exec]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import ROOT, SETUP_CELL, build, code, md  # noqa: E402

CELLS = [
    md("""
    # Relationships between series: lead-lag, unit roots, cointegration

    Which series moves first, whether a series wanders without an anchor, and whether several series share one:
    the statistics behind a spread trade or a hedge ratio.

    | # | Section | Module(s) |
    |---|---|---|
    | 1 | A planted lag of 3 rows, with and without prewhitening | `leadlag` |
    | 2 | Is the p-value honest? Independent autocorrelated pairs | `leadlag` |
    | 3 | The lead-lag matrix of many series | `leadlag` |
    | 4 | Two calendars: Hayashi-Yoshida | `leadlag` |
    | 5 | Granger causality | `leadlag` |
    | 6 | Unit roots and a confirmatory verdict | `unitroot` |
    | 7 | A cointegrated triple: Johansen, its bootstrap, hedge ratios | `cointegration` |
    | 8 | Bootstrap against asymptotic critical values in a short sample | `cointegration` |
    | 9 | A hedge ratio that moves: the Kalman filter | `cointegration` |
    | 10 | The seed data (illustrative only) | `services` |
    | 11 | The command line | `commodities-quant leadlag`, `coint`, `unitroot` |
    | 12 | Non-stop behaviour | everywhere |

    **Everything runs offline.** Sections 1 to 9 use seeded synthetic data with known answers: every claim is checked
    against the truth that generated it. The stored seed data is thin (tens of common rows per pair), so section 10
    only shows what the functions say about it, warnings included.

    **Conventions.** A positive lag k means x leads y by k rows: `corr(x[t-k], y[t])`. Lags count rows of the common
    dates; with gaps in the data a row is not a calendar session. Lead-lag runs on returns; unit roots and
    cointegration on levels (roots: `log(ratio_adjusted)`; spreads: `difference_adjusted`, never logged).
    """),
    code(SETUP_CELL),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. A planted lag of 3 rows, with and without prewhitening

    **What.** `x` is an AR(1) return series (φ = 0.6) and `y[t] = 0.4·x[t-3] + noise`, the noise itself AR(1). The
    raw cross-correlation of two autocorrelated series is smeared over neighbouring lags, and its pointwise band
    ±1.96/√n is too narrow. `cross_correlation(x, y, prewhiten=True)` first filters each series by its own AR model
    (order by BIC, Haugh 1976). Each lag k of the residuals a, b is then scored by the robust statistic
    `t_k = Σ a[t-k] b[t] / √Σ a[t-k]² b[t]²`, N(0, 1) under independence even when the two series share their volatility
    (Dalla, Giraitis and Phillips 2022). The best lag is the largest |t_k|, with the Šidák p-value
    `1 - (2Φ(|t|) - 1)^(2L+1)` of being the best of 2L+1 lags. The lead-lag ratio Σ_{k>0} ccf² / Σ_{k<0} ccf² is
    above 1 when x leads.
    """),
    code("""
    import numpy as np

    from commodities_quant import gpu_available
    from commodities_quant.leadlag import cross_correlation, prewhiten, sidak_pvalue

    # GPU cells run when a GPU is usable; COMMODITIES_QUANT_DEVICE=cpu skips them (e.g. while another job holds it)
    DEVICES = ("cpu", "gpu") if gpu_available() and os.environ.get("COMMODITIES_QUANT_DEVICE") != "cpu" else ("cpu",)
    print("devices:", DEVICES)


    def ar1(rng, n, phi):
        e, out = rng.standard_normal(n), np.zeros(n)
        for t in range(1, n):
            out[t] = phi * out[t - 1] + e[t]
        return out


    rng = np.random.default_rng(7)
    n = 1000
    idx = pd.bdate_range("2020-01-01", periods=n)
    xs = ar1(rng, n + 3, 0.6)
    x = pd.Series(xs[3:], index=idx, name="x")
    y = pd.Series(0.4 * xs[:-3] + ar1(rng, n, 0.6), index=idx, name="y")

    raw = cross_correlation(x, y, max_lag=10, prewhiten=False)
    white = cross_correlation(x, y, max_lag=10)
    print(f"AR orders chosen by BIC: x {prewhiten(x)[1]}, y {prewhiten(y)[1]}")
    for name, r in (("raw", raw), ("prewhitened", white)):
        print(f"{name:<12} best lag {r.best_lag:+d}  corr {r.best_corr:.3f}  Sidak p {r.pvalue:.1e}  "
              f"lead-lag ratio {r.llr:.2f}  lags beyond the band: {int(np.sum(np.abs(r.ccf) > r.band))}")
    back = cross_correlation(y, x, max_lag=10)
    print(f"reversed     best lag {back.best_lag:+d}  lead-lag ratio {back.llr:.2f}")

    fig = go.Figure()
    for name, r in (("raw", raw), ("prewhitened", white)):
        fig.add_bar(x=r.lags, y=r.ccf, name=name)
    fig.add_hline(y=white.band, line_dash="dot", line_color="grey")
    fig.add_hline(y=-white.band, line_dash="dot", line_color="grey")
    fig.update_layout(title="Cross-correlation of x[t-k] and y[t]", xaxis_title="lag k (rows; > 0: x leads)",
                      yaxis_title="correlation", barmode="group")
    show(fig, 420)
    """),
    md("""
    **Takeaway.** Both find lag +3 (x leads y by 3 rows), and the reversed call gives −3 with a ratio below 1. Without
    prewhitening, 16 of the 21 lags lie outside the ±1.96/√n band: the autocorrelation of both series smears the
    relationship over neighbouring lags. After prewhitening (BIC picks an AR(1) for each) only the planted lag does,
    and the lead-lag ratio rises from 6.2 to 15.4.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. Is the p-value honest? Independent autocorrelated pairs

    **What.** Two kinds of unrelated pairs, where a test at 5 % should reject about 5 % of them:

    - 400 pairs of *independent* AR(1) series (φ = 0.8, 250 rows each), with and without prewhitening;
    - 400 pairs with independent shocks but *one shared* GARCH(1, 1) volatility (500 rows each), as related commodities
      have. Here the robust statistic is compared with the plain `|r| √n`, from the same cross-correlations.
    """),
    code("""
    rng = np.random.default_rng(11)
    rejected = {"raw": 0, "prewhitened": 0}
    for _ in range(400):
        a, b = pd.Series(ar1(rng, 250, 0.8)), pd.Series(ar1(rng, 250, 0.8))
        rejected["raw"] += cross_correlation(a, b, max_lag=10, prewhiten=False).pvalue < 0.05
        rejected["prewhitened"] += cross_correlation(a, b, max_lag=10).pvalue < 0.05
    print("autocorrelated:", {k: f"{v / 400:.1%}" for k, v in rejected.items()}, "(nominal 5 %)")


    def shared_vol_pair(rng, n=500):
        shocks, out, s2, prev = rng.standard_normal((n, 2)), np.empty((n, 2)), 1.0, 0.0
        for t in range(n):
            s2 = 0.02 + 0.15 * prev**2 + 0.83 * s2 if t else 1.0
            out[t] = np.sqrt(s2) * shocks[t]
            prev = out[t, 0]
        return pd.Series(out[:, 0]), pd.Series(out[:, 1])


    rejected = {"plain r sqrt(n)": 0, "robust": 0}
    for _ in range(400):
        res = cross_correlation(*shared_vol_pair(rng), max_lag=10)
        rejected["plain r sqrt(n)"] += sidak_pvalue(float(np.max(np.abs(res.ccf))), res.n, len(res.lags)) < 0.05
        rejected["robust"] += res.pvalue < 0.05
    print("shared volatility:", {k: f"{v / 400:.1%}" for k, v in rejected.items()}, "(nominal 5 %)")
    """),
    md("""
    **Takeaway.** Without prewhitening, the best lag of two unrelated series is called significant in 55.2 % of the
    pairs; after prewhitening in 5.5 %, close to the nominal 5 %. With a shared volatility, the plain `|r| √n` calls a
    lead-lag in 30.2 % of the pairs; the robust statistic in 4.0 %. Both corrections are on by default, and
    Granger uses a heteroskedasticity-robust (HC1) covariance for the same reason.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. The lead-lag matrix of many series

    **What.** `lead_lag_matrix(returns)` gives the best lag, its correlation, its Šidák p-value and the lead-lag ratio
    of every pair at once: after prewhitening each column, the cross-products of all pairs at one lag are one matrix
    product, batched on the GPU when it pays (`LEADLAG_GPU_PAYS` stays False: benchmarked on an idle GPU, a tie). Entry
    [i, j] reads "i leads j by that many rows". Planted: `a` leads `b` by 2 and `c` by 4, `e` follows `b` by 1 (so
    `a` leads `e` by 3), `d` is independent.
    """),
    code("""
    import time

    from commodities_quant.leadlag import lead_lag_matrix

    rng = np.random.default_rng(3)
    n = 800
    base = ar1(rng, n + 7, 0.3)
    b_ = 0.6 * base[5 : n + 5] + rng.standard_normal(n)
    frame = pd.DataFrame({
        "a": base[7:],
        "b": b_,
        "c": 0.6 * base[3 : n + 3] + rng.standard_normal(n),
        "d": rng.standard_normal(n),
        "e": np.r_[0.0, 0.7 * b_[:-1]] + rng.standard_normal(n),
    }, index=pd.bdate_range("2020-01-01", periods=n))
    mat = lead_lag_matrix(frame, max_lag=8)
    print("best lag where the Sidak p-value < 1 %:")
    print(mat.best_lag.where(mat.pvalue < 0.01).to_string(na_rep="."))

    fig = go.Figure(go.Heatmap(z=mat.best_lag.where(mat.pvalue < 0.01), x=list(frame.columns),
                               y=list(frame.columns), colorscale="RdBu", zmid=0, texttemplate="%{z}"))
    fig.update_layout(title="Rows lead columns by ... rows (p < 1 %)", yaxis_autorange="reversed")
    show(fig, 380)

    wide = pd.DataFrame(np.random.default_rng(5).standard_normal((2000, 60)))
    for device in DEVICES:
        lead_lag_matrix(wide, max_lag=10, prewhiten=False, device=device)  # warm-up
        t0 = time.perf_counter()
        out = lead_lag_matrix(wide, max_lag=10, prewhiten=False, device=device)
        print(f"60 x 60 pairs, 21 lags, 2000 rows on {device}: {time.perf_counter() - t0:.3f} s")
    """),
    md("""
    **Takeaway.** Every planted relation is found with its sign and size (a leads b by 2, c by 4, e by 3; b leads e
    by 1; and the implied b → c 2 and c → e −1); the matrix is antisymmetric and the independent `d` leads nothing.
    The 1,770 pairs of 60 series at 21 lags take a few hundredths of a second on the CPU.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. Two calendars: Hayashi-Yoshida

    **What.** Two markets with different holidays: each misses its own 10 % of the sessions. `y` follows a latent
    log-price 2 sessions late. Aligning the two on common dates makes each return span a different interval;
    forward-filling invents zero returns. `hayashi_yoshida(x_levels, y_levels)` (Hoffmann, Rosenbaum and Yoshida 2013)
    keeps each series' own dates and sums the products of every pair of overlapping return intervals, shifted by the
    lag; time is the position on the union of both calendars.
    """),
    code("""
    from commodities_quant.leadlag import hayashi_yoshida

    rng = np.random.default_rng(5)
    n = 1500
    days = pd.bdate_range("2020-01-01", periods=n)
    latent = np.cumsum(rng.standard_normal(n + 2))
    x_lv = pd.Series(latent[2:], index=days)
    y_lv = pd.Series(latent[:-2] + 0.3 * rng.standard_normal(n), index=days)
    holidays = rng.permutation(np.arange(1, n - 1))
    x_lv = x_lv.drop(days[holidays[:150]])
    y_lv = y_lv.drop(days[holidays[150:300]])

    hy = hayashi_yoshida(x_lv, y_lv, max_lag=6)
    common = cross_correlation(x_lv.diff(), y_lv.diff(), max_lag=6, prewhiten=False)
    union = x_lv.index.union(y_lv.index)
    filled = cross_correlation(x_lv.reindex(union).ffill().diff(), y_lv.reindex(union).ffill().diff(), max_lag=6,
                               prewhiten=False)
    print(pd.DataFrame({
        "method": ["Hayashi-Yoshida (own dates)", "returns on each calendar, common dates", "forward-filled union"],
        "best lag": [hy.best_lag, common.best_lag, filled.best_lag],
        "corr at the best lag": [hy.best_corr, common.best_corr, filled.best_corr],
        "corr at lag 2": [hy.corr[hy.lags == 2][0], common.ccf[common.lags == 2][0], filled.ccf[filled.lags == 2][0]],
    }).round(3).to_string(index=False))
    """),
    md("""
    **Takeaway.** All three find lag 2, but only Hayashi-Yoshida keeps the strength of the relationship: 0.93,
    against 0.64 when each calendar's returns are aligned on common dates and 0.75 after forward-filling, which
    inserts zero returns. Its correlation is not demeaned and carries no p-value.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. Granger causality

    **What.** `granger(x, y)` fits a bivariate VAR on the common dates (order by BIC) and tests, both ways, whether the
    other series' lags add to a series' own (F test; the `ssr_ftest` of statsmodels). On the pair of section 1, x's
    past predicts y and not the reverse.
    """),
    code("""
    from commodities_quant.leadlag import granger

    g = granger(x, y, max_lag=10)
    print(f"VAR order {g.lag} by BIC, {g.n} rows")
    print(f"x -> y: F {g.f_xy:8.2f}  p {g.p_xy:.1e}")
    print(f"y -> x: F {g.f_yx:8.2f}  p {g.p_yx:.3f}")
    """),
    md("""
    **Takeaway.** x Granger-causes y (F 33.6, p 2.7e-26) and y does not cause x (p 0.54). BIC picks a VAR of order 4:
    the planted lag of 3 plus the autocorrelation of y's noise.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. Unit roots and a confirmatory verdict

    **What.** `unit_root(series)` runs ADF and DF-GLS (Elliott, Rothenberg and Stock) with lags by Ng and Perron's
    MAIC, Phillips-Perron, KPSS (whose null is *stationarity*) and Zivot-Andrews (one structural break), with
    p-values from `arch`'s response surfaces. `verdict` reads them together: *stationary* when ADF or DF-GLS rejects
    a unit root and KPSS does not reject stationarity; *unit root* when the reverse; *inconclusive* otherwise.
    """),
    code("""
    from commodities_quant.unitroot import unit_root, verdict

    rng = np.random.default_rng(21)
    n = 500
    t_ = np.arange(n)
    cases = {
        "random walk": np.cumsum(rng.standard_normal(n)),
        "AR(1) phi 0.5": ar1(rng, n, 0.5),
        "AR(1) phi 0.97": ar1(rng, n, 0.97),
        "trend + AR(1) 0.5": 0.05 * t_ + ar1(rng, n, 0.5),
    }
    rows = []
    for name, values in cases.items():
        for trend in ("c", "ct"):
            table = unit_root(pd.Series(values), trend=trend)
            rows.append({"series": name, "trend": trend, "ADF p": table.loc["adf", "pvalue"],
                         "DF-GLS p": table.loc["dfgls", "pvalue"], "KPSS p": table.loc["kpss", "pvalue"],
                         "ZA p": table.loc["za", "pvalue"], "verdict": verdict(table)})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print()
    print(unit_root(pd.Series(cases["random walk"])).round(3).to_string())
    """),
    md("""
    **Takeaway.** The random walk and the AR(1) with φ = 0.5 get the right verdict with either deterministic term.
    Near a unit root (φ = 0.97, 500 rows) the tests disagree once a trend is allowed: *inconclusive*, the honest
    answer when power is low. A trend-stationary series tested with a constant only looks like a unit root (ADF p
    0.85, KPSS rejects); with `trend="ct"` it is stationary. Choose the deterministic terms from a plot before reading
    the verdict.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 7. A cointegrated triple: Johansen, its bootstrap, hedge ratios

    **What.** `b` and `c` are independent random walks and `a = 1.5·b − 0.5·c + u`, `u` an AR(1) with φ = 0.6, so the
    three share one cointegrating vector (1, −1.5, 0.5) and the spread `u` has a half-life of
    ln 0.5 / ln 0.6 = 1.36 rows. `johansen(levels)` gives the trace and maximum-eigenvalue statistics (equal to
    statsmodels' `coint_johansen` for one or more lagged differences, computed through a symmetric eigenproblem: real
    eigenvalues, no complex warning), Osterwald-Lenum critical values and wild-bootstrap p-values (Cavaliere, Rahbek
    and Taylor 2012), from which the rank is chosen in sequence. `hedge_ratio(y, x, method)` estimates the vector as
    a regression: OLS, dynamic OLS (Stock and Watson), fully modified OLS (Phillips and Hansen), canonical
    cointegrating regression (Park), or the first Johansen vector.
    """),
    code("""
    import warnings

    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    from commodities_quant.cointegration import hedge_ratio, johansen

    rng = np.random.default_rng(10)
    n = 500
    b_lv, c_lv = np.cumsum(rng.standard_normal(n)), np.cumsum(rng.standard_normal(n))
    u = ar1(rng, n, 0.6)
    levels = pd.DataFrame({"a": 1.5 * b_lv - 0.5 * c_lv + u, "b": b_lv, "c": c_lv},
                          index=pd.bdate_range("2020-01-01", periods=n))

    t0 = time.perf_counter()
    res = johansen(levels, k_ar_diff=1, bootstrap=399, seed=0)
    print(f"Johansen with 399 bootstrap replications: {time.perf_counter() - t0:.2f} s")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ref = coint_johansen(levels.to_numpy(), 0, 1)
    print(f"largest gap to statsmodels: trace {np.max(np.abs(res.trace - ref.lr1)):.1e}, "
          f"max-eig {np.max(np.abs(res.max_eig - ref.lr2)):.1e}; statsmodels warnings: "
          f"{sorted({w.category.__name__ for w in caught}) or 'none'}")
    print(pd.DataFrame({"H0: rank <=": range(3), "trace": res.trace, "95 %": res.crit_trace[:, 1],
                        "bootstrap p": res.pvalue_trace, "max-eig": res.max_eig}).round(3).to_string(index=False))
    print(f"rank {res.rank} (asymptotic {res.rank_asymptotic}); first vector {res.beta['ci1'].round(3).tolist()}"
          " (truth [1, -1.5, 0.5])")

    rows = []
    for method in ("ols", "dols", "fmols", "ccr", "johansen"):
        h = hedge_ratio(levels["a"], levels[["b", "c"]], method=method)
        rows.append({"method": method, "beta b": h.beta["b"], "se b": h.se["b"], "beta c": h.beta["c"],
                     "se c": h.se["c"], "half-life": h.half_life})
    print()
    print(pd.DataFrame(rows).round(4).to_string(index=False), " (truth: 1.5, -0.5, half-life 1.36)")
    """),
    md("""
    **Takeaway.** Johansen equals statsmodels to 8e-11, without the `ComplexWarning` statsmodels raises on this data.
    The bootstrap rejects rank 0 (p 0.002) and not rank 1 (p 0.11): rank 1, as planted, with the vector
    (1, −1.503, 0.533) against (1, −1.5, 0.5). The five hedge estimators agree with each other: about 1.504 for b and
    −0.53 to −0.54 for c (truth −0.5, about two standard errors away); the spread's half-life comes out at 1.47 rows
    against 1.36. 399 bootstrap replications take a fraction of a second.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 8. Bootstrap against asymptotic critical values

    **What.** 200 systems of three *independent* random walks, 80 rows each, three lagged differences. The true rank is
    0, so a 5 % test of "rank 0" should reject about 5 % of them. The wild bootstrap rebuilds the statistic's
    distribution from the data at hand. A second check uses long samples (1000 rows, one lagged difference) with the
    asymptotic critical values only (`bootstrap=0`), for `det_order` 0 and 1.
    """),
    code("""
    t0 = time.perf_counter()
    reject = {"asymptotic": 0, "bootstrap": 0}
    for s in range(200):
        walks = pd.DataFrame(np.cumsum(np.random.default_rng(1000 + s).standard_normal((80, 3)), axis=0))
        r = johansen(walks, k_ar_diff=3, bootstrap=199, seed=s)
        reject["asymptotic"] += r.trace[0] > r.crit_trace[0, 1]
        reject["bootstrap"] += r.pvalue_trace[0] <= 0.05
    print("80 rows:", {k: f"{v / 200:.1%}" for k, v in reject.items()}, f"(nominal 5 %; {time.perf_counter() - t0:.0f} s)")

    long = {0: 0, 1: 0}
    for s in range(200):
        walks = pd.DataFrame(np.cumsum(np.random.default_rng(5000 + s).standard_normal((1000, 2)), axis=0))
        for det in long:
            r = johansen(walks, det_order=det, k_ar_diff=1, bootstrap=0)
            long[det] += r.trace[0] > r.crit_trace[0, 1]
    print("1000 rows, asymptotic:", {f"det_order {d}": f"{v / 200:.1%}" for d, v in long.items()}, "(nominal 5 %)")
    """),
    md("""
    **Takeaway.** With 80 rows and three lagged differences, the asymptotic 5 % test rejects a true rank 0 in 22.5 % of
    the systems; the bootstrap in 7.0 %, close to the nominal level. A long sample does not fix the asymptotic test:
    with 1000 rows it still rejects in 14.0 % (`det_order` 0: the tables assume the levels drift, and these do not) and
    24.5 % (`det_order` 1). This is why the commands use the bootstrap by default (399 replications), and why
    `bootstrap=0` logs a warning.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 9. A hedge ratio that moves: the Kalman filter

    **What.** `kalman_hedge(y, x)` tracks a random-walk `(alpha, beta)` and reports, at each row, the state predicted
    from earlier rows only, the one-step prediction error (the spread) and its z-score. Here the true beta steps from
    1.0 to 1.5 halfway. The series are demeaned by their warm-up means, so a constant shift of either (appended stored
    data) changes nothing.
    """),
    code("""
    from commodities_quant.cointegration import kalman_hedge

    rng = np.random.default_rng(4)
    n = 1000
    xk = np.cumsum(rng.standard_normal(n))
    beta_true = np.where(np.arange(n) < n // 2, 1.0, 1.5)
    kidx = pd.bdate_range("2020-01-01", periods=n)
    yk = pd.Series(beta_true * xk + 0.5 * rng.standard_normal(n), index=kidx)
    xk = pd.Series(xk, index=kidx)
    kal = kalman_hedge(yk, xk, delta=1e-4)
    cut = 700
    later = kalman_hedge(yk.where(yk.index < kidx[cut], 0.0), xk, delta=1e-4)
    print(f"rows before {cut} unchanged when every later y is replaced: {kal.iloc[:cut].equals(later.iloc[:cut])}")
    print(f"shifted inputs give the same beta: "
          f"{np.allclose(kalman_hedge(yk + 7.0, xk - 3.0)['beta'], kal['beta'], equal_nan=True)}")
    print(f"mean beta: rows 400-499 {kal['beta'].iloc[400:500].mean():.3f}, last 100 {kal['beta'].iloc[-100:].mean():.3f}")

    fig = go.Figure()
    fig.add_scatter(x=kidx, y=beta_true, name="true beta", line_dash="dot")
    fig.add_scatter(x=kidx, y=kal["beta"], name="Kalman beta (predicted)")
    fig.update_layout(title="Kalman hedge ratio after a break", yaxis_title="beta")
    show(fig, 380)
    """),
    md("""
    **Takeaway.** The filter adapts after the break (mean beta 1.009 before, 1.510 over the last 100 rows), uses no
    future data (replacing every y after row 700 leaves the earlier rows identical) and ignores a constant shift of
    either input. `delta` sets how fast it adapts: larger follows a break sooner and is noisier.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 10. The seed data (illustrative only)

    **What.** `services.relationship_series` gives levels or returns of stored roots and spreads, one column per asset.
    A missing price breaks the ratio-adjusted chain, so the levels before the last break are NaN and dropped, never
    filled. The seed has long ZS returns but short, gappy histories for the other roots: these cells show what the
    functions say about it, not a finding.
    """),
    code("""
    from commodities_quant import services
    from commodities_quant.config import load_settings

    settings = load_settings()
    assets = ["ZS", "ZM", "ZL", "SOY", "crush"]
    with captured_logs(logging.WARNING) as log:
        lv, _ = services.relationship_series(settings, assets, kind="levels")
        rt, _ = services.relationship_series(settings, assets, kind="returns")
    print(pd.DataFrame({"levels": lv.notna().sum(), "returns": rt.notna().sum()}).T.to_string())
    print(f"common rows ZS/ZM: levels {len(lv[['ZS', 'ZM']].dropna())}, returns {len(rt[['ZS', 'ZM']].dropna())}")
    print(*[line for line in log if "continuous" in line][:3], sep="\\n")

    with captured_logs(logging.WARNING) as log:
        lead = services.leadlag_run(settings, "ZS", "ZM", max_lag=5)
        roots = services.unitroot_run(settings, "ZS", on="returns")
        both = services.coint_run(settings, ["ZS", "ZM"], bootstrap=0)
    print(f"lead-lag ZS/ZM on {lead.n} returns: best lag {lead.ccf.best_lag:+d}, Sidak p {lead.ccf.pvalue:.2f}")
    print(f"unit roots of ZS returns ({roots.n} rows): {roots.verdict}")
    print(f"Johansen ZS/ZM on {both.n} common levels: trace {both.johansen.trace.round(2).tolist()}")
    print(*[line for line in log if "johansen" in line or "hedge" in line], sep="\\n")
    """),
    md("""
    **Takeaway.** Only ZS has a long return history. ZM and ZL have 58 returns and their level chains break, which
    leaves 10 common level rows with ZS; SOY has none. On that data there is no significant lead-lag between ZS and
    ZM (best lag +5, p 0.70), ZS returns are stationary (as returns should be), and Johansen returns NaN with a warning
    instead of a number computed from 10 rows. The level statistics need the longer histories of a fuller data
    source.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 11. The command line

    **What.** `commodities-quant leadlag X Y` prints the cross-correlation, Hayashi-Yoshida and Granger tables;
    `coint ASSET...` the Johansen table, the rank, the hedge ratio and its spread (Engle-Granger and Phillips-Ouliaris
    for two assets); `unitroot ASSET` the tests and the verdict. Only deterministic terms with an intercept are offered
    for stored series. An all-NaN result exits 1 after printing why.
    """),
    code("""
    import subprocess


    def cli(*args: str) -> None:
        run = subprocess.run(
            [sys.executable, "-c", "from commodities_quant.cli import main; main()", *args],
            capture_output=True, text=True, cwd=ROOT, env={**os.environ, "NO_COLOR": "1"},
        )
        print(scrub(f"$ commodities-quant {' '.join(args)}   (exit {run.returncode})"))
        print(scrub(run.stdout.strip()))
        problems = [line for line in run.stderr.splitlines() if "error" in line.lower() or "johansen" in line]
        print(scrub("\\n".join(problems[-2:])))
        print()


    cli("leadlag", "ZS", "ZM", "--max-lag", "5")
    cli("unitroot", "ZS", "--on", "returns")
    cli("coint", "ZS", "ZM", "--bootstrap", "99")
    """),
    md("""
    **Takeaway.** The commands print the services' numbers, as Markdown tables when piped. `coint ZS ZM` prints the
    NaN table, says why (10 common rows) and exits 1, so a script can rely on the exit code.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 12. Non-stop behaviour

    **What.** Too little data, a constant series or collinear series give NaN results with a log line, never an
    exception; only configuration errors raise.
    """),
    code("""
    from commodities_quant.errors import ConfigError

    short = pd.Series(np.arange(8.0))
    with captured_logs(logging.WARNING) as log:
        print("short CCF best corr:", cross_correlation(short, short.shift(1)).best_corr)
        print("short unit-root stats:", unit_root(short)["stat"].tolist())
        twin = levels.assign(d=2 * levels["b"])
        print("collinear Johansen trace:", johansen(twin, k_ar_diff=1, bootstrap=0).trace.tolist())
        print("exact hedge (no spread):", hedge_ratio(2 * levels["b"], levels["b"]).beta.tolist())
    print(*log, sep="\\n")
    try:
        johansen(levels[["a"]], bootstrap=0)
    except ConfigError as exc:
        print("ConfigError:", exc)
    """),
    md("""
    **Takeaway.** Each degenerate input gives NaN and one warning naming the cause; only a request the function
    cannot interpret (one series for Johansen) raises `ConfigError`.

    ---
    ## Summary

    - **Lead-lag:** prewhitened cross-correlation with a robust Šidák p-value of the best lag (5.5 % rejections at
      5 % on unrelated autocorrelated series, against 55.2 % without prewhitening; 4.0 % against 30.2 % with a
      shared volatility), a lead-lag matrix of many series, Hayashi-Yoshida across calendars, robust Granger both
      ways.
    - **Unit roots:** ADF and DF-GLS with MAIC, Phillips-Perron, KPSS and Zivot-Andrews from `arch`, read together by
      a confirmatory verdict.
    - **Cointegration:** Johansen equal to statsmodels, with wild-bootstrap p-values that keep their size in short
      samples (7.0 % against 22.5 %) where the asymptotic test does not, even in long ones; hedge ratios by DOLS (default), FM-OLS, CCR, OLS or Johansen; a Kalman hedge
      without look-ahead.
    - **Stored series:** levels and returns of roots and spreads; only options with an intercept, so appended data
      does not move the estimates. The seed data is too short for the level statistics.
    - **Interfaces:** `commodities-quant leadlag | coint | unitroot` and `POST /v1/leadlag | /v1/cointegration |
      /v1/unitroot`.
    """),
]


if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "07_relationships.ipynb")

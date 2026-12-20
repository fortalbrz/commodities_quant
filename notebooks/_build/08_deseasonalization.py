"""Generator of notebooks/08_deseasonalization.ipynb: deseasonalizing series and futures curves (M7).

Run from the repo root::

    make nb-08
    uv run --group notebooks --all-extras python notebooks/_build/08_deseasonalization.py [--no-exec]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import ROOT, SETUP_CELL, build, code, md  # noqa: E402

CELLS = [
    md("""
    # Deseasonalization: single series and whole futures curves

    How much of a price move is the calendar, and how much is news? For a single series the seasonal is a function of
    the date. For a futures curve it is a function of the **delivery month**, shared by every contract: a March
    contract carries the March premium whether it expires in three months or in fifteen.

    | # | Section | Module(s) |
    |---|---|---|
    | 1 | A planted seasonal with gaps: harmonic regression in calendar time | `deseasonalize` |
    | 2 | Levels on a random walk against differences | `deseasonalize` |
    | 3 | Expanding fit without look-ahead | `deseasonalize` |
    | 4 | MSTL and unobserved components compared | `deseasonalize` |
    | 5 | Seasonality tests: size and power | `deseasonalize` |
    | 6 | The curve premium against per-contract factors | `curve_seasonality` |
    | 7 | A Fourier basis on a 12-month curve | `curve_seasonality` |
    | 8 | The Sørensen two-factor model | `curve_seasonality` |
    | 9 | Constant-maturity PCA, raw and deseasonalized | `curve_seasonality` |
    | 10 | The seed data (illustrative only) | `services` |
    | 11 | The command line and the HTTP API | `deseason`, `curve-season`, `/v1/...` |
    | 12 | Non-stop behaviour | everywhere |

    **Everything runs offline.** Sections 1 to 9 use seeded synthetic data with known answers; section 10 shows what
    the functions say about the stored seed data, which is too short for a seasonal of a single series.

    **Conventions.** Seasonals are in log units (0.03 is about 3 %). Calendar time is `u = (date - 2000-01-01) /
    365.25` years, so gaps and holidays do not shift the phase. A curve's delivery month comes from the contract code
    (CLF27 delivers in January), its time to maturity τ from the stored maturity.
    """),
    code(SETUP_CELL),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. A planted seasonal with gaps: harmonic regression in calendar time

    **What.** A random walk (daily σ 0.002) plus `0.05 cos(2πu) + 0.03 sin(4πu)`, on weekdays over six years, with
    10 % of the days dropped at random and the whole of one March missing. `harmonic_seasonal` regresses the
    **differences** of the series on the differences of `cos(2πku), sin(2πku)` (k = 1..K), chooses K by BIC, and
    returns the seasonal on the input dates and its peak-to-trough amplitude over one year.
    """),
    code("""
    import numpy as np

    from commodities_quant.deseasonalize import by_month, harmonic_seasonal, seasonal_at

    rng = np.random.default_rng(1)
    days = pd.bdate_range("2015-01-01", periods=6 * 261)
    u = (days - pd.Timestamp("2000-01-01")).days.to_numpy() / 365.25
    truth = 0.05 * np.cos(2 * np.pi * u) + 0.03 * np.sin(4 * np.pi * u)
    walk = np.cumsum(0.002 * rng.standard_normal(len(days)))
    series = pd.Series(4.0 + walk + truth, index=days, name="x")
    keep = (rng.random(len(days)) > 0.10) & ~((days.year == 2017) & (days.month == 3))
    gappy = series[keep]

    fit = harmonic_seasonal(gappy.to_frame())
    print(f"rows {len(gappy)} of {len(days)}; harmonics chosen by BIC: {int(fit.harmonics['x'])}")
    print(fit.coef["x"].round(4).to_string())
    true_amp = truth[:261].max() - truth[:261].min()
    print(f"amplitude: fitted {fit.amplitude['x']:.4f}, true over the first year {true_amp:.4f}")

    one_year = pd.date_range("2001-01-01", "2001-12-31")
    uy = (one_year - pd.Timestamp("2000-01-01")).days.to_numpy() / 365.25
    fig = go.Figure()
    fig.add_scatter(x=one_year, y=0.05 * np.cos(2 * np.pi * uy) + 0.03 * np.sin(4 * np.pi * uy), name="truth",
                    line_dash="dot")
    fig.add_scatter(x=one_year, y=seasonal_at(fit, one_year)["x"], name="fitted")
    fig.update_layout(title="Seasonal over one year", yaxis_title="log", xaxis_tickformat="%b")
    show(fig, 360)
    """),
    md("""
    **Takeaway.** With 12 % of the days missing, a whole March among them, BIC picks the two planted harmonics and the
    coefficients land near the truth (a1 0.0532 for 0.05, b2 0.0287 for 0.03; the others within 0.003). The fitted
    amplitude is 0.142 against 0.139. Calendar time keeps the phase right across the gaps.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. Levels on a random walk against differences

    **What.** On a series with a stochastic trend, a regression of the **levels** on the seasonal terms has a random
    walk in its error, a spurious regression: slow waves partly fit the wandering trend. Differencing first removes
    the trend. One hundred independent random walks (daily σ 0.01), first with the seasonal `0.05 cos(2πu)`, then
    with none; `harmonic_seasonal` fits all hundred columns in one batched call, once on levels, once on differences
    (harmonics by BIC in the second case).
    """),
    code("""
    reps = 100
    walks = np.cumsum(0.01 * np.random.default_rng(2).standard_normal((len(days), reps)), axis=0)
    panel = pd.DataFrame(walks + (0.05 * np.cos(2 * np.pi * u))[:, None], index=days)
    null = pd.DataFrame(walks, index=days)
    rows = {}
    for on in ("levels", "differences"):
        a1 = harmonic_seasonal(panel, harmonics=1, on=on).coef.loc["a1"]
        spurious = harmonic_seasonal(null, on=on)
        rows[on] = {"a1 mean (true 0.05)": a1.mean(), "a1 sd": a1.std(),
                    "no seasonal: amplitude": spurious.amplitude.mean(), "no seasonal: r2": spurious.r2.mean(),
                    "no seasonal: mean K": spurious.harmonics.mean()}
    print(pd.DataFrame(rows).T.round(3).to_string())
    """),
    md("""
    **Takeaway.** With a real seasonal, both fits recover a1 with the same spread (0.052 ± 0.014 on levels, 0.051 ±
    0.013 on differences). With no seasonal at all, BIC on the differences chooses no harmonic for every one of the
    hundred walks (mean K 0.00, amplitude 0), while the level fit finds one in most (mean K 0.89, amplitude 0.045)
    and claims to explain 2.7 % of the variance. Differences are the default (`on="differences"`); levels are for
    stationary series.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. Expanding fit without look-ahead

    **What.** A signal may only use the seasonal estimated from data before each date. `expanding_harmonic` sums the
    regression's cross-products cumulatively and shifts them by one row, so each date's seasonal uses earlier rows
    only. It is NaN until three years have been seen. Replacing every value after a cut must leave the earlier rows
    unchanged.
    """),
    code("""
    from commodities_quant.deseasonalize import expanding_harmonic

    exp = expanding_harmonic(series.to_frame(), harmonics=2)["x"]
    cut = days[1000]
    altered = series.copy()
    altered[altered.index > cut] += np.random.default_rng(3).normal(0, 0.05, int((altered.index > cut).sum()))
    again = expanding_harmonic(altered.to_frame(), harmonics=2)["x"]
    print(f"first non-NaN date: {exp.first_valid_index().date()} (three years after {days[0].date()})")
    print(f"rows up to {cut.date()} unchanged after altering every later row: "
          f"{np.allclose(exp[:cut], again[:cut], equal_nan=True)}")
    print(f"rows after the cut that changed: {(abs(exp[cut:] - again[cut:]) > 1e-12).sum()} of {len(exp[cut:])}")
    full_fit = seasonal_at(harmonic_seasonal(series.to_frame(), harmonics=2), days)["x"]
    print(f"last expanding value vs the full-sample fit on that date: {exp.iloc[-1]:.4f} vs {full_fit.iloc[-1]:.4f}")
    """),
    md("""
    **Takeaway.** The first value comes after three years (2018-01-02). Every row up to the cut is identical after
    altering every later row, and the last expanding value equals the full-sample fit on that date (0.0529). It can
    feed a signal without look-ahead.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. MSTL and unobserved components compared

    **What.** Two other estimators of the annual seasonal, both counting **rows** rather than days (a period of 252
    sessions): MSTL (Bandara, Hyndman and Bergmeir), a robust LOESS decomposition, and an unobserved-components model
    with a stochastic trigonometric seasonal (`freq_seasonal`, estimated by maximum likelihood). Both let the seasonal
    drift over the years; the harmonic regression keeps it fixed. They run on the complete series of section 1 (MSTL
    needs evenly spaced rows) and are compared by calendar month with the truth.
    """),
    code("""
    from commodities_quant.deseasonalize import mstl, unobserved_seasonal

    with captured_logs(logging.WARNING) as log:
        decomposition = mstl(series)
        uc = unobserved_seasonal(series, harmonics=2)
    truth_series = pd.Series(truth, index=days)
    table = pd.DataFrame({
        "truth": by_month(truth_series.to_frame("v"))["v"],
        "harmonic": by_month(harmonic_seasonal(series.to_frame("v"), harmonics=2))["v"],
        "mstl": by_month(decomposition[["seasonal_252"]].rename(columns={"seasonal_252": "v"}))["v"],
        "uc (smoothed)": by_month(uc[["smoothed"]].rename(columns={"smoothed": "v"}))["v"],
    })
    print(table.round(4).to_string())
    print("RMSE against the truth by month:", (table.drop(columns="truth").sub(table["truth"], axis=0) ** 2)
          .mean().pow(0.5).round(4).to_dict())
    print(*log, sep="\\n")
    """),
    md("""
    **Takeaway.** All three recover the monthly shape. The fixed harmonic regression is closest when the true seasonal
    is fixed (RMSE 0.0027 by month), UC is close (0.0029) and MSTL, whose LOESS seasonal may drift, is noisier
    (0.0054). Prefer MSTL or UC when the seasonal really changes over the years. They count rows, not days.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. Seasonality tests: size and power

    **What.** `seasonality_tests` runs three tests on the daily changes: Kruskal-Wallis across calendar months, a
    HAC Wald test of the harmonic terms, and an HC1 F-test of month dummies. `season_verdict` calls a series seasonal
    when the Wald test and one other reject at 5 %. Sixty random walks without a seasonal measure the size; sixty
    with the seasonal `0.05 cos(2πu)` (daily σ 0.01, six years) measure the power.
    """),
    code("""
    from commodities_quant.deseasonalize import season_verdict, seasonality_tests

    def rejections(seasonal: bool, n: int = 60) -> pd.Series:
        g = np.random.default_rng(10 if seasonal else 11)
        hits, verdicts = [], []
        for _ in range(n):
            x = np.cumsum(0.01 * g.standard_normal(len(days))) + (0.05 * np.cos(2 * np.pi * u) if seasonal else 0)
            table = seasonality_tests(pd.Series(x, index=days))
            hits.append(table["reject_5"].astype(bool))
            verdicts.append(season_verdict(table) == "seasonal")
        out = pd.DataFrame(hits).mean()
        out["verdict 'seasonal'"] = np.mean(verdicts)
        return out

    print(pd.DataFrame({"size (no seasonal)": rejections(False), "power (0.05 cos)": rejections(True)})
          .round(3).to_string())
    """),
    md("""
    **Takeaway.** Without a seasonal, each test rejects near its 5 % level (3.3 % to 6.7 % over 60 series) and the
    verdict never says "seasonal". With a 0.05 seasonal under daily σ 0.01 (about 16 % a year), the harmonic Wald test
    rejects 90 % of the time, the month tests 52 % to 62 %, and the verdict, which needs two of them, says
    "seasonal" 60 % of the time. It is conservative by design.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. The curve premium against per-contract factors

    **What.** A synthetic corn curve (ZC lists March, May, July, September and December) over four years: log price
    = level (random walk) + slope (random walk around 0.05) × τ + a premium by delivery month + contract noise. The
    planted premium is +0.02 March, +0.03 May, +0.01 July, -0.04 September, -0.02 December.

    Deseasonalizing the first and the third nearby contract separately gives two calendar seasonals that disagree:
    each nearby series jumps whenever it rolls to the next delivery month. `seasonal_premium` instead projects the
    level and slope out of each date's curve (Frisch-Waugh) and estimates one premium per delivery month from every
    contract at once, with Driscoll-Kraay standard errors.
    """),
    code("""
    from commodities_quant.contracts import listed_contracts, parse_code
    from commodities_quant.curve_seasonality import seasonal_premium
    from commodities_quant.instruments import load_instruments

    SPECS = load_instruments()
    ZC, CL = SPECS["ZC"], SPECS["CL"]
    PLANTED = {3: 0.02, 5: 0.03, 7: 0.01, 9: -0.04, 12: -0.02}


    def simulate_curve(spec, years=4, premium=None, seed=0, noise=0.002, start="2019-01-02"):
        \"\"\"Stored-format history with a planted premium by delivery month (every contract with 0 < tau <= 2).\"\"\"
        premium, g = premium or {}, np.random.default_rng(seed)
        dates = pd.bdate_range(start, periods=261 * years)
        level = 4.6 + np.cumsum(0.01 * g.standard_normal(len(dates)))
        slope = 0.05 + np.cumsum(0.002 * g.standard_normal(len(dates)))
        rows = []
        for i, day in enumerate(dates):
            for code in listed_contracts(day.date(), 3 * len(spec.months), spec):
                maturity = pd.Timestamp(spec.maturity(code))
                tau = (maturity - day).days / 365.25
                if 0 < tau <= 2.0:
                    log_price = (level[i] + slope[i] * tau + premium.get(parse_code(code).month, 0.0)
                                 + noise * g.standard_normal())
                    rows.append((day, code, maturity, float(np.exp(log_price))))
        return pd.DataFrame(rows, columns=["base_date", "contract", "maturity", "last_price"])


    corn = simulate_curve(ZC, premium=PLANTED, seed=0)
    corn["tau"] = (corn["maturity"] - corn["base_date"]).dt.days / 365.25
    corn["position"] = corn.groupby("base_date")["tau"].rank().astype(int)
    nearby = corn.pivot(index="base_date", columns="position", values="last_price")[[1, 3]].pipe(np.log)
    nearby.columns = ["nearby 1", "nearby 3"]
    per_contract = by_month(harmonic_seasonal(nearby, harmonics=3))

    fit = seasonal_premium(corn, ZC)
    print(f"dates used {fit.dates_used}, skipped {fit.dates_skipped}, r2 {fit.r2:.3f}")
    table = pd.DataFrame({"planted": pd.Series(PLANTED), "premium": fit.premium, "se": fit.se}).dropna()
    print(table.round(5).to_string())
    print("\\ncalendar seasonal of each nearby series by month (they should agree if the seasonal were per date):")
    print(per_contract.T.round(3).to_string())
    """),
    md("""
    **Takeaway.** The curve premium recovers every planted month to 0.00005 with standard errors of 0.00004 (r²
    0.995 of the within-date variation). The two nearby series give calendar seasonals that disagree in sign:
    nearby 1 is +0.024 in May and -0.023 in August, nearby 3 is -0.020 in March and +0.026 in October. Neither is
    "the" seasonal; each is the planted premium seen through a different roll schedule.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 7. A Fourier basis on a 12-month curve

    **What.** Crude oil lists every month, so one dummy per month spends eleven parameters. When the premium is
    smooth across months, `basis="fourier"` with K harmonics in the delivery month spends 2K at most (2K - 1 at
    K = 6) and shrinks the standard errors. Planted: `0.03 cos(2πm/12)` on a three-year CL curve with ten times the
    contract noise of section 6 (0.02).
    """),
    code("""
    crude = simulate_curve(CL, years=3, premium={m: 0.03 * np.cos(2 * np.pi * m / 12) for m in range(1, 13)}, seed=4,
                           noise=0.02)
    months_fit = seasonal_premium(crude, CL, basis="months")
    fourier_fit = seasonal_premium(crude, CL, basis="fourier", harmonics=1)
    planted = pd.Series(0.03 * np.cos(2 * np.pi * np.arange(1, 13) / 12), index=range(1, 13))
    print(pd.DataFrame({
        "planted": planted, "months": months_fit.premium, "months se": months_fit.se,
        "fourier K=1": fourier_fit.premium, "fourier se": fourier_fit.se,
    }).round(5).to_string())
    for name, f in (("months", months_fit), ("fourier", fourier_fit)):
        print(f"{name}: max error {abs(f.premium - planted).max():.5f}, mean se {f.se.mean():.5f}")
    """),
    md("""
    **Takeaway.** Both bases are unbiased; the two-parameter Fourier fit halves the standard errors (mean 0.00020
    against 0.00045) and the largest error (0.00019 against 0.00047). The dummies remain the safe choice when the
    premium is not smooth, as in grains with a sharp new-crop discount.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 8. The Sørensen two-factor model

    **What.** Sørensen (2002) adds a deterministic seasonal to the Schwartz-Smith model: `ln F(t,T) = e^{-κτ} χ_t +
    ξ_t + A(τ) + s(m)`, with χ a mean-reverting short-term factor and ξ a random-walk long-term factor. `sorensen`
    estimates it by maximum likelihood with a Kalman filter. Each position (the j-th listed contract) has its own
    measurement error. The data here are simulated from the model itself (κ 1.5, σ_χ 0.3, σ_ξ 0.15, ρ 0.3, seasonal
    `0.03 cos(2πm/12)`, three years of CL with six positions).
    """),
    code("""
    from commodities_quant.curve_seasonality import sorensen

    TRUE = {"kappa": 1.5, "sigma_chi": 0.3, "sigma_xi": 0.15, "rho": 0.3, "mu": 0.0, "lam": 0.05, "mu_star": 0.01}


    def a_tau(tau, p):
        k, sc, sx, rho = p["kappa"], p["sigma_chi"], p["sigma_xi"], p["rho"]
        return (p["mu_star"] * tau - (1 - np.exp(-k * tau)) * p["lam"] / k
                + 0.5 * ((1 - np.exp(-2 * k * tau)) * sc**2 / (2 * k) + sx**2 * tau
                         + 2 * (1 - np.exp(-k * tau)) * rho * sc * sx / k))


    def simulate_sorensen(spec, years=3, a1=0.03, positions=6, seed=0):
        g = np.random.default_rng(seed)
        dates = pd.bdate_range("2019-01-02", periods=261 * years)
        k, sc, sx, rho = TRUE["kappa"], TRUE["sigma_chi"], TRUE["sigma_xi"], TRUE["rho"]
        chi, xi, rows = 0.0, 4.0, []
        for i, day in enumerate(dates):
            if i:
                dt_ = (day - dates[i - 1]).days / 365.25
                decay = np.exp(-k * dt_)
                cov = np.array([[sc**2 * (1 - decay**2) / (2 * k), rho * sc * sx * (1 - decay) / k],
                                [rho * sc * sx * (1 - decay) / k, sx**2 * dt_]])
                shock = np.linalg.cholesky(cov) @ g.standard_normal(2)
                chi, xi = decay * chi + shock[0], xi + shock[1]
            for code in listed_contracts(day.date(), positions, spec):
                maturity = pd.Timestamp(spec.maturity(code))
                tau = (maturity - day).days / 365.25
                month = parse_code(code).month
                log_price = (np.exp(-k * tau) * chi + xi + a_tau(tau, TRUE) + a1 * np.cos(2 * np.pi * month / 12)
                             + 0.005 * g.standard_normal())
                rows.append((day, code, maturity, float(np.exp(log_price))))
        return pd.DataFrame(rows, columns=["base_date", "contract", "maturity", "last_price"])


    state_curve = simulate_sorensen(CL)
    sf = sorensen(state_curve, CL, harmonics=1, max_contracts=6)
    keys = ["kappa", "sigma_chi", "sigma_xi", "rho", "a1", "b1"]
    print(f"converged {sf.converged}, log-likelihood {sf.loglike:.1f}, {sf.nobs} dates")
    print(pd.DataFrame({"true": pd.Series({**TRUE, "a1": 0.03, "b1": 0.0})[keys], "estimate": sf.params[keys],
                        "se": sf.se[keys]}).round(4).to_string())
    reduced = seasonal_premium(state_curve, CL, basis="fourier", harmonics=1)
    print(f"premium: max gap Sørensen vs cross-section {abs(sf.premium - reduced.premium).max():.4f}")
    """),
    md("""
    **Takeaway.** The likelihood recovers the model within about one standard error: κ 1.47 ± 0.08 (true 1.5), σ_χ
    0.315 ± 0.017 (0.30), σ_ξ 0.143 ± 0.007 (0.15), ρ 0.20 ± 0.11 (0.3) and the seasonal a1 0.0301 ± 0.0004 (0.03).
    Its premium agrees with the model-free cross-section to 0.0033. The state-space fit adds the factor dynamics; the
    premium itself needs only the cross-section.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 9. Constant-maturity PCA, raw and deseasonalized

    **What.** Principal components of daily changes on a constant-maturity grid (τ = 0.25 ... 1.5 years, linear in τ
    within each date, never across dates) describe the curve's level, slope and curvature. A fixed tenor rolls through
    delivery months, so it picks up the premium as it rolls. `seasonal_pca` runs the PCA on `ln F` and on
    `ln F - s(m)`.
    """),
    code("""
    from commodities_quant.curve_seasonality import seasonal_pca

    pca = seasonal_pca(corn, ZC, fit.premium)
    print(f"rows of daily changes: {pca.n}; tenors {np.round(pca.tenors, 2).tolist()}")
    print(pd.DataFrame({"raw": pca.explained_raw, "deseasonalized": pca.explained_adjusted}).round(4).to_string())
    fig = go.Figure()
    for col in pca.loadings_adjusted:
        fig.add_scatter(x=pca.tenors, y=pca.loadings_adjusted[col], name=f"{col} deseasonalized")
        fig.add_scatter(x=pca.tenors, y=pca.loadings_raw[col], name=f"{col} raw", line_dash="dot")
    fig.update_layout(title="Loadings by tenor", xaxis_title="tau (years)")
    show(fig, 380)
    """),
    md("""
    **Takeaway.** On this synthetic curve, removing the premium raises the first component's share from 94.9 % to
    95.3 % and lowers the third's from 1.06 % to 0.90 %: part of the "curvature" of a fixed tenor was the premium
    rolling through it. The loadings keep their level, slope and curvature shapes. The effect grows with the premium's
    size relative to the daily moves.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 10. The seed data (illustrative only)

    **What.** The stored soybean curve has about 500 dates with up to 12 contracts each, enough for a curve premium.
    The continuous ZS series spans just under two years, short of the two the single-series methods need, so
    `deseason_run` returns NaN with a log line instead of a number fitted to less than two cycles.
    """),
    code("""
    from commodities_quant import services
    from commodities_quant.config import load_settings

    settings = load_settings()
    with captured_logs(logging.WARNING) as log:
        soy = services.curve_season_run(settings, "ZS")
        single = services.deseason_run(settings, "ZS")
    print(f"ZS curve: {soy.dates_used} dates used, {soy.dates_skipped} skipped")
    print(soy.premium.dropna().round(4).to_string(index=False))
    print(f"\\nZS series: {single.n} rows; amplitude {single.amplitude}; verdict {single.verdict}")
    print(*log, sep="\\n")
    """),
    md("""
    **Takeaway.** The stored soybean curve gives a premium with an old-crop / new-crop pattern: +0.0145 for July and
    +0.0085 for May deliveries, -0.0148 for September and -0.0141 for November (standard errors about 0.001), on 393
    dates. 108 dates with fewer than three contracts are skipped and logged. Two years of one curve is illustrative,
    not an estimate to trade on. The continuous ZS levels keep only 39 rows after their last chain break, so the
    single-series seasonal and tests are NaN, each with its log line.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 11. The command line and the HTTP API

    **What.** `commodities-quant deseason ASSET` prints the seasonal by calendar month and the tests;
    `curve-season ROOT` prints the premium by delivery month (`--basis fourier`, `--model sorensen`). An all-NaN result
    exits 1 after the table. `POST /v1/deseasonalize` and `POST /v1/curve-seasonality` return the same numbers and
    never a price or an adjusted series.
    """),
    code("""
    import subprocess
    import warnings


    def cli(*args: str) -> None:
        run = subprocess.run(
            [sys.executable, "-c", "from commodities_quant.cli import main; main()", *args],
            capture_output=True, text=True, cwd=ROOT, env={**os.environ, "NO_COLOR": "1"},
        )
        print(scrub(f"$ commodities-quant {' '.join(args)}   (exit {run.returncode})"))
        print(scrub(run.stdout.strip()))
        print()


    cli("curve-season", "ZS", "--basis", "fourier", "--harmonics", "2")
    cli("deseason", "ZS")

    from commodities_quant.api import create_app

    with warnings.catch_warnings():  # Starlette's notice about its HTTP client library, unrelated to this package
        warnings.simplefilter("ignore")
        from fastapi.testclient import TestClient
        client = TestClient(create_app(settings))
        body = client.post("/v1/curve-seasonality", json={"root": "ZS", "basis": "months"}).json()
    print("POST /v1/curve-seasonality keys:", sorted(body))
    print("premium for November delivery:", [r for r in body["premium"] if r["month"] == 11])
    """),
    md("""
    **Takeaway.** `curve-season` prints the premium by delivery month (months a product does not list are NaN) and the
    dates used. `deseason ZS` prints its NaN tables, says why and exits 1, so a script can rely on the exit code. The
    API returns the same numbers (November -0.0141) and no prices.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 12. Non-stop behaviour

    **What.** Too little history, too few contracts per date, a flat curve or non-positive prices give NaN or drop rows
    with a log line, never an exception; only options the functions cannot interpret raise `ConfigError`.
    """),
    code("""
    from commodities_quant.errors import ConfigError

    thin = corn[corn["position"] <= 2].drop(columns=["tau", "position"])
    flat = corn.drop(columns=["tau", "position"]).iloc[:600].assign(last_price=100.0)
    bad = corn.drop(columns=["tau", "position"]).copy()
    bad.loc[bad.index[:5], "last_price"] = -1.0
    with captured_logs(logging.WARNING) as log:
        print("short series amplitude:", harmonic_seasonal(series.iloc[:200].to_frame()).amplitude.tolist())
        print("two contracts per date, premium all NaN:", seasonal_premium(thin, ZC).premium.isna().all())
        print("flat curve Sørensen converged:", sorensen(flat, ZC, harmonics=1).converged)
        print("non-positive prices dropped, dates used:", seasonal_premium(bad, ZC).dates_used)
    print(*log, sep="\\n")
    try:
        seasonal_premium(corn, ZC, basis="weeks")
    except ConfigError as exc:
        print("ConfigError:", exc)
    """),
    md("""
    **Takeaway.** Each degenerate input gives NaN or drops rows, with one warning naming the cause. Only a request
    the functions cannot interpret (an unknown basis) raises `ConfigError`.

    ---
    ## Summary

    - **Single series:** harmonic regression in calendar time on the differences, with harmonics chosen by
      BIC (none on a random walk), robust to gaps and batched over many columns; an expanding version without look-ahead; MSTL and
      unobserved components for a seasonal that drifts; three tests and a conservative verdict (size near 5 %).
    - **Futures curves:** one premium per delivery month from every contract (level and slope projected out per
      date) with Driscoll-Kraay standard errors, by month dummies or a Fourier basis; an expanding version; the
      Sørensen two-factor model; constant-maturity PCA before and after removing the premium.
    - **Why per delivery month:** per-contract (nearby) seasonals disagree across maturities because each rolls
      through delivery months on its own schedule; the curve premium is one function shared by every contract.
    - **Seed data:** a soybean old-crop / new-crop premium on two years of curves; the single series are too short.
    - **Interfaces:** `commodities-quant deseason | curve-season` and `POST /v1/deseasonalize |
      /v1/curve-seasonality`.
    """),
]


if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "08_deseasonalization.ipynb")

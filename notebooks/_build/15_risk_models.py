"""Generator of notebooks/15_risk_models.ipynb: tail models, VaR backtests, stress, attribution and Student-t GARCH.

Run from the repo root::

    make nb-15
    uv run --group notebooks --all-extras python notebooks/_build/15_risk_models.py [--no-exec]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import ROOT, SETUP_CELL, build, code, md  # noqa: E402

HELPERS = '''
# --- Helpers: one look for every figure --------------------------------------------------------------------------
import numpy as np
import plotly.subplots as psub

pio.renderers.default = "plotly_mimetype+notebook_connected"
BLUE, ORANGE, GREEN, RED, GREY = COLORS[0], COLORS[1], COLORS[2], "#ec4647", "#8a8f98"
pio.templates["cq"].layout.legend.update(y=-0.25, yanchor="top")
pio.templates["cq"].layout.margin.b = 100
'''

CELLS = [
    md("""
    # Tail risk: models, tests, stress and attribution

    The risk module values a book of futures and options with historical, delta-normal and Gaussian Monte Carlo VaR.
    Commodity returns have volatility clusters and fat tails, so those methods are too low after a calm spell and
    too high after a storm. This notebook adds tail models that follow the current volatility and the shape of the tail,
    tests that say whether a VaR model is any good, stress P&L, and a split of the risk into its sources. All offline.

    | # | Section | Function |
    |---|---|---|
    | 1 | A VaR that follows the volatility | `garch_fit`, `fhs_var`, `rolling_var` |
    | 2 | Is the model any good? | `kupiec_pof`, `christoffersen_independence` |
    | 3 | The shape of the tail | `gpd_fit`, `evt_var` |
    | 4 | Stress scenarios | `shock_stress`, `window_stress` |
    | 5 | Where the risk comes from | `risk_contributions`, `factor_attribution`, `sector_factors` |
    | 6 | On the shipped histories | `services.tail_risk_run` |
    | 7 | Fat tails inside the model, and a covariance for tomorrow | `garch_fit(dist="t")`, `garch_t_var`, `ccc_covariance` |

    Titles say what the data is: **synthetic, seeded** (generated here, reproducible, planted effects, no trading
    claim) or **seed data** (the curves shipped in `data/`).
    """),
    code(SETUP_CELL),
    code(HELPERS),
    code('''
    # --- One synthetic book return series: GARCH volatility clusters with fat-tailed shocks -----------------------
    from commodities_quant.risk import var_es
    from commodities_quant.risk_models import (
        christoffersen_independence, evt_var, factor_attribution, fhs_var, garch_fit, gpd_fit, kupiec_pof,
        risk_contributions, rolling_var, sector_factors, shock_stress, var_exceptions, window_stress,
    )


    def sim_returns(n: int, seed: int, df: float = 5.0, omega: float = 2e-6, alpha: float = 0.10, beta: float = 0.88):
        """GARCH(1,1) with Student-t shocks (unit variance): clusters and fat tails."""
        rng = np.random.default_rng(seed)
        z = rng.standard_t(df, n) / np.sqrt(df / (df - 2.0))
        r, s2 = np.empty(n), omega / (1.0 - alpha - beta)
        for t in range(n):
            r[t] = np.sqrt(s2) * z[t]
            s2 = omega + alpha * r[t] ** 2 + beta * s2
        return r


    N = 3500
    DAYS = pd.bdate_range("2010-01-04", periods=N)
    R = pd.Series(sim_returns(N, 15), index=DAYS)
    fit = garch_fit(R.to_numpy())
    print(f"{N} daily returns: volatility {R.std():.2%} a day, kurtosis {R.kurt() + 3:.1f} (a normal has 3)")
    print(f"RESULT garch_persistence {fit.alpha + fit.beta:.3f}")
    print(f"RESULT kurtosis {R.kurt() + 3:.2f}")
    '''),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. A VaR that follows the volatility  *(synthetic, seeded)*

    **Question.** After a quiet month the last 750 days still contain the old storms. After a violent week they
    still contain the old calm. Can the VaR adapt?

    **Setup.** `garch_fit` removes the volatility cycle (GARCH(1,1), fitted by a grid search that needs no optimiser
    library). `fhs_var` bootstraps the *standardised* residuals through the fitted recursion, starting from today's
    conditional volatility: filtered historical simulation. `rolling_var` builds the VaR of every day from the returns
    before it (never the day itself), here for the historical window and for the filtered simulation (refitted every 63
    days).
    """),
    code("""
    WINDOW = 750
    HIST = rolling_var(R, "historical", 0.99, window=WINDOW)
    FHS = rolling_var(R, "fhs", 0.99, window=WINDOW, refit=63)
    ex_h, ex_f = var_exceptions(R, HIST), var_exceptions(R, FHS)
    n_test = int(FHS.notna().sum())
    print(f"{n_test} test days, {0.01 * n_test:.0f} exceptions expected at 99 %")
    print(f"RESULT exceptions_historical {int(ex_h.sum())}")
    print(f"RESULT exceptions_fhs {int(ex_f.sum())}")
    print(f"RESULT expected_exceptions {0.01 * n_test:.1f}")
    spread_h, spread_f = HIST.dropna().max() / HIST.dropna().min(), FHS.dropna().max() / FHS.dropna().min()
    print(f"RESULT var_range_historical {spread_h:.2f}")
    print(f"RESULT var_range_fhs {spread_f:.2f}")
    """),
    code("""
    view = slice(N - 700, N)
    r_, h_, f_ = R.iloc[view], HIST.iloc[view], FHS.iloc[view]
    fig = go.Figure()
    fig.add_scatter(x=r_.index, y=r_ * 100, mode="lines", line=dict(color="#b9c3d1", width=1), name="daily return")
    fig.add_scatter(x=h_.index, y=-h_ * 100, mode="lines", line=dict(color=GREY, width=2.5), name="-VaR, historical window")
    fig.add_scatter(x=f_.index, y=-f_ * 100, mode="lines", line=dict(color=BLUE, width=3), name="-VaR, filtered simulation")
    hit = r_[ex_f.iloc[view]]
    fig.add_scatter(x=hit.index, y=hit * 100, mode="markers", marker=dict(color=RED, size=9, symbol="x"), name="exception (filtered)")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="return and 99 % VaR (% of capital)")
    fig.update_layout(title="The filtered VaR breathes with the volatility; the window VaR is nearly flat (synthetic, seeded)")
    show(fig, 480)
    """),
    md("""
    **What to see.** The grey line (the last 750 days) barely moves; the blue line widens in the clusters of large
    moves and narrows in the calm. The red crosses are the days the loss was larger than the filtered VaR: their count
    is close to the expected one (printed), and they do not come in runs. Printed too: how far each VaR ranges between
    its lowest and highest value.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. Is the model any good?  *(synthetic, seeded)*

    **Question.** A 99 % VaR should be exceeded about one day in a hundred, and the exceptions should not cluster.
    Do the four methods pass?

    **Setup.** Kupiec's test asks whether the *number* of exceptions fits the level. Christoffersen's test asks whether
    an exception is more likely right after another one. A small p-value rejects the model. Four rolling methods:
    the historical window, a normal with the window's mean and volatility, RiskMetrics EWMA (lambda 0.94) and the
    filtered simulation.
    """),
    code("""
    METHODS = ["historical", "normal", "ewma", "fhs"]
    rows = []
    for m in METHODS:
        v = HIST if m == "historical" else FHS if m == "fhs" else rolling_var(R, m, 0.99, window=WINDOW)
        ex = var_exceptions(R, v).iloc[WINDOW:]
        k, c = kupiec_pof(ex.to_numpy(), 0.99), christoffersen_independence(ex.to_numpy())
        rows.append({"method": m, "exceptions": int(k.exceptions), "expected": 0.01 * k.n, "Kupiec p": k.pvalue, "independence p": c.pvalue})
    BT = pd.DataFrame(rows).set_index("method")
    for m in METHODS:
        print(f"RESULT kupiec_{m} {BT.loc[m, 'Kupiec p']:.3f}")
        print(f"RESULT indep_{m} {BT.loc[m, 'independence p']:.3f}")
        print(f"RESULT exc_{m} {int(BT.loc[m, 'exceptions'])}")
    BT.round(3)
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.14,
                             subplot_titles=("Exceptions against the expected number", "p-values of the two tests"))
    fig.add_bar(x=METHODS, y=BT["exceptions"], marker_color=[GREY, GREY, GREY, BLUE], name="exceptions", row=1, col=1)
    fig.add_hline(y=float(BT["expected"].iloc[0]), line=dict(color=RED, width=2, dash="dash"), row=1, col=1)
    fig.add_bar(x=METHODS, y=BT["Kupiec p"], marker_color=ORANGE, name="Kupiec (count)", row=1, col=2)
    fig.add_bar(x=METHODS, y=BT["independence p"], marker_color=GREEN, name="Christoffersen (clustering)", row=1, col=2)
    fig.add_hline(y=0.05, line=dict(color=RED, width=2, dash="dash"), row=1, col=2)
    fig.update_xaxes(title_text="method", row=1, col=1)
    fig.update_yaxes(title_text="days the loss exceeded the VaR", row=1, col=1)
    fig.update_xaxes(title_text="method", row=1, col=2)
    fig.update_yaxes(title_text="p-value (below the dashed 5 % line = rejected)", row=1, col=2)
    fig.update_layout(title="Backtest of four 99 % VaR methods (synthetic, seeded)", barmode="group")
    show(fig, 480)
    """),
    md("""
    **What to see.** Left: the red dashed line is the expected number of exceptions. Right: the dashed line is the 5 %
    significance level. See the table above for the exact numbers; the point of the picture is which methods fall
    below the line on the count test (too many or too few exceptions) and which fall below it on the clustering test
    (exceptions arrive in runs, because the VaR did not rise when the volatility did).
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. The shape of the tail  *(synthetic, seeded)*

    **Question.** At 99.9 % there are only a handful of observations in a few years. What does the tail look like
    beyond them?

    **Setup.** Peaks over threshold: the losses beyond the 95th percentile are fitted with a generalised Pareto
    (`gpd_fit`, by probability-weighted moments, closed form), and `evt_var` extrapolates the VaR and the ES from it.
    The truth here is known: independent Student-t losses with 3.5 degrees of freedom, whose quantiles come from two
    million draws.
    """),
    code("""
    from commodities_quant.special import norm_ppf

    rng = np.random.default_rng(31)
    DF, SC = 3.5, 0.008
    sample = rng.standard_t(DF, 2500) * SC  # about ten years of daily returns
    truth = np.quantile(np.random.default_rng(32).standard_t(DF, 4_000_000) * SC, [0.95, 0.99, 0.995, 0.999, 0.9995])
    levels = [0.95, 0.99, 0.995, 0.999, 0.9995]
    rows = []
    for lv, tr in zip(levels, truth, strict=True):
        norm = float(-sample.mean() + norm_ppf(lv, np) * sample.std(ddof=1))
        hist = var_es(sample, lv)[0]
        ev = evt_var(sample, lv, 0.90).var if lv > 0.90 else np.nan
        rows.append({"level": lv, "true": tr, "normal": norm, "historical": hist, "EVT": ev})
    TAIL = pd.DataFrame(rows).set_index("level")
    ex = evt_var(sample, 0.999, 0.90)
    print(f"RESULT evt_xi {ex.xi:.2f}")
    print(f"RESULT evt_exceedances {ex.n}")
    for m in ("normal", "historical", "EVT"):
        print(f"RESULT err999_{m} {TAIL.loc[0.999, m] / TAIL.loc[0.999, 'true'] - 1:+.3f}")
    print(f"RESULT err9995_hist {TAIL.loc[0.9995, 'historical'] / TAIL.loc[0.9995, 'true'] - 1:+.3f}")
    print(f"RESULT err9995_evt {TAIL.loc[0.9995, 'EVT'] / TAIL.loc[0.9995, 'true'] - 1:+.3f}")
    (TAIL * 100).round(2)
    """),
    code("""
    # one sample can be lucky: repeat the experiment on 150 independent ten-year samples
    rep_rng = np.random.default_rng(33)
    errs = {"historical": [], "EVT": []}
    for _ in range(150):
        smp = rep_rng.standard_t(DF, 2500) * SC
        errs["historical"].append([var_es(smp, lv)[0] / t - 1 for lv, t in zip(levels[2:], truth[2:], strict=True)])
        errs["EVT"].append([evt_var(smp, lv, 0.90).var / t - 1 for lv, t in zip(levels[2:], truth[2:], strict=True)])
    MED = {k: np.median(np.abs(np.array(v)), axis=0) for k, v in errs.items()}
    for k in MED:
        print(f"RESULT med_err999_{k} {MED[k][1]:.3f}")
        print(f"RESULT med_err9995_{k} {MED[k][2]:.3f}")
    pd.DataFrame(MED, index=["99.5 %", "99.9 %", "99.95 %"]).round(3)
    """),
    code("""
    losses = np.sort(-sample)[::-1]
    u = float(np.quantile(-sample, 0.90))
    xi_, beta_ = gpd_fit(-sample[-sample > u] - u)
    grid = np.linspace(u, losses[0] * 1.8, 200)
    n_u = int((-sample > u).sum())
    surv = n_u / sample.size * (1 + xi_ * (grid - u) / beta_) ** (-1 / xi_)
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.14,
                             subplot_titles=("Losses beyond the 90th percentile", "VaR by level against the truth"))
    top = losses[losses > u]
    fig.add_scatter(x=top * 100, y=np.arange(1, top.size + 1) / sample.size, mode="markers",
                    marker=dict(color=BLUE, size=5, opacity=0.6), name="observed", row=1, col=1)
    fig.add_scatter(x=grid * 100, y=surv, mode="lines", line=dict(color=RED, width=3), name="fitted Pareto", row=1, col=1)
    for col, name, colour in (("true", "truth (4 million draws)", "#191919"), ("normal", "normal", GREY),
                              ("historical", "historical", ORANGE), ("EVT", "extreme value", BLUE)):
        fig.add_scatter(x=[str(lv) for lv in TAIL.index], y=TAIL[col] * 100, mode="lines+markers", name=name,
                        line=dict(color=colour, width=3 if col in {"true", "EVT"} else 2), row=1, col=2)
    fig.update_xaxes(title_text="loss (% of capital)", row=1, col=1)
    fig.update_yaxes(title_text="share of days with a larger loss", type="log", row=1, col=1)
    fig.update_xaxes(title_text="confidence level", row=1, col=2)
    fig.update_yaxes(title_text="VaR (% of capital)", row=1, col=2)
    fig.update_layout(title="Fitting the tail: a Pareto curve through the exceedances, and what it gives at 99.9 % (synthetic, seeded)")
    show(fig, 500)
    """),
    md("""
    **What to see.** Left: the dots are the observed tail (each loss against the share of days that had a larger one)
    and the red curve is the fitted Pareto through them, going beyond the largest observation. Right: at 95 % and 99 %
    all four methods are near the truth; further out the normal (grey) is far too low (printed: more than 40 % short
    at 99.9 %). For this one sample the historical VaR happens to land close at 99.9 %, so the table above before the
    figure proves little. The cell before the figure repeats the experiment on 150 independent samples: the median
    error of the extreme value VaR is smaller than the historical one at 99.9 % and at 99.95 %, by a modest amount (a few
    points of error). The data are independent draws; with volatility clusters use the filtered simulation of
    section 1 first, then this.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. Stress scenarios  *(synthetic, seeded)*

    **Question.** What does the book lose in a repeat of an episode that is not in the last two years of data?

    **Setup.** The module knows the *dates* of a few episodes (`STRESS_WINDOWS`: the autumn of 2008, spring 2020,
    the 2012 drought) but not their numbers: the P&L comes from the return history you give it, so the answer is
    only as good as your data. A window the data does not cover gives NaN and a note, never a guess. Here a generated
    history has a planted fall in the autumn of 2008. `shock_stress` is the hypothetical version: a shock per root.
    """),
    code("""
    from commodities_quant.risk_models import STRESS_WINDOWS

    days08 = pd.bdate_range("2007-01-01", "2010-12-31")
    rng = np.random.default_rng(8)
    names = ["CL", "ZS", "GC", "ZC"]
    hist = pd.DataFrame(rng.normal(0.0002, 0.011, (len(days08), 4)), index=days08, columns=names)
    s, e = STRESS_WINDOWS["lehman_2008"]
    n_win = len(hist.loc[s:e])
    hist.loc[s:e, "CL"] += rng.normal(-0.0095, 0.012, n_win)  # oil falls hard in the autumn
    hist.loc[s:e, "ZC"] += rng.normal(-0.004, 0.006, n_win)
    hist.loc[s:e, "GC"] += rng.normal(0.0008, 0.006, n_win)
    EXPO = pd.Series({"CL": 4_000_000.0, "ZS": 2_000_000.0, "GC": -1_000_000.0, "ZC": 1_500_000.0})
    WIN = window_stress(hist, EXPO, s, e)
    SHOCK = shock_stress(EXPO, {"CL": -0.40, "ZS": -0.15, "GC": 0.10, "ZC": -0.20})
    COVID = window_stress(hist, EXPO, *STRESS_WINDOWS["covid_2020"])
    print(f"RESULT window_pnl {WIN.pnl:,.0f}")
    print(f"RESULT window_worst_day {WIN.worst_day_pnl:,.0f}")
    print(f"RESULT shock_pnl {SHOCK.pnl:,.0f}")
    print(f"RESULT covid_covered_days {COVID.covered_days}")
    print(f"RESULT covid_is_nan {np.isnan(COVID.pnl)}")
    print(COVID.note)
    """),
    code("""
    fig = go.Figure()
    fig.add_bar(x=list(EXPO.index), y=WIN.by_asset.to_numpy() / 1e3, name="the 2008 window of this history", marker_color=BLUE)
    fig.add_bar(x=list(EXPO.index), y=SHOCK.by_asset.to_numpy() / 1e3, name="hypothetical shock", marker_color=ORANGE)
    fig.update_xaxes(title_text="root")
    fig.update_yaxes(title_text="stress P&L (thousands of dollars)")
    fig.update_layout(barmode="group", title="Stress P&L by root: a historical window and a hypothetical shock on the same book (synthetic, seeded)")
    show(fig, 440)
    """),
    md("""
    **What to see.** The same four positions lose most in oil in both scenarios (the book is long oil), and the short
    gold position gains when gold rises, so it offsets part of the loss. The totals and the worst single day of the
    window are printed. The 2020 window is not in this history: the result is NaN with a note saying so.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. Where the risk comes from  *(synthetic, seeded)*

    **Question.** Weights say where the money is; where is the risk?

    **Setup.** `risk_contributions` is the Euler decomposition of the book's volatility: each position's weight times
    its marginal contribution, so the parts add up to the total. `factor_attribution` regresses the book's return on
    factor returns and reports how much of the variance each factor explains and how much is left over. The factors
    here are three sector indices that are not made of the book's own contracts. `sector_factors` builds equal-weight
    sector returns from the assets themselves; those explain the book almost by construction (the second R squared printed),
    so use them only to group risk, not to claim an explanation.
    """),
    code("""
    rng = np.random.default_rng(5)
    nd = 1500
    idx = pd.bdate_range("2016-01-04", periods=nd)
    f_energy, f_grains, f_metals = (rng.normal(0, v, nd) for v in (0.014, 0.009, 0.007))
    book_assets = pd.DataFrame({
        "CL": 1.1 * f_energy + rng.normal(0, 0.007, nd), "HO": 0.95 * f_energy + rng.normal(0, 0.007, nd),
        "ZS": 1.0 * f_grains + rng.normal(0, 0.005, nd), "ZC": 0.9 * f_grains + rng.normal(0, 0.005, nd),
        "GC": 0.8 * f_metals + rng.normal(0, 0.004, nd),
    }, index=idx)
    W = pd.Series({"CL": 0.30, "HO": 0.20, "ZS": 0.20, "ZC": 0.15, "GC": 0.15})
    SECT = {"CL": "energy", "HO": "energy", "ZS": "grains", "ZC": "grains", "GC": "metals"}
    cov = book_assets.cov().to_numpy()
    RC = risk_contributions(cov, W.to_numpy())
    EXTERNAL = pd.DataFrame({"energy index": f_energy, "grain index": f_grains, "metals index": f_metals}, index=idx)
    FA = factor_attribution(book_assets, W, EXTERNAL)
    print(f"RESULT rc_sum_error {abs(RC.contribution.sum() - RC.volatility):.2e}")
    print(f"RESULT energy_weight {W[['CL', 'HO']].sum():.2f}")
    print(f"RESULT energy_risk_share {RC.share[:2].sum():.2f}")
    print(f"RESULT factor_r2 {FA.r2:.2f}")
    IN_SAMPLE = factor_attribution(book_assets, W, sector_factors(book_assets, SECT))
    print(f"RESULT factor_r2_insample {IN_SAMPLE.r2:.2f}")
    print(f"RESULT factor_shares_add {FA.shares.sum() + FA.idiosyncratic:.6f}")
    pd.DataFrame({"weight": W, "risk share": RC.share}).round(3)
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.14,
                             subplot_titles=("Weight against share of the risk", "Variance by factor"))
    fig.add_bar(x=list(W.index), y=W.to_numpy() * 100, name="share of capital", marker_color=GREY, row=1, col=1)
    fig.add_bar(x=list(W.index), y=RC.share * 100, name="share of the volatility", marker_color=BLUE, row=1, col=1)
    parts = {**{f"{k}": float(v) * 100 for k, v in FA.shares.items()}, "idiosyncratic": FA.idiosyncratic * 100}
    fig.add_bar(x=list(parts), y=list(parts.values()), marker_color=[ORANGE, GREEN, "#6a4ce2", GREY], showlegend=False,
                text=[f"{v:.0f} %" for v in parts.values()], textposition="outside", row=1, col=2)
    fig.update_xaxes(title_text="position", row=1, col=1)
    fig.update_yaxes(title_text="share (%)", row=1, col=1)
    fig.update_xaxes(title_text="source of the variance", row=1, col=2)
    fig.update_yaxes(title_text="share of the portfolio variance (%)", row=1, col=2)
    fig.update_layout(title="Risk is not the same as capital: energy is half the money and most of the risk (synthetic, seeded)",
                      barmode="group")
    show(fig, 480)
    """),
    md("""
    **What to see.** Left: the grey bars are the share of capital, the blue bars the share of the volatility: the
    energy contracts carry more of the risk than of the money (together 50 % of the capital and about 80 % of the
    volatility, printed), gold and the grains carry less. Right: the variance of the whole book split by sector index
    and the unexplained rest; the parts add up to 100 % (printed).
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. On the shipped histories  *(seed data)*

    **Question.** What do these methods say about a real series, the shipped front-month soybean history?

    **Setup.** `services.tail_risk_run` takes roots and weights, builds the weighted return from the stored front
    continuous series and runs the methods. The command is `commodities-quant tail-risk ZS ZM --weights ZS=0.6,ZM=0.4`
    and the route is `POST /v1/risk/tail`. Only soybeans are used here: the shipped roots share few common return
    dates (a handful for oil with soybeans), and the models need hundreds. With about 390 returns the backtest has
    only about a hundred test days, so its p-values are weak.
    """),
    code("""
    from commodities_quant import services
    from commodities_quant.config import load_settings

    settings = load_settings()
    SEED_ROOTS = ["ZS"]
    with captured_logs() as log:
        RUN = services.tail_risk_run(settings, SEED_ROOTS, level=0.99, window=1000, sims=5000)
    SEEDBT = pd.DataFrame(RUN.backtests).T
    print(f"RESULT seed_backtests {len(SEEDBT)}")
    SEEDTAIL = pd.DataFrame([{"method": r.method, "VaR": r.var, "ES": r.es, "n": r.n, "note": r.note} for r in RUN.results]).set_index("method")
    print(f"{len(RUN.weights)} roots, {RUN.n_returns} common return dates, as of {RUN.as_of.date()}")
    print(f"RESULT seed_returns {RUN.n_returns}")
    print(f"RESULT seed_methods {len(SEEDTAIL)}")
    print(f"RESULT seed_normal_var {SEEDTAIL.loc['normal', 'VaR']:.4f}")
    display(SEEDTAIL.round(4))
    SEEDBT.round(3)
    """),
    code("""
    ok = SEEDTAIL[SEEDTAIL["VaR"].notna()]
    fig = go.Figure()
    fig.add_bar(x=list(ok.index), y=ok["VaR"] * 100, name="VaR", marker_color=BLUE, text=[f"{v:.2f}" for v in ok["VaR"] * 100], textposition="outside")
    fig.add_bar(x=list(ok.index), y=ok["ES"] * 100, name="ES", marker_color=ORANGE)
    fig.update_xaxes(title_text="method")
    fig.update_yaxes(title_text="one-day loss at 99 % (% of capital)")
    fig.update_layout(barmode="group", title="Soybeans: tail-risk methods on the shipped history (seed data)")
    show(fig, 440)
    """),
    md("""
    **What to see.** The four methods on the same series. The estimates with a year or two of data differ between
    methods, which is the reason to read them with the backtest (second table: exceptions and the two p-values of the
    methods that have a rolling form) and with a longer history of your own. This is a smoke test of the plumbing on real
    data, not a result.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 7. Fat tails inside the model, and a covariance for tomorrow  *(synthetic, seeded)*

    **Question.** The filtered simulation takes its tail from past residuals. Can the model state the tail itself? And
    what is tomorrow's covariance when each market has its own volatility cycle?

    **Setup.** `garch_fit(r, dist="t")` fits Student-t shocks (scaled to unit variance) and their degrees of freedom `nu`;
    `garch_t_var` turns the fit into a VaR and an ES, here through `rolling_var(R, "garch_t")`. The returns of section 1
    were generated with `nu` = 5, so the answer is known. `ccc_covariance` fits one GARCH per market and joins the
    volatility forecasts with the correlation of the residuals (constant conditional correlation). On the command line:
    `commodities-quant tail-risk ZS --dist t`.
    """),
    code("""
    from commodities_quant.risk_models import ccc_covariance
    from commodities_quant.special import norm_cdf, student_t_sf

    fit_t = garch_fit(R.to_numpy(), dist="t")
    print(f"RESULT t_nu {fit_t.nu:.2f}")
    print(f"RESULT t_loglik_gain {fit_t.loglik - fit.loglik:.1f}")
    GT = rolling_var(R, "garch_t", 0.99, window=WINDOW, refit=63)
    k_t = kupiec_pof(var_exceptions(R, GT).iloc[WINDOW:].to_numpy(), 0.99)
    print(f"RESULT exc_garch_t {k_t.exceptions}")
    print(f"RESULT kupiec_garch_t {k_t.pvalue:.3f}")
    reactive = garch_fit(sim_returns(4000, 3, 5.0, 1e-5, 0.60, 0.30), dist="t")
    print(f"RESULT reactive_alpha {reactive.alpha:.2f}")  # planted: 0.60; the search used to stop near 0.41
    """),
    code("""
    z = np.sort(-fit_t.resid)[::-1]
    z = z[z > 1.0]
    grid = np.linspace(1.0, z[0] * 1.05, 150)
    unit = np.sqrt((fit_t.nu - 2) / fit_t.nu)
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.14,
                             subplot_titles=("Standardised losses beyond one sigma", "99 % VaR: exceptions"))
    fig.add_scatter(x=z, y=np.arange(1, z.size + 1) / N, mode="markers", marker=dict(color=BLUE, size=5, opacity=0.6),
                    name="observed", row=1, col=1)
    fig.add_scatter(x=grid, y=norm_cdf(-grid, np), mode="lines", line=dict(color=GREY, width=3), name="normal", row=1, col=1)
    fig.add_scatter(x=grid, y=[student_t_sf(g / unit, fit_t.nu) for g in grid], mode="lines", line=dict(color=RED, width=3),
                    name="fitted t", row=1, col=1)
    counts = {"normal": BT.loc["normal", "exceptions"], "ewma": BT.loc["ewma", "exceptions"],
              "fhs": BT.loc["fhs", "exceptions"], "garch_t": k_t.exceptions}
    fig.add_bar(x=list(counts), y=list(counts.values()), marker_color=[GREY, GREY, BLUE, RED], showlegend=False,
                text=list(counts.values()), textposition="outside", row=1, col=2)
    fig.add_hline(y=float(BT["expected"].iloc[0]), line=dict(color="#191919", width=2, dash="dash"), row=1, col=2)
    fig.update_xaxes(title_text="loss in units of that day's volatility", row=1, col=1)
    fig.update_yaxes(title_text="share of days with a larger loss", type="log", range=[-4.3, -0.6],
                     tickvals=[0.1, 0.01, 0.001, 0.0001], ticktext=["10 %", "1 %", "0.1 %", "0.01 %"], row=1, col=1)
    fig.update_xaxes(title_text="method", row=1, col=2)
    fig.update_yaxes(title_text="days the loss exceeded the VaR (dashed: expected)", row=1, col=2)
    fig.update_layout(title="The fitted t follows the tail that the normal misses (synthetic, seeded)")
    show(fig, 480)
    """),
    code("""
    # three markets, each with its own volatility cycle; the shocks have constant correlations
    rng = np.random.default_rng(71)
    CORR = np.array([[1.0, 0.7, 0.2], [0.7, 1.0, 0.1], [0.2, 0.1, 1.0]])
    shocks = rng.standard_normal((2000, 3)) @ np.linalg.cholesky(CORR).T
    paths, s2 = np.empty((2000, 3)), np.full(3, 1e-4)
    for t in range(2000):
        paths[t] = np.sqrt(s2) * shocks[t]
        s2 = 3e-6 + 0.10 * paths[t] ** 2 + 0.87 * s2
    MKT = pd.DataFrame(paths, columns=["CL", "HO", "ZS"], index=pd.bdate_range("2016-01-04", periods=2000))
    day = MKT["CL"].iloc[1000:].abs().idxmax()  # the evening of the largest oil move
    known = MKT.loc[:day]
    CCC, SAMPLE = ccc_covariance(known), known.cov()
    VOLS = pd.DataFrame({"sample": np.sqrt(np.diag(SAMPLE)), "next day": np.sqrt(np.diag(CCC))}, index=MKT.columns)
    d = VOLS["next day"].to_numpy()
    print(f"RESULT ccc_vol_ratio_CL {VOLS.loc['CL', 'next day'] / VOLS.loc['CL', 'sample']:.2f}")
    print(f"RESULT ccc_corr_error {np.abs(CCC.to_numpy() / np.outer(d, d) - CORR).max():.3f}")
    print(f"RESULT ccc_min_eigenvalue {np.linalg.eigvalsh(CCC.to_numpy()).min():.2e}")
    fig = go.Figure()
    fig.add_bar(x=list(VOLS.index), y=VOLS["sample"] * 100, name="sample covariance (all days so far)", marker_color=GREY)
    fig.add_bar(x=list(VOLS.index), y=VOLS["next day"] * 100, name="ccc_covariance (next day)", marker_color=BLUE)
    fig.update_xaxes(title_text="market")
    fig.update_yaxes(title_text="daily volatility (%)")
    fig.update_layout(barmode="group", title="After the largest oil move, tomorrow's covariance is not the average one (synthetic, seeded)")
    show(fig, 440)
    """),
    md("""
    **What to see.** First figure, left: beyond two sigma the observed losses (dots) leave the normal curve and stay close to
    the fitted t; the printed `nu` is near the planted 5. Right: the methods with a normal quantile (grey) are exceeded too
    often, while the parametric t passes the count test (printed p-value), like the filtered simulation. Second figure: on
    the evening of the largest oil move the next-day volatility of oil is about twice its long average (printed), and each
    other market moves by its own amount. The correlations stay near the planted ones (printed): this model lets
    volatilities move and holds correlations constant, so it does not show correlations rising in a crisis.
    """),
]

if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "15_risk_models.ipynb")

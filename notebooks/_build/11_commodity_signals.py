"""Generator of notebooks/11_commodity_signals.ipynb: commodity-specific factors, trend ensemble, regimes, ML, exogenous.

Run from the repo root::

    make nb-11
    uv run --group notebooks --all-extras python notebooks/_build/11_commodity_signals.py [--no-exec]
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
BLUE, ORANGE, GREEN, GREY = COLORS[0], COLORS[1], COLORS[2], "#8a8f98"
pio.templates["cq"].layout.legend.update(y=-0.25, yanchor="top")
pio.templates["cq"].layout.margin.b = 100
'''

CELLS = [
    md("""
    # Commodity-specific signals

    Price momentum is one factor among several. This notebook walks through the rest of the toolkit that the commodity
    literature uses, all offline and all point in time (a number is used only from the day it could have been known):

    | # | Section | Module |
    |---|---|---|
    | 1 | Curve shape: slope, curvature, whole-curve carry, basis-momentum | `signals.curve` |
    | 2 | Skewness and idiosyncratic volatility | `signals.factors` |
    | 3 | A Carver-style trend ensemble | `signals.trend` |
    | 4 | Regimes: a hidden Markov model and CUSUM | `regime` |
    | 5 | A ridge-regression signal with purged walk-forward | `ml` |
    | 6 | Exogenous data: COT, fundamentals, weather, and the release-date rule | `exogenous` |
    | 7 | The new signals through the backtest service | `services.backtest_run` |

    Titles say what the data is: **synthetic, seeded** (generated here, reproducible, planted effects, no trading
    claim) or **seed data** (the curves shipped in `data/`, one to two years).
    """),
    code(SETUP_CELL),
    code(HELPERS),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. Curve shape  *(seed data)*

    **Question.** The front-to-second roll yield is the classic carry. What do the *rest* of the curve and its
    *change* say?

    **Setup.** `curve_factors` returns, per date: the **slope** (annualised roll yield between the first two
    contracts), the **curvature** (`y(1,2) - y(2,3)`, positive when the curve is steeper at the front) and the
    **whole-curve carry** (the mean roll yield over consecutive pairs, up to four contracts). A missing contract gives
    NaN for the factors that need it, never a substitute.
    """),
    code("""
    from commodities_quant import services
    from commodities_quant.config import load_settings
    from commodities_quant.continuous import continuous_series
    from commodities_quant.signals import curve_factors
    from commodities_quant.storage import load_history

    settings = load_settings()
    ROOTS = ["ZS", "CL", "HO"]
    HIST = {r: load_history(settings.history_path(r)) for r in ROOTS}
    FACTORS = {r: curve_factors(HIST[r], settings.spec(r), n=4).set_index("base_date") for r in ROOTS}
    pd.DataFrame({r: f.describe().loc[["count", "mean", "min", "max"]].stack() for r, f in FACTORS.items()}).round(3)
    """),
    code("""
    fig = psub.make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                             subplot_titles=("Slope y(1,2)", "Curvature y(1,2) - y(2,3)", "Whole-curve carry"))
    for i, col in enumerate(("slope", "curvature", "carry_curve"), start=1):
        for j, r in enumerate(ROOTS):
            s = FACTORS[r][col].dropna()
            fig.add_scatter(x=s.index, y=s.to_numpy(), name=f"{r} ({len(s)} days)", mode="lines" if len(s) > 100 else "lines+markers",
                            line=dict(color=COLORS[j], width=1.5), showlegend=(i == 1), legendgroup=r, row=i, col=1)
        fig.add_hline(y=0, line=dict(color="#191919", width=1, dash="dot"), row=i, col=1)
        fig.update_yaxes(title_text="annualised", row=i, col=1)
    fig.update_xaxes(title_text="Date", row=3, col=1)
    fig.update_layout(title="Three curve factors per root: slope, curvature and whole-curve carry (seed data)")
    show(fig, 760)
    """),
    md("""
    **What to see.** The three factors do not move together: a curve can be in backwardation at the front and
    contango further out, which is exactly what the slope alone hides. Only soybeans have a long run of days with four
    priced contracts in the seed; crude and heating oil have about twenty, drawn as markers.

    ### Basis-momentum

    Boons and Prado (2019): the trailing return of the first nearby contract *minus* that of the second. It is
    price-only (two continuous series) and tends to carry information the single-contract momentum does not.
    """),
    code("""
    from commodities_quant.panel import asset_panel
    from commodities_quant.signals import basis_momentum, momentum

    BM_ROOTS = ["ZS", "ZM", "ZL", "CL", "HO", "RB"]
    front, second = {}, {}
    for r in BM_ROOTS:
        h = load_history(settings.history_path(r))
        front[r] = continuous_series(h, settings.spec(r), depth=1)
        second[r] = continuous_series(h, settings.spec(r), depth=2)
    P1, P2 = asset_panel(front), asset_panel(second)
    BM = basis_momentum(P1, P2, lookback=63, skip=0)
    MOM = momentum(P1, 63, 0)
    both = pd.concat({"basis-momentum": BM.stack(), "momentum": MOM.stack()}, axis=1).dropna()
    print(f"{len(both)} (date, root) pairs; correlation of basis-momentum and momentum: {both.corr().iloc[0, 1]:.2f}")
    """),
    code("""
    fig = psub.make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                             subplot_titles=("63-row return of the first and of the second nearby (ZS)", "Basis-momentum = first minus second"))
    fig.add_scatter(x=MOM.index, y=MOM["ZS"].to_numpy(), name="first nearby", mode="lines", line=dict(color=BLUE, width=1.6), row=1, col=1)
    mom2 = momentum(P2, 63, 0)
    fig.add_scatter(x=mom2.index, y=mom2["ZS"].to_numpy(), name="second nearby", mode="lines", line=dict(color=ORANGE, width=1.6), row=1, col=1)
    fig.add_bar(x=BM.index, y=BM["ZS"].to_numpy(), name="basis-momentum", marker_color=[GREEN if v >= 0 else "#ec4647" for v in BM["ZS"].fillna(0)], row=2, col=1)
    fig.update_yaxes(title_text="trailing return", row=1, col=1)
    fig.update_yaxes(title_text="difference", row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_layout(title="Soybeans: the first and second nearby move together; basis-momentum is the small gap between them (seed data)")
    show(fig, 620)
    """),
    md("""
    **What to see.** The two trailing returns share a trend but differ in size, and the gap (green when the first
    contract outran the second) changes sign over the year. Where the two series differ, a roll is not free: the same
    asset has two different trailing returns. Only soybeans have a long enough second-nearby series in the seed to draw.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. Skewness and idiosyncratic volatility  *(synthetic, seeded)*

    **Question.** Do crash-prone and market-unrelated assets stand out?

    **Setup.** Six assets share one market factor. One (`CRASH`) has a 2 % daily chance of an 8 % loss; one (`NOISY`)
    has a large idiosyncratic noise. The scores are **negated** so that high = long: `skewness` is minus the trailing
    skewness (negative skew earns a premium for crash risk) and `idio_vol` is minus the residual volatility.
    """),
    code("""
    from commodities_quant.signals import idio_vol, skewness

    def factor_world(seed=0, n=1500):
        rng = np.random.default_rng(seed)
        days = pd.bdate_range("2015-01-05", periods=n)
        common = rng.normal(0, 0.01, n)
        ret = {f"A{i}": common + rng.normal(0, 0.005, n) for i in range(4)}
        ret["NOISY"] = common + rng.normal(0, 0.02, n)
        crash = rng.normal(0.0004, 0.006, n)
        crash[rng.random(n) < 0.02] -= 0.08
        ret["CRASH"] = crash
        return asset_panel({k: pd.DataFrame({"base_date": days, "ret": v}) for k, v in ret.items()})

    FW = factor_world()
    SK, IV = skewness(FW, 500), idio_vol(FW, 500)
    pd.DataFrame({"skewness score": SK.iloc[-1], "idio_vol score": IV.iloc[-1]}).round(3)
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.1, column_widths=[0.6, 0.4],
                             subplot_titles=("Skewness score through time", "Idiosyncratic-volatility score, last day"))
    for c, color in (("CRASH", ORANGE), ("NOISY", GREY)):
        fig.add_scatter(x=SK.index, y=SK[c].to_numpy(), name=c, mode="lines", line=dict(color=color, width=1.6), row=1, col=1)
    fig.add_scatter(x=SK.index, y=SK[["A0", "A1", "A2", "A3"]].mean(axis=1).to_numpy(), name="market assets (mean)",
                    mode="lines", line=dict(color=BLUE, width=1.6), row=1, col=1)
    last = IV.iloc[-1].sort_values()
    fig.add_bar(x=last.to_numpy(), y=list(last.index), orientation="h", showlegend=False,
                marker_color=[ORANGE if c == "NOISY" else BLUE for c in last.index], row=1, col=2)
    fig.update_xaxes(title_text="Date", col=1)
    fig.update_xaxes(title_text="- residual volatility (daily)", col=2)
    fig.update_yaxes(title_text="- trailing skewness (500 rows)", col=1)
    fig.update_layout(title="The crash-prone asset scores high on skewness; the noisy one low on idiosyncratic volatility (synthetic, seeded)")
    show(fig, 480)
    """),
    md("""
    **What to see.** `CRASH` sits far above every other asset on the skewness score for the whole sample (its crashes
    keep recurring inside any 500-row window); the market assets and `NOISY` hover near zero. `NOISY` is the lowest
    idiosyncratic-volatility score by a wide margin, `CRASH` the second lowest because its own shocks are not market
    shocks either. Neither is a trading rule
    until it is validated; notebook 10 is the place for that.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. A Carver-style trend ensemble  *(synthetic, seeded)*

    **Question.** One momentum window is a bet on one speed. What do four speeds, scaled and combined, buy?

    **Method.** Each rule is `(EWMA_fast - EWMA_slow) / sigma` for the speeds (8, 32), (16, 64), (32, 128), (64, 256).
    Each is scaled to a mean absolute forecast of 10 using only data up to that date, capped at 20, and the average is
    multiplied by the **forecast-diversification multiplier**: imperfectly correlated forecasts average to something
    smaller than each part, and `1 / sqrt(w' H w)` (capped at 2.5) restores the scale.
    """),
    code("""
    from commodities_quant.backtest import backtest
    from commodities_quant.performance import performance
    from commodities_quant.signals import trend_ensemble, ts_sign, vol_target

    def drift_world(trend, seed=0, n_assets=6, n=2500):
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

    WORLDS = {"trend world": drift_world(0.10, seed=1), "noise world": drift_world(0.0, seed=1)}
    TREND = {k: trend_ensemble(p) for k, p in WORLDS.items()}

    def equity(panel, forecast):
        pos = vol_target(forecast / 10.0, panel, target=0.10, window=60)
        res = backtest(pos, panel, dict.fromkeys(panel.pnl.columns, 2e-4))
        return res, performance(res)

    RUNS = {}
    for k, p in WORLDS.items():
        RUNS[(k, "ensemble")] = equity(p, TREND[k].forecast)
        for name, rule in TREND[k].rules.items():
            RUNS[(k, name)] = equity(p, rule)
    pd.DataFrame({k: {"Sharpe": s.sharpe, "annual return": s.ann_return} for k, (_, s) in RUNS.items()}).T.round(2)
    """),
    code("""
    tw = WORLDS["trend world"]
    asset = "A0"
    fc = TREND["trend world"]
    fig = psub.make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.4, 0.3, 0.3],
                             subplot_titles=(f"Price of {asset} (cumulative return)", "Forecast of each rule and the ensemble", "Forecast-diversification multiplier"))
    fig.add_scatter(x=tw.pnl.index, y=tw.pnl[asset].cumsum().to_numpy(), name="price", mode="lines", line=dict(color="#191919", width=1.2), row=1, col=1)
    for j, (name, rule) in enumerate(fc.rules.items()):
        fig.add_scatter(x=rule.index, y=rule[asset].to_numpy(), name=name, mode="lines", line=dict(color=COLORS[j], width=0.9), opacity=0.55, row=2, col=1)
    fig.add_scatter(x=fc.forecast.index, y=fc.forecast[asset].to_numpy(), name="ensemble", mode="lines", line=dict(color="#191919", width=2), row=2, col=1)
    fig.add_scatter(x=fc.fdm.index, y=fc.fdm.to_numpy(), name="FDM", mode="lines", line=dict(color=ORANGE, width=2), showlegend=False, row=3, col=1)
    fig.update_yaxes(title_text="log-return sum", row=1, col=1)
    fig.update_yaxes(title_text="forecast (cap 20)", row=2, col=1)
    fig.update_yaxes(title_text="multiplier", row=3, col=1)
    fig.update_xaxes(title_text="Date", row=3, col=1)
    fig.update_layout(title="A trending asset: four rules, their capped average and the diversification multiplier (synthetic, seeded)")
    show(fig, 820)
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.08, subplot_titles=("Trend world", "Noise world"))
    for col, k in ((1, "trend world"), (2, "noise world")):
        for j, name in enumerate(["ewmac_8_32", "ewmac_16_64", "ewmac_32_128", "ewmac_64_256"]):
            r, s = RUNS[(k, name)]
            fig.add_scatter(x=r.frame.index, y=r.frame["net"].cumsum().to_numpy(), name=name, mode="lines",
                            line=dict(color=COLORS[j], width=1), opacity=0.6, legendgroup=name, showlegend=(col == 1), row=1, col=col)
        r, s = RUNS[(k, "ensemble")]
        fig.add_scatter(x=r.frame.index, y=r.frame["net"].cumsum().to_numpy(), name="ensemble", mode="lines",
                        line=dict(color="#191919", width=2.4), legendgroup="ens", showlegend=(col == 1), row=1, col=col)
    sr = {k: RUNS[(k, "ensemble")][1].sharpe for k in WORLDS}
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Cumulative net return (sum of daily)", col=1)
    fig.update_layout(title=f"Ensemble Sharpe {sr['trend world']:.2f} in the trend world and {sr['noise world']:.2f} in noise (synthetic, seeded)")
    show(fig, 520)
    """),
    md("""
    **What to see.** In the trending world the ensemble's Sharpe is at the level of the best single speed (the four
    speeds range from 1.3 to 1.5 here) without having to pick one in advance; in the noise world every speed and the
    ensemble wander around zero, which is what an honest trend rule should do. The multiplier stays between 1 and 2.5
    and settles as the correlation estimate matures.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. Regimes  *(synthetic, seeded)*

    **Question.** Is the market calm or stressed right now, using only what is known today?

    **Hidden Markov model.** Two Gaussian states (calm, stressed) fitted by EM on the first 3 500 rows, then every row
    filtered **forward**: the probability on day *t* uses data up to *t*. Rows inside the fit window are flagged
    `in_sample`.

    **CUSUM.** A two-sided cumulative sum of returns standardised with the mean and deviation of the rows *before*
    each one; it flags a level shift and restarts.
    """),
    code("""
    from commodities_quant.regime import cusum, hmm_filter

    def two_state(n=5000, seed=0):
        rng = np.random.default_rng(seed)
        stay, means, sigmas = (0.98, 0.95), (0.0005, -0.001), (0.005, 0.02)
        state = np.zeros(n, dtype=int)
        for t in range(1, n):
            state[t] = state[t - 1] if rng.random() < stay[state[t - 1]] else 1 - state[t - 1]
        x = np.array(means)[state] + np.array(sigmas)[state] * rng.standard_normal(n)
        return pd.Series(x, index=pd.bdate_range("2005-01-03", periods=n)), state

    X, STATE = two_state()
    HMM = hmm_filter(X, n_states=2, fit_rows=3500)
    ACC = float((HMM.prob.iloc[3500:].to_numpy().argmax(axis=1) == STATE[3500:]).mean())
    print(f"out-of-sample rows where the filtered state is the true one: {ACC:.1%}")
    pd.DataFrame({"mean": HMM.means, "sigma": HMM.sigmas, "stay probability": np.diag(HMM.trans)}, index=["calm", "stressed"]).round(4)
    """),
    code("""
    sel = slice(3300, 4300)
    fig = psub.make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.5, 0.5],
                             subplot_titles=("Daily returns", "Filtered probability of the stressed state"))
    fig.add_scatter(x=X.index[sel], y=X.iloc[sel].to_numpy(), mode="lines", line=dict(color="#191919", width=0.8), showlegend=False, row=1, col=1)
    fig.add_scatter(x=X.index[sel], y=HMM.prob[1].iloc[sel].to_numpy(), name="P(stressed), filtered", mode="lines", line=dict(color=ORANGE, width=2), fill="tozeroy", row=2, col=1)
    fig.add_scatter(x=X.index[sel], y=STATE[sel], name="true state", mode="lines", line=dict(color=BLUE, width=1.2, shape="hv"), row=2, col=1)
    fig.add_vline(x=X.index[3500], line=dict(color=GREY, dash="dash", width=1.5), annotation_text="end of the fit window", annotation_position="top left", row=1, col=1)
    fig.add_vline(x=X.index[3500], line=dict(color=GREY, dash="dash", width=1.5), row=2, col=1)
    fig.update_yaxes(title_text="return", row=1, col=1)
    fig.update_yaxes(title_text="probability", row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_layout(title=f"A filtered two-state HMM finds the stressed spells without looking ahead: {ACC:.0%} right out of sample (synthetic, seeded)")
    show(fig, 600)
    """),
    code("""
    rng = np.random.default_rng(3)
    shift = pd.Series(rng.normal(0, 0.01, 900), index=pd.bdate_range("2018-01-01", periods=900))
    shift.iloc[550:] += 0.02
    cu = cusum(shift, k=0.5, h=5.0)
    alarms = cu.index[cu["signal"] != 0]
    first_after = alarms[alarms >= shift.index[550]][0]
    DELAY = int(shift.index.get_loc(first_after)) - 550
    EARLY = int((alarms < shift.index[550]).sum())
    print(f"level shift at {shift.index[550].date()}; first alarm {first_after.date()} ({DELAY} rows later); alarms before the shift: {EARLY}")

    fig = psub.make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, subplot_titles=("Returns with a level shift", "CUSUM statistics and alarms"))
    fig.add_scatter(x=shift.index, y=shift.to_numpy(), mode="lines", line=dict(color="#191919", width=0.8), showlegend=False, row=1, col=1)
    fig.add_vline(x=shift.index[550], line=dict(color=GREY, dash="dash", width=1.5))
    fig.add_scatter(x=cu.index, y=cu["s_pos"].to_numpy(), name="upward sum", mode="lines", line=dict(color=GREEN, width=1.5), row=2, col=1)
    fig.add_scatter(x=cu.index, y=cu["s_neg"].to_numpy(), name="downward sum", mode="lines", line=dict(color=BLUE, width=1.5), row=2, col=1)
    fig.add_scatter(x=alarms, y=np.zeros(len(alarms)), name="alarm", mode="markers", marker=dict(color=ORANGE, size=11, symbol="diamond"), row=2, col=1)
    fig.update_yaxes(title_text="return", row=1, col=1)
    fig.update_yaxes(title_text="sum (sigmas)", row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_layout(title=f"CUSUM flags a two-sigma level shift {DELAY} rows after it starts, with {EARLY} false alarms before (synthetic, seeded)")
    show(fig, 600)
    """),
    md("""
    **What to see.** The orange filtered probability jumps into the stressed spells a few days after they start (a
    filter cannot know sooner) and decays after they end; the dashed line marks where the fit stopped, so the right
    side is honest out-of-sample behaviour. CUSUM is the cheaper cousin: no model, one threshold, a detection delay of
    a few days for a two-sigma shift.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. A ridge-regression signal  *(synthetic, seeded)*

    **Question.** Can a linear model of trailing returns predict the next week, *out of sample*?

    **Method.** Features: trailing returns over 21, 63, 126 and 252 rows, divided by `sigma * sqrt(lookback)`. Label:
    the next 5 rows' return over the same `sigma`. One ridge model is fitted on all assets and the previous 756 rows,
    the last 5 of them **purged** (their labels reach into the test window), predicts the next 63 rows, then is
    refitted. The report is out-of-sample only.
    """),
    code("""
    from commodities_quant.ml import ridge_signal

    # A stronger drift than section 3: a daily linear signal needs a clear effect to show up out of sample.
    ML_WORLDS = {"trend world": drift_world(0.15, seed=0), "noise world": drift_world(0.0, seed=0)}
    ML = {k: ridge_signal(p, horizon=5, train_rows=756, step=63) for k, p in ML_WORLDS.items()}
    pd.DataFrame({k: {"IC": r.ic, "rank IC": r.rank_ic, "hit rate": r.hit_rate, "R2 vs zero": r.r2_oos, "scored pairs": r.n_obs}
                  for k, r in ML.items()}).round(3)
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.1, column_widths=[0.5, 0.5],
                             subplot_titles=("Realised label by prediction decile", "Ridge coefficients at each refit (trend world)"))
    for k, color in (("trend world", BLUE), ("noise world", GREY)):
        r = ML[k]
        panel = ML_WORLDS[k]
        sigma = panel.pnl.rolling(60).std()
        label = panel.pnl.fillna(0).rolling(5).sum().shift(-5) / sigma
        d = pd.DataFrame({"pred": r.pred.stack(), "label": label.stack()}).dropna()
        d["bin"] = pd.qcut(d["pred"], 10, labels=False)
        g = d.groupby("bin")["label"].agg(["mean", "sem"])
        fig.add_bar(x=list(range(1, 11)), y=g["mean"].to_numpy(), error_y=dict(type="data", array=(1.96 * g["sem"]).to_numpy()),
                    name=f"{k} (IC {r.ic:.3f})", marker_color=color, row=1, col=1)
    for j, c in enumerate(ML["trend world"].coef.columns):
        fig.add_scatter(x=ML["trend world"].coef.index, y=ML["trend world"].coef[c].to_numpy(), name=c, mode="lines+markers",
                        line=dict(color=COLORS[j + 2], width=1.4), row=1, col=2)
    fig.update_xaxes(title_text="Prediction decile (1 = lowest)", col=1)
    fig.update_xaxes(title_text="Refit date", col=2)
    fig.update_yaxes(title_text="Mean realised 5-row label (sigma units)", col=1)
    fig.update_yaxes(title_text="Standardised coefficient", col=2)
    fig.update_layout(title=f"Out of sample, IC {ML["trend world"].ic:.3f} in the trend world and {ML["noise world"].ic:.3f} in noise (synthetic, seeded)", barmode="group")
    show(fig, 520)
    """),
    md("""
    **What to see.** In the trend world the realised label climbs from clearly negative in the lowest decile to clearly
    positive in the highest; in the noise world the bars scatter around zero without a slope. The information coefficient is small (a few hundredths to a tenth), which is the realistic scale of a
    daily signal. The error bars treat overlapping 5-row labels as independent, so they are somewhat too narrow.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. Exogenous data and the release-date rule  *(synthetic, seeded)*

    **Question.** How do positioning, fundamentals and weather enter a backtest without looking ahead?

    **The rule.** A number is usable from its **release** date, not from the date it describes. `align_release` takes a
    frame and returns, for every panel date, the latest value released by then (explicit `release_col`, or the
    observation date plus `lag_days`; optional staleness limit). COT positions are measured on Tuesday and published on
    Friday afternoon, after the close, so the default lag is 4 days: usable from the next trading day, and a score older than
    21 days is stale. Revised data is out of scope: pass the first-release values.
    """),
    code("""
    from commodities_quant.exogenous import (align_release, cot_pressure, cot_signal, degree_days, enso_regime,
                                             load_cot, seasonal_anomaly, stocks_to_use, surprise_z)

    rng = np.random.default_rng(5)
    weeks = pd.date_range("2018-01-02", periods=260, freq="7D")  # Tuesdays
    oi = rng.integers(400_000, 600_000, len(weeks))
    raw = pd.DataFrame({
        "Report_Date_as_YYYY-MM-DD": weeks.strftime("%Y-%m-%d"), "Market_and_Exchange_Names": "SOYBEANS - CHICAGO BOARD OF TRADE",
        "Open_Interest_All": oi,
        "Prod_Merc_Positions_Long_All": (oi * (0.2 + 0.08 * np.sin(np.arange(len(weeks)) / 12) + rng.normal(0, 0.02, len(weeks)))).astype(int),
        "Prod_Merc_Positions_Short_All": (oi * 0.3).astype(int),
        "M_Money_Positions_Long_All": (oi * 0.2).astype(int), "M_Money_Positions_Short_All": (oi * 0.1).astype(int),
    })
    COT = load_cot(raw)
    days = pd.bdate_range("2018-01-01", "2022-12-30")
    PANEL = asset_panel({"ZS": pd.DataFrame({"base_date": days, "ret": rng.normal(0, 0.01, len(days))})})
    PRESS = cot_pressure(COT, "SOYBEANS").set_index("report_date")["hedging"]
    SIG = cot_signal(COT, PANEL, {"ZS": "SOYBEANS"}, column="hedging", window=52)["ZS"]
    print(f"{len(COT)} weekly reports; first usable score {pd.Timestamp(str(SIG.first_valid_index())).date()}")
    """),
    code("""
    lo, hi = pd.Timestamp("2019-03-01"), pd.Timestamp("2019-06-30")
    p = PRESS.loc[lo:hi]
    s = align_release(pd.DataFrame({"d": p.index, "v": p.to_numpy()}), PANEL.pnl.index, "v", "d", lag_days=4).loc[lo:hi]
    fig = go.Figure()
    fig.add_scatter(x=p.index, y=p.to_numpy(), name="measured on Tuesday", mode="markers", marker=dict(color=GREY, size=11, symbol="circle-open", line=dict(width=2)))
    fig.add_scatter(x=s.index, y=s.to_numpy(), name="visible to the backtest", mode="lines", line=dict(color=ORANGE, width=2.4, shape="hv"))
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Hedging pressure")
    fig.update_layout(title="A weekly number is usable four days after the day it describes (the Monday after the Friday release) until the next one (synthetic, seeded)")
    show(fig, 440)
    """),
    md("""
    **What to see.** The open circles are where the number *belongs* in time; the orange step is where the backtest is
    allowed to see it. Using the circles instead would be look-ahead of four days on every report, enough to flatter
    any weekly positioning signal.

    ### Fundamentals and weather
    """),
    code("""
    months = pd.date_range("2008-01-31", periods=19 * 12, freq="ME")
    season = 3.0 * np.sin(2 * np.pi * (months.month.to_numpy() - 3) / 12)
    drought = ((months.year == 2020) & (months.month >= 6)).astype(float) * -4.0
    stocks = pd.Series(25 + season + drought + np.random.default_rng(1).normal(0, 0.6, len(months)), index=months)
    use = pd.Series(100.0, index=months)
    STU = stocks_to_use(stocks, use)
    ANOM = seasonal_anomaly(STU * 100, years=5)

    est = pd.Series(100.0, index=months)
    rep = est + np.random.default_rng(2).normal(0, 2.0, len(months))
    rep.iloc[150] += 12.0
    SURP = surprise_z(rep, est, min_obs=24)

    oni = pd.Series(1.1 * np.sin(np.arange(len(months)) / 9.0) + np.random.default_rng(4).normal(0, 0.25, len(months)), index=months)
    ENSO = enso_regime(oni, threshold=0.5, min_run=5)
    HDD = degree_days(pd.Series(12 - 14 * np.cos(2 * np.pi * (months.month.to_numpy() - 1) / 12), index=months))
    print(f"seasonal anomaly in the drought year 2020 (Sep): {ANOM.loc['2020-09-30']:.1f} points; surprise z at the planted shock: {SURP.iloc[150]:.1f}; "
          f"ENSO months: {int((ENSO == 1).sum())} warm, {int((ENSO == -1).sum())} cold, {int((ENSO == 0).sum())} neutral")
    """),
    code("""
    fig = psub.make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.38, 0.32, 0.30],
                             subplot_titles=("Stocks-to-use (%) and its seasonal anomaly", "Report surprise in sigmas of past surprises", "ONI and the confirmed ENSO regime"))
    fig.add_scatter(x=months, y=(STU * 100).to_numpy(), name="stocks-to-use", mode="lines", line=dict(color=GREY, width=1.2), row=1, col=1)
    fig.add_bar(x=months, y=ANOM.to_numpy(), name="vs 5-year same-month average", marker_color=[ORANGE if v < 0 else BLUE for v in ANOM.fillna(0)], row=1, col=1)
    fig.add_bar(x=months, y=SURP.to_numpy(), name="surprise z", marker_color=GREEN, showlegend=False, row=2, col=1)
    fig.add_scatter(x=months, y=oni.to_numpy(), name="ONI", mode="lines", line=dict(color="#191919", width=1.2), row=3, col=1)
    fig.add_scatter(x=months, y=(ENSO * 0.5).to_numpy(), name="regime (+1 warm / -1 cold)", mode="lines", line=dict(color=ORANGE, width=2.2, shape="hv"), row=3, col=1)
    fig.update_yaxes(title_text="% / points", row=1, col=1)
    fig.update_yaxes(title_text="z", row=2, col=1)
    fig.update_yaxes(title_text="index", row=3, col=1)
    fig.update_xaxes(title_text="Month", row=3, col=1)
    fig.update_layout(title="Fundamentals and weather as signals: a drought year, a report shock and a confirmed ENSO regime (synthetic, seeded)")
    show(fig, 820)
    """),
    md("""
    **What to see.** The seasonal anomaly removes the yearly cycle and leaves the drought of 2020 as a run of negative
    bars; the surprise shock stands out; the ENSO regime switches only after five months in a row beyond +-0.5
    (NOAA's rule), so it lags the raw index, deliberately. Feed each series through `align_release` with its own
    publication lag before using it next to prices.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 7. Through the backtest service  *(seed data)*

    **Question.** Do the panel-only signals run on the shipped curves through the same call as the CLI and the API?

    **Setup.** `services.backtest_run` accepts `skewness`, `idio_vol` and `trend` next to momentum, carry, value and
    seasonal. The seed is thin: only soybeans have a long continuous series (about 390 days); the other roots have
    20 to 60 days of returns. So this is a plumbing check, not evidence, and three signals cannot run at
    all: `skewness` and `idio_vol` are ranked across assets, so they need at least two roots with 63 rows of returns,
    and `trend` needs 252 usable rows for its slowest rule. They return NaN and say so in the log, which is the
    designed behaviour.
    """),
    code("""
    NAMES = ["momentum", "carry", "skewness", "idio_vol", "trend"]
    with captured_logs():
        SERVICE = {n: services.backtest_run(settings, n, ["ZS", "ZM", "ZL", "CL", "HO"], lookback=63 if n != "carry" else 1, skip=5, vol_window=20)
                   for n in NAMES}
    RAN = {n: r for n, r in SERVICE.items() if np.isfinite(r.stats.sharpe)}
    pd.DataFrame({n: {"Sharpe": r.stats.sharpe, "annual return": r.stats.ann_return, "days held": r.stats.n_days} for n, r in SERVICE.items()}).T.round(2)
    """),
    code("""
    fig = go.Figure()
    for j, (n, r) in enumerate(RAN.items()):
        fig.add_scatter(x=r.result.frame.index, y=r.result.frame["net"].cumsum().to_numpy(), name=f"{n} (Sharpe {r.stats.sharpe:.2f})",
                        mode="lines", line=dict(color=COLORS[j], width=1.8))
    fig.add_hline(y=0, line=dict(color="#191919", width=1, dash="dot"))
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Cumulative net return (sum of daily)")
    fig.update_layout(title=f"{len(RAN)} of {len(SERVICE)} signals produce a result on the thin seed: a plumbing check, not evidence (seed data)")
    show(fig, 480)
    """),
    md("""
    **What to see.** The curves that exist are short and their Sharpe ratios mean nothing statistically; the empty rows
    of the table are the point: a signal that does not have enough history says so instead of inventing a number. To
    judge any of them, run them through notebook 10's `validate_trials` on a long history.

    ---
    ## Recipe

    ```python
    from commodities_quant.signals import curve_factors, basis_momentum, skewness, idio_vol, trend_ensemble
    from commodities_quant.regime import hmm_filter, cusum
    from commodities_quant.ml import ridge_signal
    from commodities_quant.exogenous import load_cot, cot_signal, align_release

    trend_ensemble(panel).forecast            # capped, FDM-scaled forecast on the panel
    hmm_filter(returns, fit_rows=756).prob    # P(state) using only data up to each row
    ridge_signal(panel).ic                    # out-of-sample information coefficient
    cot_signal(load_cot("cot.csv"), panel, {"ZS": "SOYBEANS"}, column="hedging")
    ```

    ```
    commodities-quant backtest trend ZS ZM CL
    commodities-quant backtest skewness ZS ZM CL --lookback 252
    ```

    **What these do not do.** They do not fit on the whole sample, but they are not validated either: a signal that
    looks good here still goes through notebook 10 (deflated Sharpe, SPA, PBO) before anyone trades it. No data is
    downloaded; bring COT, fundamentals and weather as files.
    """),
]


if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "11_commodity_signals.ipynb")

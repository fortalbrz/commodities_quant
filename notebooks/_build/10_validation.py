"""Generator of notebooks/10_validation.ipynb: is the best backtest more than luck? (deflated Sharpe, SPA, PBO, splits).

Run from the repo root::

    make nb-10
    uv run --group notebooks --all-extras python notebooks/_build/10_validation.py [--no-exec]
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

# Figures are stored as plotly JSON (re-rendered by JupyterLab / VS Code) and as connected HTML.
pio.renderers.default = "plotly_mimetype+notebook_connected"

BLUE, ORANGE, GREEN, GREY = COLORS[0], COLORS[1], COLORS[2], "#8a8f98"
# Legend below the axis titles: above the plot it collides with the title and the subplot titles.
pio.templates["cq"].layout.legend.update(y=-0.3, yanchor="top")
pio.templates["cq"].layout.margin.b = 110
'''

CELLS = [
    md("""
    # Validation: is the best backtest more than luck?

    A parameter sweep tries many combinations and the best one always looks good. This notebook asks the question the
    sweep cannot answer: **how much of that best Sharpe ratio is selection luck?** It uses
    `commodities_quant.validation`, built on the same grid the sweep scans.

    | # | Section | What you will see |
    |---|---|---|
    | 1 | Two worlds, one grid | the same momentum grid on a random walk and on a trending market |
    | 2 | Deflating the Sharpe | the deflated Sharpe ratio against the number of trials |
    | 3 | Multiple testing | p-values adjusted over the whole family; the Harvey-Liu-Zhu haircut and t hurdle |
    | 4 | Reality Check and SPA | the best of the grid against zero, with a stationary bootstrap |
    | 5 | Overfitting | the probability of backtest overfitting (CSCV) and the in- against out-of-sample Sharpe |
    | 6 | Intervals | bootstrap confidence intervals of the Sharpe ratio and of the maximum drawdown |
    | 7 | Purged splits | K-fold and walk-forward timelines that keep labels from leaking |
    | 8 | Real data | the same question on the shipped seed data, honestly short |

    Titles say what the data is: **synthetic, seeded** (generated here, reproducible, no trading claim) or **seed data**
    (the curves shipped in `data/`, one to two years).
    """),
    code(SETUP_CELL),
    code(HELPERS),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. Two worlds, one grid  *(synthetic, seeded)*

    **Question.** If I scan 58 combinations of lookback, skip and volatility window, how good does the best one look
    when there is *nothing* to find, and how does that compare with a market that really trends?

    **Setup.** Eight assets, 2 500 business days each. In the **noise world** returns are independent. In the **trend
    world** each asset also has a slowly drifting mean (persistence 0.985), the regime time-series momentum is meant
    to catch. Both go through the same `sweep_returns` grid and the same `validate_trials` call.

    **A note on the seeds.** They are chosen so the two worlds show the two verdicts cleanly. Other seeds give other
    numbers: over six seeds each, the noise world was never `robust`, while the trend world was `robust` on four of six
    and `inconclusive` on the others, because a weak trend is hard to confirm even on nine years.
    """),
    code("""
    from commodities_quant.panel import asset_panel
    from commodities_quant.sweep import sweep_returns
    from commodities_quant.validation import validate_trials


    def world(seed, trend, n_assets=8, n_days=2500):
        rng = np.random.default_rng(seed)
        days = pd.bdate_range("2012-01-02", periods=n_days)
        frames = {}
        for i in range(n_assets):
            mean = np.zeros(n_days)
            if trend:  # a slowly drifting mean: persistence 0.985, size `trend` x the daily volatility
                shocks = rng.normal(0, trend * 0.012 * np.sqrt(1 - 0.985**2), n_days)
                for t in range(1, n_days):
                    mean[t] = 0.985 * mean[t - 1] + shocks[t]
            ret = mean + rng.normal(0, 0.012, n_days)
            frames[f"A{i}"] = pd.DataFrame({"base_date": days, "ret": ret, "rolled": np.arange(n_days) % 63 == 62})
        return asset_panel(frames)


    GRID = dict(lookbacks=(10, 21, 42, 63, 84, 126, 168, 252), skips=(0, 5, 10, 21), vol_windows=(20, 60))
    WORLDS = {"noise": world(2, 0.0), "trend": world(6, 0.08)}
    with captured_logs() as logs:
        RETS = {k: sweep_returns(p, **GRID, device="cpu") for k, p in WORLDS.items()}
        REPORTS = {k: validate_trials(r, n_boot=1000, n_blocks=16, seed=1, device="cpu") for k, r in RETS.items()}
    print(f"{RETS['noise'].shape[1]} combinations x {len(RETS['noise'])} days per world; log: {logs[0]}")

    summary = pd.DataFrame({
        k: {"common rows": r.n_obs, "best combination": str(r.best), "best Sharpe": r.dsr.annual_sharpe,
            "expected best of noise (SR0)": r.dsr.annual_sr0, "deflated Sharpe": r.dsr.dsr, "PBO": r.pbo.pbo,
            "SPA p-value": r.spa.p_consistent, "verdict": r.verdict}
        for k, r in REPORTS.items()
    })
    summary
    """),
    code("""
    # (a) The same grid in two worlds: every combination's Sharpe, the best one marked, and the luck line SR0.
    fig = psub.make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                             subplot_titles=("Noise world: nothing to find", "Trend world: a real edge"))
    for col, name in ((1, "noise"), (2, "trend")):
        rep = REPORTS[name]
        sharpe = rep.table["annual_sharpe"].sort_values(ascending=False)
        colors = [ORANGE if i == 0 else (BLUE if name == "trend" else GREY) for i in range(len(sharpe))]
        fig.add_bar(x=list(range(1, len(sharpe) + 1)), y=sharpe.to_numpy(), marker_color=colors, showlegend=False,
                    customdata=[str(i) for i in sharpe.index],
                    hovertemplate="rank %{x}: %{customdata}<br>Sharpe %{y:.2f}<extra></extra>", row=1, col=col)
        fig.add_hline(y=rep.dsr.annual_sr0, line=dict(color="#191919", dash="dash", width=1.5), row=1, col=col,
                      annotation_text=f"SR0 = {rep.dsr.annual_sr0:.2f}: the best of {rep.n_trials} noise trials",
                      annotation_position="top right")
    fig.update_xaxes(title_text="Combination, ranked by Sharpe")
    fig.update_yaxes(title_text="Annual Sharpe (net, common sample)", col=1)
    n, t = REPORTS["noise"], REPORTS["trend"]
    fig.update_layout(title=f"The best of {n.n_trials} combinations reaches Sharpe {n.dsr.annual_sharpe:.2f} on pure noise "
                            f"and {t.dsr.annual_sharpe:.2f} with a real trend (synthetic, seeded)")
    show(fig, 480)
    """),
    md("""
    **What to see.** The orange bar is the cell a data miner would report. In the noise world it reaches a respectable
    Sharpe only because it is the maximum of 58 tries; the dashed line, `SR0`, is the Sharpe you expect from the best
    of that many *useless* trials. The noise world's best sits near the line, the trend world's far above it.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. Deflating the Sharpe  *(synthetic, seeded)*

    **Question.** How does the evidence in a given Sharpe ratio erode as the number of combinations I tried grows?

    **Reading the figure.** The *deflated Sharpe ratio* is the probability that the true Sharpe exceeds `SR0`, the
    expected maximum of `N` zero-skill trials (Bailey and Lopez de Prado). Each line is a fixed observed Sharpe over
    the same 2 294-day sample; the dotted line is the usual 0.95 bar. The trial variance is the one measured in the
    noise world's grid.
    """),
    code("""
    from commodities_quant.validation import expected_max_sharpe, min_track_record, probabilistic_sharpe

    base = REPORTS["noise"]
    counts = np.unique(np.round(np.logspace(np.log10(2), 4, 70)).astype(int))
    fig = go.Figure()
    fails, final = {}, {}
    for sr_annual, color in zip((0.5, 1.0, 1.5, 2.0), (GREY, ORANGE, BLUE, GREEN)):
        sr = sr_annual / np.sqrt(252)
        dsr = [float(probabilistic_sharpe(sr, base.n_obs, 0.0, 3.0, expected_max_sharpe(int(k), base.dsr.trial_variance)))
               for k in counts]
        fails[sr_annual] = next((int(k) for k, d in zip(counts, dsr) if d < 0.95), None)
        final[sr_annual] = dsr[-1]
        fig.add_scatter(x=counts, y=dsr, mode="lines", name=f"Sharpe {sr_annual:.1f}", line=dict(color=color, width=3))
    fig.add_hline(y=0.95, line=dict(color="#191919", dash="dot", width=1.5))
    fig.update_xaxes(type="log", title_text="Combinations tried (N)", tickvals=[2, 10, 100, 1000, 10000])
    fig.update_yaxes(title_text="Deflated Sharpe ratio (probability)", range=[0, 1.02])
    fig.update_layout(title=f"A Sharpe of 1.0 stops clearing the 0.95 bar after {fails[1.0]} tries; 1.5 still has "
                            f"{final[1.5]:.2f} after {counts[-1]:,} ({base.n_obs} days, synthetic, seeded)", hovermode="x unified")
    show(fig, 440)

    need = min_track_record(1.0 / np.sqrt(252), 0.0, 3.0, 0.0, 0.95)
    print(f"A Sharpe of 1.0 needs {float(need):.0f} daily observations ({float(need) / 252:.1f} years) to beat zero at 95 %"
          f" (min_track_record), before any deflation.")
    """),
    md("""
    **What to see.** The more combinations you tried, the higher the bar `SR0`, so every line falls. The deflated
    Sharpe is conservative by design: it deflates by the *best of N* regardless of how correlated the trials are, so
    pass an effective `n_trials` to `validate_trials` for a grid of near-duplicates.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. Multiple testing  *(synthetic, seeded)*

    **Question.** If I test every combination for a positive Sharpe at 5 %, how many pass by chance, and how many
    survive once the whole family is accounted for?

    **Reading the figures.** Each point is a combination's one-sided p-value (`1 - PSR`), sorted. The raw values are
    compared with Holm (controls the chance of *any* false discovery) and Benjamini-Hochberg-Yekutieli (controls the
    share of false discoveries, valid under dependence). The second figure shows what a hurdle on the t-statistic
    does: the more tests, the higher the bar, and Harvey, Liu and Zhu's *haircut* is the part of a Sharpe ratio that
    does not survive it.
    """),
    code("""
    # (b) Raw and adjusted p-values of all 58 combinations, in the two worlds.
    fig = psub.make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                             subplot_titles=("Noise world", "Trend world"))
    counts_raw, counts_holm, counts_bhy = {}, {}, {}
    for col, name in ((1, "noise"), (2, "trend")):
        tab = REPORTS[name].table.sort_values("pvalue")
        x = list(range(1, len(tab) + 1))
        for column, label, color, dash in (("pvalue", "raw p-value", GREY, "solid"), ("p_holm", "Holm", BLUE, "solid"),
                                           ("p_bhy", "BHY", ORANGE, "dot")):
            fig.add_scatter(x=x, y=tab[column].to_numpy(), mode="lines+markers", name=label, legendgroup=label,
                            showlegend=(col == 1), line=dict(color=color, dash=dash, width=2.5), marker=dict(size=5),
                            row=1, col=col)
        counts_raw[name], counts_holm[name], counts_bhy[name] = (int((tab[c] < 0.05).sum()) for c in ("pvalue", "p_holm", "p_bhy"))
        fig.add_hline(y=0.05, line=dict(color="#191919", dash="dash", width=1), row=1, col=col)
    fig.update_xaxes(title_text="Combination, sorted by p-value")
    fig.update_yaxes(title_text="One-sided p-value (Sharpe > 0)", range=[0, 1.02], col=1)
    fig.update_layout(title=f"Noise: {counts_raw['noise']} of 58 pass at 5 % raw, {counts_holm['noise']} after Holm or BHY. "
                            f"Trend: {counts_raw['trend']} raw, {counts_holm['trend']} after Holm, {counts_bhy['trend']} after BHY (synthetic, seeded)")
    show(fig, 440)
    """),
    code("""
    # (c) The t-statistic a discovery has to clear grows with the number of tests; the haircut is what it removes.
    from commodities_quant.validation import haircut_sharpe, hlz_hurdle

    tests = np.unique(np.round(np.logspace(0, 4, 60)).astype(int))
    hurdle = [hlz_hurdle(int(m)) for m in tests]
    methods = ("bonferroni", "holm", "bh", "bhy")
    fig = psub.make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.12,
                             subplot_titles=("Bonferroni t-statistic hurdle", "Haircut of the best Sharpe"))
    fig.add_scatter(x=tests, y=hurdle, mode="lines", line=dict(color=BLUE, width=3), showlegend=False, row=1, col=1)
    fig.add_hline(y=3.0, line=dict(color=ORANGE, dash="dash", width=1.5), row=1, col=1,
                  annotation_text="t = 3.0 rule of thumb", annotation_position="bottom right")
    for name, color in (("noise", GREY), ("trend", BLUE)):
        rep = REPORTS[name]
        cut = [float(np.asarray(haircut_sharpe(rep.table["annual_sharpe"].to_numpy(), rep.n_obs, m))[
            list(rep.table.index).index(rep.best)]) for m in methods]
        fig.add_bar(x=list(methods), y=cut, name=f"{name} world", marker_color=color, row=1, col=2)
    fig.update_xaxes(type="log", title_text="Number of tests", tickvals=[1, 10, 100, 1000, 10000], col=1)
    fig.update_xaxes(title_text="Adjustment", col=2)
    fig.update_yaxes(title_text="t-statistic to clear (5 %)", col=1)
    fig.update_yaxes(title_text="Share of the Sharpe lost (1 = all)", range=[0, 1.05], col=2)
    fig.update_layout(title=f"{hlz_hurdle(100):.1f} is the t-statistic a discovery must clear when 100 things were tried "
                            f"(synthetic, seeded)", barmode="group")
    show(fig, 440)
    """),
    md("""
    **What to see.** In the noise world a few combinations pass at 5 % raw, about the 5 % you expect from chance,
    and none survives Holm or BHY. In the trend world many pass and many survive. On the right, the haircut of the
    noise world's best is large (1 means nothing survives); the trend world's best loses only a fraction. A t-statistic
    of 3 is the folk threshold; with a hundred tests the Bonferroni bar is already about 3.5.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. Reality Check and SPA  *(synthetic, seeded)*

    **Question.** Is the best combination better than zero *given that I picked it from 58*, without assuming
    anything about the returns' distribution?

    **Reading the figure.** White's Reality Check and Hansen's SPA resample the returns with a *stationary bootstrap*
    (blocks of random length, so autocorrelation is kept) and compare the best mean with what resampling produces under
    the null. The SPA studentises and recentres, so it is not fooled by a pile of clearly bad trials. Hansen gives
    three p-values (lower, consistent, upper); the consistent one is the headline.
    """),
    code("""
    fig = go.Figure()
    labels = ["Reality Check", "SPA lower", "SPA consistent", "SPA upper"]
    for name, color in (("noise", GREY), ("trend", BLUE)):
        s = REPORTS[name].spa
        vals = [s.pvalue_rc, s.p_lower, s.p_consistent, s.p_upper]
        fig.add_scatter(x=labels, y=vals, mode="markers+text", name=f"{name} world", marker=dict(color=color, size=16),
                        text=[f"{v:.3f}" for v in vals], textposition="middle right")
    fig.add_hline(y=0.05, line=dict(color="#191919", dash="dash", width=1.5), annotation_text="5 %")
    fig.update_yaxes(type="log", range=[-3.5, 0.1], title_text="p-value (log scale)", tickvals=[0.001, 0.01, 0.05, 0.1, 1])
    fig.update_xaxes(title_text=f"Test ({REPORTS['noise'].spa.n_boot} stationary-bootstrap replicates, mean block "
                                f"{REPORTS['noise'].spa.mean_block:.0f} days)")
    fig.update_layout(title=f"The best of {REPORTS['noise'].n_trials}: SPA p = {REPORTS['noise'].spa.p_consistent:.2f} "
                            f"on noise, {REPORTS['trend'].spa.p_consistent:.3f} in the trend world (synthetic, seeded)")
    show(fig, 440)
    """),
    md("""
    **What to see.** The noise world's p-values are large: nothing beats zero once the search is accounted for. The
    trend world's are essentially zero. `p_lower <= p_consistent <= p_upper` always holds; a wide gap between them
    means the verdict depends on how many poor trials are in the grid. The bootstrap draws are the same on a CPU, a
    GPU and any number of workers.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. Overfitting  *(synthetic, seeded)*

    **Question.** If I choose the best combination on one half of the history, how does it do on the other half?

    **Reading the figures.** The *combinatorially symmetric cross-validation* (Bailey et al.) splits the history into
    16 blocks, takes every way of choosing 8 as in-sample, picks the best combination there and ranks it out of
    sample. The *logit* of its out-of-sample rank is positive when it stays above the median and negative when it falls
    below. The **probability of backtest overfitting** (PBO) is the share of splits where the in-sample winner ends
    up below the out-of-sample median.
    """),
    code("""
    # (d) Distribution of the out-of-sample logit of the in-sample winner, both worlds.
    fig = go.Figure()
    for name, color in (("noise", GREY), ("trend", BLUE)):
        rep = REPORTS[name]
        fig.add_histogram(x=rep.pbo.logits, name=f"{name} world (PBO {rep.pbo.pbo:.2f})", marker_color=color, opacity=0.7,
                          xbins=dict(size=0.4))
    fig.add_vline(x=0, line=dict(color="#191919", dash="dash", width=1.5), annotation_text="median", annotation_position="top")
    fig.update_xaxes(title_text="Logit of the in-sample winner's out-of-sample rank (below 0: below the median)")
    fig.update_yaxes(title_text=f"Splits (of {REPORTS['noise'].pbo.n_combinations})")
    fig.update_layout(barmode="overlay", title=f"PBO: the in-sample winner lands below the out-of-sample median "
                                               f"{REPORTS['noise'].pbo.pbo:.0%} of the time on noise, {REPORTS['trend'].pbo.pbo:.0%} with a trend (synthetic, seeded)")
    show(fig, 440)
    """),
    code("""
    # (e) What the in-sample winner earns in sample and out of sample, averaged over all the splits.
    fig = go.Figure()
    for label, key, color in (("in sample", "is_sharpe", BLUE), ("out of sample", "oos_sharpe", ORANGE)):
        vals = [float(np.mean(getattr(REPORTS[w].pbo, key))) * np.sqrt(252) for w in ("noise", "trend")]
        fig.add_bar(x=["noise world", "trend world"], y=vals, name=label, marker_color=color,
                    text=[f"{v:.2f}" for v in vals], textposition="outside")
    fig.add_hline(y=0, line=dict(color="#191919", width=1))
    fig.update_yaxes(title_text="Mean annual Sharpe of the in-sample winner")
    fig.update_xaxes(title_text=f"Average over {REPORTS['noise'].pbo.n_combinations} train / test splits of the history")
    nl, tl = REPORTS["noise"].pbo.prob_loss, REPORTS["trend"].pbo.prob_loss
    fig.update_layout(barmode="group", title=f"The in-sample winner loses money out of sample in {nl:.0%} of the splits on noise, "
                                             f"{tl:.0%} with a trend (synthetic, seeded)")
    show(fig, 440)
    """),
    md("""
    **What to see.** On noise, the in-sample winner looks excellent and is a coin flip, or worse, out of sample: that
    gap is what selection from many trials costs. With a real edge the winner keeps most of its Sharpe and PBO is low.
    A PBO under 0.5 is one of the three conditions for the `robust` verdict. PBO answers "is *picking the best of
    these* meaningful?", not "does this family of strategies work?": a grid whose cells are all equally good would
    also score a high PBO.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. Intervals  *(synthetic, seeded)*

    **Question.** How precisely do I know the best combination's Sharpe ratio and its worst drawdown?

    **Reading the figures.** A stationary bootstrap resamples the return history thousands of times and recomputes the
    Sharpe ratio and the maximum drawdown each time. The shaded band is the 95 % interval, the line the value on the
    original data.
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                             subplot_titles=("Annual Sharpe of the best combination", "Maximum drawdown of the best combination"))
    for name, color in (("noise", GREY), ("trend", BLUE)):
        ci = REPORTS[name].ci
        fig.add_histogram(x=ci.sharpe_samples, name=f"{name} world", marker_color=color, opacity=0.65, legendgroup=name,
                          nbinsx=45, row=1, col=1)
        fig.add_histogram(x=ci.dd_samples, name=f"{name} world", marker_color=color, opacity=0.65, legendgroup=name,
                          showlegend=False, nbinsx=45, row=1, col=2)
        fig.add_vrect(x0=ci.sharpe_lo, x1=ci.sharpe_hi, fillcolor=color, opacity=0.12, line_width=0, row=1, col=1)
        fig.add_vrect(x0=ci.dd_lo, x1=ci.dd_hi, fillcolor=color, opacity=0.12, line_width=0, row=1, col=2)
        fig.add_vline(x=ci.sharpe, line=dict(color=color, width=2), row=1, col=1)
        fig.add_vline(x=ci.max_drawdown, line=dict(color=color, width=2), row=1, col=2)
    fig.add_vline(x=0, line=dict(color="#191919", dash="dash", width=1), row=1, col=1)
    fig.update_xaxes(title_text="Annual Sharpe", col=1)
    fig.update_xaxes(title_text="Maximum drawdown (cumulative return, peak to trough)", col=2)
    fig.update_yaxes(title_text="Resamples", col=1)
    n, t = REPORTS["noise"].ci, REPORTS["trend"].ci
    fig.update_layout(barmode="overlay", title=f"95 % Sharpe interval: [{n.sharpe_lo:.2f}, {n.sharpe_hi:.2f}] on noise, "
                                               f"[{t.sharpe_lo:.2f}, {t.sharpe_hi:.2f}] with a trend (synthetic, seeded)")
    show(fig, 440)
    """),
    md("""
    **What to see.** Even the trend world's interval is wide: a Sharpe measured on nine years is uncertain by about a
    unit. The noise world's best has an interval that reaches down to zero, which is the same message as the deflated
    Sharpe in another form. The maximum drawdown is skewed to the right: resampling finds paths worse than the one
    that happened.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 7. Purged splits  *(synthetic, seeded)*

    **Question.** If a label looks `h` rows ahead, which training rows are contaminated by the test fold?

    **Reading the figures.** A row `i`'s label spans `i .. i + h`, so a training row within `h` rows before a test
    fold, or within `h + embargo` rows after it (the embargo starts where the last test label ends), shares
    information with it. `purged_kfold` removes those rows;
    `walk_forward` always trains on the past and purges the last `h` rows before each test window. Orange is test,
    blue is train, white is excluded or outside the window.
    """),
    code("""
    from commodities_quant.validation import purged_kfold, walk_forward


    def timeline(splits, n_obs):
        z = np.full((len(splits), n_obs), 2.0)  # 2 = excluded, 0 = train, 1 = test
        for r, sp in enumerate(splits):
            z[r, sp.train] = 0.0
            z[r, sp.test] = 1.0
        return z


    SCALE = [[0.0, BLUE], [0.3333, BLUE], [0.3334, ORANGE], [0.6666, ORANGE], [0.6667, "#ffffff"], [1.0, "#ffffff"]]
    N_OBS, H, EMB = 200, 10, 15
    fig = psub.make_subplots(rows=2, cols=1, vertical_spacing=0.2,
                             subplot_titles=("K-fold without purging: neighbours of the test fold leak",
                                             f"Purged K-fold: horizon {H}, embargo {EMB}"))
    for row, splits in ((1, purged_kfold(N_OBS, 5)), (2, purged_kfold(N_OBS, 5, horizon=H, embargo=EMB))):
        fig.add_heatmap(z=timeline(splits, N_OBS), x=list(range(N_OBS)), y=[f"fold {i + 1}" for i in range(5)],
                        colorscale=SCALE, zmin=0, zmax=2, showscale=False, xgap=0, ygap=3, row=row, col=1,
                        hovertemplate="%{y}, row %{x}<extra></extra>")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Row of the sample", row=2, col=1)
    lost = [N_OBS - len(sp.test) - len(sp.train) for sp in purged_kfold(N_OBS, 5, horizon=H, embargo=EMB)]
    fig.update_layout(title=f"Purging removes {min(lost)} to {max(lost)} training rows per fold; blue trains, orange tests "
                            f"(synthetic, seeded)")
    show(fig, 520)
    """),
    code("""
    fig = psub.make_subplots(rows=2, cols=1, vertical_spacing=0.2,
                             subplot_titles=("Rolling window of 80 rows", "Expanding window"))
    for row, expanding in ((1, False), (2, True)):
        splits = walk_forward(N_OBS, train_size=80, test_size=20, horizon=H, expanding=expanding)
        fig.add_heatmap(z=timeline(splits, N_OBS), x=list(range(N_OBS)), y=[f"window {i + 1}" for i in range(len(splits))],
                        colorscale=SCALE, zmin=0, zmax=2, showscale=False, xgap=0, ygap=3, row=row, col=1,
                        hovertemplate="%{y}, row %{x}<extra></extra>")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Row of the sample", row=2, col=1)
    fig.update_layout(title=f"Walk-forward: always train on the past, purge the last {H} rows before each test; "
                            f"blue trains, orange tests (synthetic, seeded)")
    show(fig, 520)
    """),
    md("""
    **What to see.** Without purging, training rows touch the test fold on both sides. With a horizon of 10 and an
    embargo of 15, a gap of 10 rows (the horizon) opens before each fold and one of 25 (horizon plus embargo) after it, so no
    training label overlaps a test label.
    Walk-forward never trains on the future, so it needs no embargo; it only purges the horizon before the test window.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 8. Real data  *(seed data)*

    **Question.** What does the same machinery say about momentum on the curves that ship with the repository?

    **Setup.** Six roots (ZS, ZM, ZL, CL, HO, RB), eight combinations, through `services.validate_run`, the same call
    behind the `validate` command and `POST /v1/validate`. Be careful what this can tell you: the seed holds roughly
    one to two years, so every combination is judged on a few hundred days.
    """),
    code("""
    from commodities_quant import services
    from commodities_quant.config import load_settings

    settings = load_settings()
    with captured_logs():
        run = services.validate_run(settings, ["ZS", "ZM", "ZL", "CL", "HO", "RB"], lookbacks=[10, 21, 42, 63], skips=[0, 5],
                                    vol_windows=[20], n_boot=1000, n_blocks=8, seed=1, device="cpu")
    real = run.report
    print(f"assets: {', '.join(run.assets)}; skipped: {run.skipped or 'none'}")
    print(f"{real.n_trials} combinations on {real.n_obs} common rows from {real.first_row.date()} -> verdict: {real.verdict}")
    real.table.round(3)
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.12, column_widths=[0.5, 0.5],
                             subplot_titles=("Every combination", "Bootstrap of the best one"))
    tab = real.table.sort_values("annual_sharpe", ascending=False)
    labels = [f"L{a}/S{b}/V{c}" for a, b, c in tab.index]
    fig.add_bar(x=labels, y=tab["annual_sharpe"].to_numpy(), marker_color=[ORANGE] + [BLUE] * (len(tab) - 1),
                showlegend=False, row=1, col=1)
    fig.add_histogram(x=real.ci.sharpe_samples, marker_color=GREY, opacity=0.7, nbinsx=40, showlegend=False, row=1, col=2)
    fig.add_vrect(x0=real.ci.sharpe_lo, x1=real.ci.sharpe_hi, fillcolor=ORANGE, opacity=0.15, line_width=0, row=1, col=2)
    fig.add_vline(x=0, line=dict(color="#191919", dash="dash", width=1), row=1, col=2)
    fig.update_xaxes(title_text="Lookback / skip / volatility window", tickangle=-45, col=1)
    fig.update_xaxes(title_text="Annual Sharpe of the best combination", col=2)
    fig.update_yaxes(title_text="Annual Sharpe (net)", col=1)
    fig.update_yaxes(title_text="Resamples", col=2)
    fig.update_layout(title=f"Seed data, {real.n_obs} days: no combination has a positive Sharpe and the best one's 95 % "
                            f"interval is [{real.ci.sharpe_lo:.1f}, {real.ci.sharpe_hi:.1f}]")
    show(fig, 480)
    """),
    md("""
    **What to see.** Over this short sample no combination earns anything after costs, and the interval around even
    the best one stretches from clearly negative to clearly positive: one to two years cannot distinguish a good
    strategy from a bad one. This is the honest answer; with an inconclusive or `overfit` verdict on a sample this
    short, the right reading is "not enough data", not "momentum does not work".

    ---
    ## Recipe

    ```python
    from commodities_quant.sweep import sweep_returns
    from commodities_quant.validation import validate_trials

    rets = sweep_returns(panel, lookbacks=(63, 126, 252), skips=(0, 21), vol_windows=(20, 60))
    report = validate_trials(rets)          # all on the common sample; never raises on degenerate input
    report.verdict                          # "robust" | "overfit" | "inconclusive"
    report.dsr, report.pbo, report.spa      # the three tests behind the verdict
    report.table                            # per combination: Sharpe, p-values, Holm / BHY adjusted, HLZ haircut
    ```

    ```
    commodities-quant validate momentum ZS ZC CL --lookbacks 63,126,252 --skips 0,21
    ```

    **What these tests do not do.** They tell you how much of a Sharpe ratio is selection luck, given the trials you
    pass in. They do not fix look-ahead, survivorship, unrealistic costs or a grid you tried and did not record: count
    every variant you looked at, and pass `n_trials` for the ones you did not keep.
    """),
]


if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "10_validation.ipynb")

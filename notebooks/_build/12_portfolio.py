"""Generator of notebooks/12_portfolio.ipynb: covariance shrinkage, risk weights, book sizing, buffers, limits, capacity.

Run from the repo root::

    make nb-12
    uv run --group notebooks --all-extras python notebooks/_build/12_portfolio.py [--no-exec]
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

WORLD = '''
# --- A synthetic commodity world: 3 sectors, a market factor, slow drifts, correlations that rise in the 2nd half ---
from commodities_quant.panel import asset_panel

SECTORS = {"energy": ["CL", "HO", "RB", "NG", "BZ"], "grains": ["ZS", "ZC", "ZW"], "metals": ["GC", "HG", "SI"]}
NAMES = [a for v in SECTORS.values() for a in v]
SECTOR = {a: s for s, v in SECTORS.items() for a in v}
SECTOR_COLOR = {"energy": ORANGE, "grains": GREEN, "metals": BLUE}
N, T = len(NAMES), 3500
DAYS = pd.bdate_range("2008-01-02", periods=T)
HALF = T // 2


def make_world(seed: int = 12) -> np.ndarray:
    """Daily returns: market + sector + idiosyncratic factors (loadings rise after HALF) and a slow drift per asset."""
    rng = np.random.default_rng(seed)
    vol = rng.uniform(0.010, 0.025, N)
    mkt, sec = rng.normal(size=T), {s: rng.normal(size=T) for s in SECTORS}
    hi = np.arange(T) >= HALF
    w_s, w_m = np.where(hi, 0.75, 0.5), np.where(hi, 0.35, 0.15)
    idio = np.sqrt(np.maximum(1 - w_s**2 - w_m**2, 0.01))
    z = np.column_stack([w_m * mkt + w_s * sec[SECTOR[a]] + idio * rng.normal(size=T) for a in NAMES])
    drift = np.zeros((T, N))
    for t in range(1, T):
        drift[t] = 0.985 * drift[t - 1] + rng.normal(0, 0.0004 * np.sqrt(1 - 0.985**2) * np.sqrt(252) * 0.5, N)
    return z * vol + 0.3 * drift


RET = make_world()
PANEL = asset_panel({a: pd.DataFrame({"base_date": DAYS, "ret": RET[:, i]}) for i, a in enumerate(NAMES)})
print(f"{N} assets in {len(SECTORS)} sectors, {T} days; correlations rise on {DAYS[HALF].date()}")
'''

CELLS = [
    md("""
    # Portfolio construction

    A signal says *which way*; the portfolio says *how much*. The default sizing (`vol_target`) gives every asset the
    same stand-alone risk and ignores how assets move together. This notebook shows what that costs and what the
    portfolio layer does about it, all offline:

    | # | Section | Function |
    |---|---|---|
    | 1 | Shrunk covariance | `ledoit_wolf`, `covariance_at` |
    | 2 | Risk weights: equal, inverse-vol, risk parity, HRP | `inverse_vol`, `risk_parity`, `hrp`, `hrp_order` |
    | 3 | A book that holds its volatility target | `portfolio_positions` |
    | 4 | No-trade bands | `buffer` |
    | 5 | Gross and margin limits | `apply_limits`, `margin_usage` |
    | 6 | Capacity: how much capital before impact eats the Sharpe | `impact_drag`, `capacity_curve`, `capacity` |
    | 7 | Through the backtest service | `services.backtest_run(sizing=..., buffer=..., max_gross=...)` |

    Titles say what the data is: **synthetic, seeded** (generated here, reproducible, planted effects, no trading
    claim) or **seed data** (the curves shipped in `data/`).
    """),
    code(SETUP_CELL),
    code(HELPERS),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. Shrunk covariance  *(synthetic, seeded)*

    **Question.** Twenty assets and sixty days of returns: how good is the sample covariance?

    **Setup.** A known covariance (a market factor plus a few sectors), samples of increasing length, and two
    estimates: the sample covariance and Ledoit-Wolf (2004), which pulls the sample towards a scaled identity by a
    data-driven intensity. We compare each against the truth, and then ask the question that matters for a portfolio:
    how risky is the *minimum-variance* portfolio built from each estimate, measured under the true covariance?
    """),
    code("""
    from commodities_quant.portfolio import ledoit_wolf

    P = 20
    rng = np.random.default_rng(1)
    load = np.column_stack([np.full(P, 0.5)] + [(np.arange(P) // 5 == k) * 0.6 for k in range(4)])
    TRUE = load @ load.T + np.diag(rng.uniform(0.2, 0.6, P))
    CHOL = np.linalg.cholesky(TRUE)


    def gmv_true_vol(cov: np.ndarray) -> float:
        w = np.linalg.solve(cov, np.ones(P))
        w /= w.sum()
        return float(np.sqrt(w @ TRUE @ w))


    best = gmv_true_vol(TRUE)
    rows = []
    for t_obs in (15, 25, 30, 40, 60, 120, 250, 500, 1000):
        acc = {"err_s": [], "err_lw": [], "vol_s": [], "vol_lw": [], "shrink": []}
        for rep in range(40):
            x = np.random.default_rng(1000 * t_obs + rep).normal(size=(t_obs, P)) @ CHOL.T
            s = np.cov(x.T, ddof=0)
            lw, a = ledoit_wolf(x)
            acc["err_s"].append(np.linalg.norm(s - TRUE) / np.linalg.norm(TRUE))
            acc["err_lw"].append(np.linalg.norm(lw - TRUE) / np.linalg.norm(TRUE))
            acc["shrink"].append(a)
            if t_obs > P:  # the sample covariance is singular with fewer observations than assets
                acc["vol_s"].append(gmv_true_vol(s) / best)
            acc["vol_lw"].append(gmv_true_vol(lw) / best)
        rows.append({"T": t_obs, **{k: float(np.mean(v)) if v else np.nan for k, v in acc.items()}})
    SHR = pd.DataFrame(rows).set_index("T")
    print(f"RESULT shrink_T60 {SHR.loc[60, 'shrink']:.2f}")
    print(f"RESULT shrink_T1000 {SHR.loc[1000, 'shrink']:.2f}")
    print(f"RESULT gmv_excess_sample_T40 {SHR.loc[40, 'vol_s'] - 1:.3f}")
    print(f"RESULT gmv_excess_lw_T40 {SHR.loc[40, 'vol_lw'] - 1:.3f}")
    SHR.round(3)
    """),
    code("""
    x60 = np.random.default_rng(60060).normal(size=(60, P)) @ CHOL.T
    eig_true = np.sort(np.linalg.eigvalsh(TRUE))[::-1]
    eig_s = np.sort(np.linalg.eigvalsh(np.cov(x60.T, ddof=0)))[::-1]
    eig_lw = np.sort(np.linalg.eigvalsh(ledoit_wolf(x60)[0]))[::-1]

    fig = psub.make_subplots(rows=1, cols=3, horizontal_spacing=0.09,
                             subplot_titles=("Eigenvalues, T = 60 (log)", "Distance to the truth", "Minimum-variance risk"))
    for name, e, col in (("truth", eig_true, "#191919"), ("sample", eig_s, RED), ("Ledoit-Wolf", eig_lw, BLUE)):
        fig.add_scatter(x=np.arange(1, P + 1), y=e, name=name, mode="lines+markers", line=dict(color=col, width=2),
                        marker=dict(size=5), legendgroup="a", row=1, col=1)
    for name, col, key in (("sample", RED, "err_s"), ("Ledoit-Wolf", BLUE, "err_lw")):
        fig.add_scatter(x=SHR.index, y=SHR[key], name=name, mode="lines+markers", line=dict(color=col, width=2),
                        showlegend=False, row=1, col=2)
    for name, col, key in (("sample", RED, "vol_s"), ("Ledoit-Wolf", BLUE, "vol_lw")):
        fig.add_scatter(x=SHR.index, y=SHR[key], name=name, mode="lines+markers", line=dict(color=col, width=2),
                        showlegend=False, row=1, col=3)
    fig.add_hline(y=1.0, line=dict(color="#191919", width=1, dash="dot"), row=1, col=3)
    fig.update_xaxes(title_text="eigenvalue rank", row=1, col=1)
    fig.update_xaxes(title_text="observations T (20 assets)", type="log", row=1, col=2)
    fig.update_xaxes(title_text="observations T (20 assets)", type="log", row=1, col=3)
    fig.update_yaxes(title_text="eigenvalue", type="log", row=1, col=1)
    fig.update_yaxes(title_text="relative Frobenius error", row=1, col=2)
    fig.update_yaxes(title_text="true vol / best possible", row=1, col=3)
    fig.update_layout(title="Shrinking the covariance: smaller error, and a minimum-variance book that stays near the optimum (synthetic, seeded)")
    show(fig, 480)
    """),
    md("""
    **What to see.** The sample covariance is too spread: its largest eigenvalues are too large and its smallest too
    small (left, red). With fewer observations than assets it is singular, so there is no minimum-variance portfolio at
    all (the red line in the right panel starts at T = 25; at T = 15 it does not exist). The Frobenius distance to the
    truth barely moves, because it is dominated by the large entries, which both estimates get about right. The
    portfolio is where it shows: at T = 40 the book built on the sample covariance carries about 45 % more risk than the
    true optimum, the one built on the shrunk covariance about 10 % more, because the sample covariance trusts its
    smallest eigenvalues, which are noise. The shrinkage intensity (the weight on the identity, printed in the table)
    is 0.14 at T = 60 and 0.01 at T = 1000: it fades as data accumulates.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. Risk weights  *(synthetic, seeded)*

    **Question.** Eleven assets in three sectors, five energies, three grains, three metals: what does each weighting
    method give, and how much *risk* does each sector carry?

    **Setup.** `covariance_at(panel, row, window)` takes the Ledoit-Wolf covariance of the trailing window, using only
    rows up to `row`. The four methods:

    - **equal** is 1/N, blind to risk.
    - **inverse_vol** is proportional to 1/volatility: it fixes the *size* of each asset's risk and ignores correlation.
    - **risk_parity** makes every asset contribute the same share of the book's variance (equal risk contribution).
    - **hrp** (hierarchical risk parity, Lopez de Prado 2016) clusters assets by correlation and splits risk down the
      tree, without inverting the covariance.
    """),
    code(WORLD),
    code("""
    from commodities_quant.portfolio import covariance_at, hrp, hrp_order, inverse_vol, risk_parity

    COV = covariance_at(PANEL, row=HALF - 1, window=504)  # first half: before correlations rise
    METHODS = {
        "equal": pd.Series(1 / N, index=COV.index),
        "inverse_vol": inverse_vol(COV),
        "risk_parity": risk_parity(COV),
        "hrp": hrp(COV),
    }
    WEIGHTS = pd.DataFrame(METHODS)
    risk_share = pd.DataFrame({m: (w * (COV @ w)) / (w @ COV @ w) for m, w in METHODS.items()})  # asset share of variance
    sector_risk = risk_share.groupby(pd.Series(SECTOR)).sum()
    sector_weight = WEIGHTS.groupby(pd.Series(SECTOR)).sum()
    for m in METHODS:
        print(f"RESULT energy_risk_{m} {sector_risk.loc['energy', m]:.2f}")
    print(f"RESULT rp_asset_risk_spread {risk_share['risk_parity'].max() - risk_share['risk_parity'].min():.4f}")
    sector_risk.round(2)
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=3, horizontal_spacing=0.08,
                             subplot_titles=("Weight by method", "Share of book risk by sector", "Correlation, clustered by HRP"))
    for s, col in SECTOR_COLOR.items():
        fig.add_bar(x=list(METHODS), y=sector_weight.loc[s].to_numpy(), name=s, marker_color=col, legendgroup=s, row=1, col=1)
        fig.add_bar(x=list(METHODS), y=sector_risk.loc[s].to_numpy(), name=s, marker_color=col, legendgroup=s,
                    showlegend=False, row=1, col=2)
    order = hrp_order(COV)
    sd = np.sqrt(np.diag(COV.to_numpy()))
    corr = pd.DataFrame(COV.to_numpy() / np.outer(sd, sd), index=COV.index, columns=COV.columns).loc[order, order]
    fig.add_heatmap(z=corr.to_numpy(), x=order, y=order, colorscale="RdBu_r", zmin=-1, zmax=1, showscale=True,
                    colorbar=dict(title="correlation", len=0.8, x=1.02), row=1, col=3)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="sum of weights", row=1, col=1)
    fig.update_yaxes(title_text="share of variance", row=1, col=2)
    fig.update_yaxes(autorange="reversed", row=1, col=3)
    fig.update_xaxes(title_text="method", row=1, col=1)
    fig.update_xaxes(title_text="method", row=1, col=2)
    fig.update_layout(title="Risk parity equalises assets, HRP balances clusters: the five-name sector still carries most risk, but less (synthetic, seeded)")
    show(fig, 500)
    """),
    md("""
    **What to see.** Equal weights put 45 % of the capital in energy (5 of 11 assets) and about 45 % of the risk. Inverse
    volatility shrinks the noisy assets but cannot see the clusters, so energy keeps about half the risk. Risk parity
    equalises each asset's contribution (the printed spread of asset risk shares is zero), but energy still carries
    45 % of it, because it has five of the eleven assets and they are correlated. HRP reads the correlation structure
    (right panel: the heatmap ordered by the clustering shows the three sector blocks) and balances the *clusters*:
    energy falls to 41 % and grains and metals rise to 29 % each. The differences are real but modest; the larger
    effect of the portfolio layer is in the next section.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. A book that holds its volatility target  *(synthetic, seeded)*

    **Question.** `vol_target` gives each asset the target volatility and splits it equally across assets. What is the
    *book's* realised volatility, and does it stay put when correlations change?

    **Setup.** A long-only basket of all eleven assets. In the second half of the sample the market and sector
    loadings rise (assets move more together, as they do in a commodity sell-off). `portfolio_positions` re-estimates
    the Ledoit-Wolf covariance every 21 rows from the trailing 252 and scales the whole book so that
    `sqrt(252 * p' S p)` equals the 10 % target.
    """),
    code("""
    from commodities_quant.backtest import backtest
    from commodities_quant.portfolio import portfolio_positions
    from commodities_quant.signals import vol_target

    LONG = pd.DataFrame(1.0, index=PANEL.pnl.index, columns=PANEL.pnl.columns)
    POS = {
        "per-asset vol target": vol_target(LONG, PANEL, target=0.10, window=60),
        "risk parity, book target": portfolio_positions(LONG, PANEL, method="risk_parity", target=0.10),
        "HRP, book target": portfolio_positions(LONG, PANEL, method="hrp", target=0.10),
    }
    realised = {}
    for name, pos in POS.items():
        net = backtest(pos, PANEL).frame.set_index("base_date")["net"]
        realised[name] = net.rolling(252).std() * np.sqrt(252)
    REAL = pd.DataFrame(realised)
    first, second = REAL.iloc[1000:HALF].mean(), REAL.iloc[HALF + 300 :].mean()
    for name in REAL:
        print(f"RESULT vol_{name.split(',')[0].split()[0].replace('-', '_')} {first[name]:.3f} {second[name]:.3f}")
    pd.DataFrame({"first half": first, "second half": second}).round(3)
    """),
    code("""
    fig = go.Figure()
    for (name, s), col in zip(REAL.items(), (RED, BLUE, GREEN), strict=True):
        s = s.dropna()
        fig.add_scatter(x=s.index, y=s.to_numpy(), name=name, mode="lines", line=dict(color=col, width=2))
    fig.add_hline(y=0.10, line=dict(color="#191919", width=1, dash="dot"), annotation_text="10 % target")
    fig.add_vrect(x0=DAYS[HALF], x1=DAYS[-1], fillcolor=GREY, opacity=0.12, line_width=0,
                  annotation_text="correlations rise", annotation_position="top left")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="realised volatility, 252-day window", tickformat=".0%")
    fig.update_layout(title="The per-asset rule undershoots the target and drifts with correlation; the book sizing holds 10 % (synthetic, seeded)")
    show(fig, 480)
    """),
    md("""
    **What to see.** Splitting a per-asset target by the number of assets only reaches the book target if every asset
    is perfectly correlated with every other. With three sectors it lands at roughly 4 % and then drifts up by about 40 %
    as correlations rise (printed above), so the risk the fund *thinks* it takes is not the risk it takes, and it changes
    without any trade. Sizing the whole book with the covariance holds the target through the change: the cost is that
    positions shrink when correlations rise, which is the point.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. No-trade bands  *(synthetic, seeded)*

    **Question.** A noisy forecast moves the position a little every day. What does it cost to follow it, and what does
    a band around the target buy?

    **Setup.** The trend-ensemble forecast of the world above plus day-to-day noise, sized by risk parity. `buffer`
    leaves the position alone while the target stays within `+-band` of it and, when the target leaves, trades only to
    the nearest edge. Costs are 5 bp of notional per unit traded.
    """),
    code("""
    from commodities_quant.portfolio import buffer
    from commodities_quant.signals import trend_ensemble

    FC = trend_ensemble(PANEL).forecast / 10
    NOISY = FC + pd.DataFrame(np.random.default_rng(5).normal(0, 0.25, FC.shape), index=FC.index, columns=FC.columns)
    COSTS = {a: 5e-4 for a in NAMES}
    BASE = portfolio_positions(NOISY, PANEL, method="risk_parity", target=0.10)
    rows = []
    for band in (0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70):
        pos = buffer(BASE, band) if band else BASE
        fr = backtest(pos, PANEL, COSTS).frame
        rows.append({
            "band": band,
            "gross Sharpe": fr["gross"].mean() / fr["gross"].std() * np.sqrt(252),
            "net Sharpe": fr["net"].mean() / fr["net"].std() * np.sqrt(252),
            "turnover per year": fr["turnover"].mean() * 252,
            "cost per year": fr["cost"].mean() * 252,
        })
    BANDS = pd.DataFrame(rows).set_index("band")
    print(f"RESULT net_sharpe_no_band {BANDS.loc[0.0, 'net Sharpe']:.2f}")
    print(f"RESULT net_sharpe_best {BANDS['net Sharpe'].max():.2f}")
    print(f"RESULT turnover_cut {1 - BANDS.loc[0.30, 'turnover per year'] / BANDS.loc[0.0, 'turnover per year']:.2f}")
    BANDS.round(3)
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                             subplot_titles=("Sharpe against band width", "One position, with and without a 30 % band"))
    fig.add_scatter(x=BANDS.index, y=BANDS["gross Sharpe"], name="gross of costs", mode="lines+markers",
                    line=dict(color=GREY, width=2, dash="dash"), row=1, col=1)
    fig.add_scatter(x=BANDS.index, y=BANDS["net Sharpe"], name="net of costs", mode="lines+markers",
                    line=dict(color=BLUE, width=3), row=1, col=1)
    window = slice(2000, 2250)
    free, held = BASE["ZS"].iloc[window], buffer(BASE, 0.30)["ZS"].iloc[window]
    fig.add_scatter(x=free.index, y=free.to_numpy(), name="target (follows the noise)", mode="lines",
                    line=dict(color=ORANGE, width=1.2), row=1, col=2)
    fig.add_scatter(x=held.index, y=held.to_numpy(), name="held, 30 % band", mode="lines",
                    line=dict(color=BLUE, width=2.5, shape="hv"), row=1, col=2)
    fig.update_xaxes(title_text="band, relative to the target position", row=1, col=1)
    fig.update_xaxes(title_text="Date", row=1, col=2)
    fig.update_yaxes(title_text="annualised Sharpe", row=1, col=1)
    fig.update_yaxes(title_text="soybean position (units of notional)", row=1, col=2)
    fig.update_layout(title="A band costs a little signal and saves a lot of trading: the net Sharpe rises (synthetic, seeded)")
    show(fig, 480)
    """),
    md("""
    **What to see.** The grey dashed line is what the signal earns before costs: it falls as the band widens, because
    the position lags the target. The blue line is what is left after costs: it rises, because the saved turnover is
    worth more than the lagged signal. The right panel shows why: the orange target twitches every day, the blue
    position steps only when the target has moved far enough. The best band depends on the cost and on the speed of
    the signal; this one is a demonstration, not a recommendation.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. Gross and margin limits  *(synthetic, seeded)*

    **Question.** Sizing to a volatility target can ask for any leverage when the assets are calm. What do a gross cap
    and a margin cap do?

    **Setup.** `apply_limits` first caps each position, then scales the *whole row* down by the factor that makes gross
    exposure and margin fit, so the positions keep their proportions. `margin_usage` reports the margin of the book as a
    fraction of capital from per-asset initial-margin rates. Here the rates are 8 % for energy, 5 % for grains and
    7 % for metals (illustrative, not exchange numbers).
    """),
    code("""
    from commodities_quant.portfolio import apply_limits, margin_usage

    TREND = portfolio_positions(FC, PANEL, method="risk_parity", target=0.15)
    RATES = {a: {"energy": 0.08, "grains": 0.05, "metals": 0.07}[SECTOR[a]] for a in NAMES}
    gross = TREND.abs().sum(axis=1)
    cap = float(gross.quantile(0.90))
    capped = apply_limits(TREND, PANEL, max_gross=cap)
    margin_free, margin_capped = margin_usage(TREND, PANEL, RATES), None
    margin_cap = float(margin_free.quantile(0.90))
    both = apply_limits(TREND, PANEL, max_gross=cap, margin=RATES, max_margin=margin_cap)
    margin_capped = margin_usage(both, PANEL, RATES)
    share_binding = float((gross > cap + 1e-12).mean())
    print(f"RESULT gross_cap {cap:.2f}")
    print(f"RESULT max_gross_after {capped.abs().sum(axis=1).max():.2f}")
    print(f"RESULT max_margin_after {margin_capped.max():.3f} (cap {margin_cap:.3f})")
    print(f"RESULT binding_share {share_binding:.2f}")
    """),
    code("""
    fig = psub.make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                             subplot_titles=("Gross exposure", "Margin used"))
    g = gross.dropna()
    fig.add_scatter(x=g.index, y=g.to_numpy(), name="uncapped", mode="lines", line=dict(color=ORANGE, width=1.3), row=1, col=1)
    gross_capped = capped.abs().sum(axis=1).where(gross.notna())
    fig.add_scatter(x=gross_capped.index, y=gross_capped.to_numpy(), name="capped", mode="lines",
                    line=dict(color=BLUE, width=2), row=1, col=1)
    fig.add_hline(y=cap, line=dict(color="#191919", width=1, dash="dot"), row=1, col=1)
    m = margin_free.where(gross.notna()).dropna()
    fig.add_scatter(x=m.index, y=m.to_numpy(), name="margin, uncapped", mode="lines", line=dict(color=ORANGE, width=1.3),
                    showlegend=False, row=2, col=1)
    mc = margin_capped.where(gross.notna())
    fig.add_scatter(x=mc.index, y=mc.to_numpy(), name="margin, both caps",
                    mode="lines", line=dict(color=GREEN, width=2), row=2, col=1)
    fig.add_hline(y=margin_cap, line=dict(color="#191919", width=1, dash="dot"), row=2, col=1)
    fig.update_yaxes(title_text="sum of |position|", row=1, col=1)
    fig.update_yaxes(title_text="share of capital", tickformat=".0%", row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_layout(title="Caps cut the peaks and leave the rest of the book as it was (synthetic, seeded)")
    show(fig, 600)
    """),
    md("""
    **What to see.** The dotted lines are the 90th percentile of each series, so the caps bind on about a tenth of the
    days. On those days the whole row is scaled by one factor, so the relative sizes (and the signal) are untouched;
    on every other day the positions are identical to the uncapped ones (for the gross cap alone; the margin cap
    binds on its own days). Margin weights the energies, with the highest rate, more than gross does, so the two caps
    do not always bind together.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. Capacity  *(synthetic, seeded)*

    **Question.** The backtest assumed the market takes whatever we trade at a fixed cost. How much capital can the
    strategy hold before market impact eats the edge?

    **Setup.** The square-root law: trading a fraction `q` of capital `C` in an asset with average daily volume `ADV`
    costs `y * sigma * sqrt(|q| C / ADV)` per unit of notional, with `sigma` the daily volatility and `y` of order one.
    `capacity_curve` subtracts that daily drag from the strategy's net return for each capital and reports the Sharpe
    ratio; `capacity` is the capital at which the Sharpe is half its low-capital value. The ADVs below are illustrative
    (1 to 20 billion of notional per asset a day, the order of the large contracts).
    """),
    code("""
    from commodities_quant.portfolio import capacity, capacity_curve

    ADV = dict(zip(NAMES, np.random.default_rng(3).uniform(1e9, 2e10, N), strict=True))
    RES = backtest(buffer(BASE, 0.30), PANEL, COSTS)
    CAPITALS = np.logspace(6, 11, 21)
    CURVE = capacity_curve(RES, PANEL, ADV, CAPITALS)
    HALF_CAP = capacity(CURVE, fraction=0.5)
    print(f"RESULT sharpe_small {CURVE['sharpe'].iloc[0]:.2f}")
    print(f"RESULT sharpe_large {CURVE['sharpe'].iloc[-1]:.2f}")
    print(f"RESULT capacity_half {HALF_CAP / 1e6:.0f}")
    CURVE.assign(capital=lambda d: d["capital"].map("{:,.0f}".format)).iloc[::4].round(3)
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=("Sharpe after impact", "Annual impact drag"))
    fig.add_scatter(x=CURVE["capital"], y=CURVE["sharpe"], name="Sharpe", mode="lines+markers",
                    line=dict(color=BLUE, width=3), showlegend=False, row=1, col=1)
    fig.add_hline(y=CURVE["sharpe"].iloc[0] / 2, line=dict(color="#191919", width=1, dash="dot"),
                  annotation_text="half the low-capital Sharpe", row=1, col=1)
    fig.add_vline(x=HALF_CAP, line=dict(color=RED, width=2, dash="dash"), annotation_text=f"capacity {HALF_CAP / 1e6:,.0f} m", row=1, col=1)
    fig.add_scatter(x=CURVE["capital"], y=CURVE["impact_drag"], name="drag", mode="lines+markers",
                    line=dict(color=ORANGE, width=3), showlegend=False, row=1, col=2)
    fig.update_xaxes(title_text="capital (currency of the ADV)", type="log", row=1, col=1)
    fig.update_xaxes(title_text="capital (currency of the ADV)", type="log", row=1, col=2)
    fig.update_yaxes(title_text="annualised Sharpe", row=1, col=1)
    fig.update_yaxes(title_text="return given up per year", tickformat=".1%", row=1, col=2)
    fig.update_layout(title="Impact grows with the square root of size: the edge is gone at some capital (synthetic, seeded)")
    show(fig, 460)
    """),
    md("""
    **What to see.** Small books pay almost no impact and the Sharpe is flat (0.19 below ten million). The drag, as a
    share of capital, grows with the *square root* of the capital: a hundred times the capital costs about ten times the
    drag, and since the strategy's edge is a few per cent a year, the Sharpe falls to half of its low-capital value
    near 335 million (the dashed line) and turns negative past a few billion. The number rests on the ADV and on
    `y`, both assumptions the user supplies; roll trades and intraday timing are not modelled.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 7. Through the backtest service  *(seed data)*

    The same features are one argument away in `services.backtest_run`, the `backtest` command and `POST /v1/backtest`:

    ```bash
    commodities-quant backtest momentum ZS ZM ZL CL HO RB --sizing risk_parity --buffer 0.2 --max-gross 3
    ```

    The seed holds about a year of prices, so this is a smoke test of the plumbing, not a result: six roots, about
    370 days, a 60-row covariance window.
    """),
    code("""
    from commodities_quant import services
    from commodities_quant.config import load_settings

    settings = load_settings()
    ROOTS = ["ZS", "ZM", "ZL", "CL", "HO", "RB"]
    runs = {}
    for label, kw in {"per_asset": {}, "equal": {"sizing": "equal"}, "risk_parity": {"sizing": "risk_parity"},
                      "hrp": {"sizing": "hrp"}, "hrp + band 0.2": {"sizing": "hrp", "buffer": 0.2}}.items():
        run = services.backtest_run(settings, "momentum", ROOTS, lookback=42, vol_window=20, cov_window=60, **kw)
        runs[label] = run.stats
    SEED = pd.DataFrame({k: {"days": v.n_days, "annual vol": v.ann_vol, "Sharpe": v.sharpe, "turnover": v.turnover}
                         for k, v in runs.items() if v is not None}).T
    print(f"{len(SEED)} of {len(runs)} runs produced statistics")
    SEED.round(3)
    """),
    code("""
    fig = go.Figure(go.Bar(x=SEED.index, y=SEED["annual vol"], marker_color=[BLUE if i == "per_asset" else GREEN for i in SEED.index],
                           text=[f"{v:.1%}" for v in SEED["annual vol"]], textposition="outside"))
    fig.add_hline(y=0.10, line=dict(color="#191919", width=1, dash="dot"), annotation_text="10 % target")
    fig.update_xaxes(title_text="sizing")
    fig.update_yaxes(title_text="annualised volatility", tickformat=".0%")
    fig.update_layout(title="Six roots, momentum: realised volatility by sizing method (seed data, about 370 days)")
    show(fig, 420)
    """),
    md("""
    **What to see.** The per-asset rule realises about 12 % where the book sizings realise the 10 % they were asked for;
    the band lowers it a little further, because a held position lags a shrinking target. The Sharpe ratios are
    negative and about the same for every method: the momentum signal loses on this one year, and sizing changes how
    much is risked, not whether the signal works. The point here is that every option runs end to end on the shipped
    data; the synthetic sections above are where the effects can be read.
    """),
]

if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "12_portfolio.ipynb")

"""Generator of notebooks/14_option_models.ipynb: Bachelier, American options, SVI, hedged P&L, variance premium, SABR.

Run from the repo root::

    make nb-14
    uv run --group notebooks --all-extras python notebooks/_build/14_option_models.py [--no-exec]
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
    # Option models beyond Black-76

    Black-76 prices a European option on a positive forward. Three things break that: crude oil settled at -37 dollars
    in April 2020, CBOT grain and many energy options can be exercised early, and a surface of quotes needs a smooth
    shape that does not allow free money. This notebook adds a normal model, an American price, an arbitrage-checked
    SVI fit, a hedged-P&L attribution, a variance-premium signal and a SABR smile. Everything is offline and uses
    generated data (no option quotes are shipped).

    | # | Section | Function |
    |---|---|---|
    | 1 | Negative prices | `bachelier_price`, `bachelier_implied_vol` |
    | 2 | The early-exercise premium | `baw_price`, `american_tree` |
    | 3 | A smile that does not allow arbitrage | `svi_fit`, `svi_butterfly`, `svi_calendar_violations` |
    | 4 | Where a hedged option makes money | `delta_hedged_pnl` |
    | 5 | Selling volatility when it is dear | `iv_minus_rv`, `variance_risk_premium` |
    | 6 | A second American formula, and a SABR smile | `bjs_price`, `price_option`, `sabr_fit`, `sabr_density` |

    Titles say what the data is: **synthetic, seeded** (generated here, reproducible, planted effects, no trading
    claim).
    """),
    code(SETUP_CELL),
    code(HELPERS),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. Negative prices  *(synthetic, seeded)*

    **Question.** What does a put on a future at -37 cost, and what happens to the usual lognormal volatility as the
    price falls toward zero?

    **Setup.** The Bachelier model lets the price move by a normal amount, so a forward below zero is fine. Its
    volatility is in price units per square-root year. The right panel converts a constant normal volatility of 15 into
    the lognormal (Black) volatility that gives the same at-the-money price.
    """),
    code("""
    from commodities_quant.option_models import bachelier_greeks, bachelier_implied_vol, bachelier_price
    from commodities_quant.options import black76_price, implied_vol

    F, TEN, SN = -37.0, 1 / 12, 25.0
    strikes = np.linspace(-80.0, 10.0, 181)
    put = bachelier_price(F, strikes, TEN, SN, 0.0, False)
    call = bachelier_price(F, strikes, TEN, SN, 0.0, True)
    black = black76_price(np.full_like(strikes, F), strikes, TEN, 0.5, 0.0, False)
    near = np.abs(strikes - F) < 3 * SN * np.sqrt(TEN)  # beyond 3 standard deviations the premium is almost zero
    back = bachelier_implied_vol(put[near][::10], F, strikes[near][::10], TEN, 0.0, False)
    fwd = np.linspace(4.0, 100.0, 60)
    atm = bachelier_price(fwd, fwd, 0.25, 15.0)
    logn = implied_vol(atm, fwd, fwd, 0.25)
    print(f"RESULT black_nan_share {np.isnan(black).mean():.2f}")
    print(f"RESULT put_atm_minus37 {float(bachelier_price(F, F, TEN, SN, 0.0, False)):.3f}")
    print(f"RESULT iv_roundtrip_err {np.nanmax(np.abs(back - SN)):.2e}")
    print(f"RESULT lognormal_vol_at_5 {np.interp(5.0, fwd, logn):.2f}")
    print(f"RESULT lognormal_vol_at_100 {np.interp(100.0, fwd, logn):.3f}")
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                             subplot_titles=("One-month options on a forward at -37", "The same normal vol as a lognormal vol"))
    fig.add_scatter(x=strikes, y=put, name="put", mode="lines", line=dict(color=BLUE, width=3), row=1, col=1)
    fig.add_scatter(x=strikes, y=call, name="call", mode="lines", line=dict(color=ORANGE, width=3), row=1, col=1)
    fig.add_scatter(x=strikes, y=np.maximum(strikes - F, 0.0), name="put at expiry", mode="lines",
                    line=dict(color=GREY, width=1.5, dash="dot"), row=1, col=1)
    fig.add_vline(x=0, line=dict(color="#191919", width=1, dash="dot"), row=1, col=1)
    fig.add_scatter(x=fwd, y=logn * 100, name="Black vol equal to a normal vol of 15", mode="lines",
                    line=dict(color=RED, width=3), row=1, col=2)
    fig.update_xaxes(title_text="strike", row=1, col=1)
    fig.update_yaxes(title_text="premium (dollars)", row=1, col=1)
    fig.update_xaxes(title_text="forward price", row=1, col=2)
    fig.update_yaxes(title_text="lognormal volatility (%, log scale)", type="log", tickvals=[10, 20, 50, 100, 200, 400],
                     ticktext=["10", "20", "50", "100", "200", "400"], row=1, col=2)
    fig.update_layout(title="Bachelier prices below zero; the lognormal vol it implies explodes near zero (synthetic, seeded)")
    show(fig, 480)
    """),
    md("""
    **What to see.** Left: the Bachelier put and call are priced at every strike, negative ones included, and sit above
    the dotted value at expiry. Black-76 returns nothing for the same forward (printed: the share of NaN). Right: a normal
    volatility of 15 is a lognormal volatility of about 15 % at a forward of 100 but of about 350 % at 5, which is why
    quoting lognormal vols breaks down as a price approaches zero. Inverting the premiums within three standard deviations of the
    forward recovers the normal volatility that priced them (printed error).
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. The early-exercise premium  *(synthetic, seeded)*

    **Question.** How much more is an American put on a future worth than the European one, and does it depend on the
    interest rate?

    **Setup.** `baw_price` is the Barone-Adesi-Whaley approximation: the Black-76 value plus a premium that depends on a
    critical price above (call) or below (put) which exercising is better than waiting. `american_tree` is an
    independent binomial tree used as the check. With no discounting there is no reason to exercise early, so the
    premium is zero.
    """),
    code("""
    from commodities_quant.option_models import american_tree, baw_price

    F0, T1, SIG = 1400.0, 1.0, 0.20
    ks = np.linspace(1000.0, 1800.0, 33)
    premium = {r: baw_price(F0, ks, T1, SIG, r, False) - black76_price(F0, ks, T1, SIG, r, False) for r in (0.0, 0.02, 0.05, 0.08)}
    grid = ks[::4]
    tree = np.array([american_tree(F0, k, T1, SIG, 0.05, False, steps=800) for k in grid])
    gap = baw_price(F0, grid, T1, SIG, 0.05, False) - tree
    print(f"RESULT premium_zero_rate {np.abs(premium[0.0]).max():.2e}")
    print(f"RESULT premium_max_5pct {premium[0.05].max():.1f}")
    print(f"RESULT baw_tree_max_gap {np.abs(gap).max():.2f}")
    print(f"RESULT baw_tree_gap_pct_strike {np.abs(gap).max() / 1400 * 100:.3f}")
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                             subplot_titles=("Early-exercise premium of a one-year put", "BAW against the binomial tree"))
    for (r, p), col in zip(premium.items(), (GREY, BLUE, ORANGE, GREEN), strict=True):
        fig.add_scatter(x=ks, y=p, name=f"rate {r:.0%}", mode="lines", line=dict(color=col, width=3), row=1, col=1)
    fig.add_scatter(x=grid, y=gap, name="BAW minus tree (rate 5 %)", mode="lines+markers", line=dict(color=RED, width=2.5),
                    row=1, col=2)
    fig.add_hline(y=0, line=dict(color="#191919", width=1, dash="dot"), row=1, col=2)
    fig.update_xaxes(title_text="strike (forward 1400)", row=1, col=1)
    fig.update_yaxes(title_text="American minus European (price units)", row=1, col=1)
    fig.update_xaxes(title_text="strike", row=1, col=2)
    fig.update_yaxes(title_text="difference (price units)", row=1, col=2)
    fig.update_layout(title="American put on a future: the premium grows with the rate and the depth (synthetic, seeded)")
    show(fig, 480)
    """),
    md("""
    **What to see.** Left: with a zero rate the premium is zero (grey, flat); at 2, 5 and 8 % it grows and peaks for
    puts in the money, where waiting costs the most interest. Right: the approximation agrees with the tree to a small
    fraction of the strike (printed); it is an approximation, so the gap is not zero.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. A smile that does not allow arbitrage  *(synthetic, seeded)*

    **Question.** Can a smile be fitted so that it prices a butterfly of strikes at a non-negative cost, and how do we
    know?

    **Setup.** Four expiries of generated quotes with a 1 % noise on the vol. Each slice is fitted with a raw SVI
    (`a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2))` in total variance). The fit is an exact linear solve inside a
    search over two parameters. It never promises the density is positive: `svi_butterfly` measures the density factor
    `g(k)` (negative means a butterfly with a negative price) and `svi_calendar_violations` checks that total variance
    never falls with expiry.
    """),
    code("""
    from commodities_quant.option_models import (
        SviParams, svi_butterfly, svi_calendar_violations, svi_fit, svi_skew, svi_total_variance,
    )

    EXPIRIES = np.array([0.1, 0.25, 0.5, 1.0])
    TRUE = [SviParams(a=0.004 + 0.03 * t, b=0.09 * np.sqrt(t) + 0.02, rho=-0.35, m=0.01, sigma=0.10 + 0.12 * t) for t in EXPIRIES]
    rng = np.random.default_rng(14)
    data = []
    for t, p in zip(EXPIRIES, TRUE, strict=True):
        k = np.linspace(-0.30 - 0.2 * t, 0.30 + 0.2 * t, 15)
        iv = np.sqrt(svi_total_variance(p, k) / t) * (1 + rng.normal(0, 0.01, k.size))
        data.append((k, iv))
    FITS = [svi_fit(k, iv**2 * t) for (k, iv), t in zip(data, EXPIRIES, strict=True)]
    rmse_vol = max(np.sqrt(f.rmse**2 / t) for f, t in zip(FITS, EXPIRIES, strict=True))
    print(f"RESULT fit_rmse_vol_max {rmse_vol:.4f}")
    print(f"RESULT butterfly_all_ok {all(f.butterfly_ok for f in FITS)}")
    print(f"RESULT calendar_clean {svi_calendar_violations([f.params for f in FITS])}")
    pd.DataFrame({"T": EXPIRIES, "rho": [f.params.rho for f in FITS], "b": [f.params.b for f in FITS],
                  "rmse (total var)": [f.rmse for f in FITS], "min g": [f.min_g for f in FITS]}).round(4)
    """),
    code("""
    fig = go.Figure()
    for (k, iv), t, f, col in zip(data, EXPIRIES, FITS, COLORS[:4], strict=True):
        kk = np.linspace(k.min(), k.max(), 120)
        fig.add_scatter(x=k, y=iv * 100, mode="markers", marker=dict(color=col, size=7, opacity=0.55), name=f"quotes, {t:g} y",
                        showlegend=True)
        fig.add_scatter(x=kk, y=np.sqrt(svi_total_variance(f.params, kk) / t) * 100, mode="lines",
                        line=dict(color=col, width=3), name=f"SVI, {t:g} y")
    fig.update_xaxes(title_text="log-moneyness  ln(K / F)")
    fig.update_yaxes(title_text="implied volatility (%)")
    fig.update_layout(title="Four expiries of noisy quotes and their SVI slices (synthetic, seeded)")
    show(fig, 520)
    """),
    md("""
    **What to see.** Each slice follows its quotes through the noise; the skew (negative `rho`) is a higher vol for
    low strikes. The fit error is a fraction of a vol point (printed). The table shows the density factor of each fit.
    """),
    md("""
    ### Checking the fit for arbitrage

    A good fit can still be arbitrageable. The left panel is `g(k)` of the four fits (above zero everywhere:
    a positive density). The right panel is the textbook counter-example of Gatheral and Jacquier (2014), a smooth slice
    whose `g` dips below zero. A fifth expiry whose level is too low crosses the others, which
    `svi_calendar_violations` reports as the largest fall of total variance.
    """),
    code("""
    BAD = SviParams(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
    kg = np.linspace(-1.0, 1.5, 500)


    def g_curve(p: SviParams, k: np.ndarray) -> np.ndarray:
        x = k - p.m
        r = np.sqrt(x * x + p.sigma**2)
        w, w1, w2 = svi_total_variance(p, k), p.b * (p.rho + x / r), p.b * p.sigma**2 / r**3
        return (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2


    LOW = SviParams(a=0.0, b=0.08, rho=-0.35, m=0.01, sigma=0.15)  # a later expiry that is too cheap
    cal = svi_calendar_violations([FITS[1].params, LOW])
    print(f"RESULT bad_slice_min_g {svi_butterfly(BAD):.4f}")
    print(f"RESULT calendar_violation {cal:.4f}")
    print(f"RESULT good_slices_min_g {min(f.min_g for f in FITS):.3f}")
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                             subplot_titles=("The four fitted slices", "A slice with a negative density"))
    for f, t, col in zip(FITS, EXPIRIES, COLORS[:4], strict=True):
        fig.add_scatter(x=kg, y=g_curve(f.params, kg), name=f"{t:g} y", mode="lines", line=dict(color=col, width=2.5), row=1, col=1)
    gb = g_curve(BAD, kg)
    fig.add_scatter(x=kg, y=gb, name="counter-example", mode="lines", line=dict(color=RED, width=3), row=1, col=2)
    fig.add_scatter(x=kg, y=np.where(gb < 0, gb, np.nan), name="g < 0 (arbitrage)", mode="lines",
                    line=dict(color=RED, width=7), opacity=0.35, row=1, col=2)
    for c in (1, 2):
        fig.add_hline(y=0, line=dict(color="#191919", width=1, dash="dot"), row=1, col=c)
    fig.update_xaxes(title_text="log-moneyness", row=1, col=1)
    fig.update_yaxes(title_text="density factor g(k)", row=1, col=1)
    fig.update_xaxes(title_text="log-moneyness", row=1, col=2)
    fig.update_yaxes(title_text="density factor g(k)", row=1, col=2)
    fig.update_layout(title="Butterfly check: g(k) must stay above zero (synthetic, seeded)")
    show(fig, 480)
    """),
    md("""
    **What to see.** Left: all four curves stay above zero, so the fitted smiles price every butterfly at a positive
    cost. Right: the counter-example goes negative around a log-moneyness of 0.5 to 1 (the thick red stretch): a
    butterfly there would pay you to buy it. The fit function returns this number as `min_g` and sets
    `butterfly_ok = False`, so a bad slice is never passed off as clean. A later expiry that is too cheap shows up in
    the calendar check (printed).
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. Where a hedged option makes money  *(synthetic, seeded)*

    **Question.** Someone buys a call, hedges its delta daily with the future, and holds it. Where does the profit or the
    loss come from?

    **Setup.** `delta_hedged_pnl` splits each day's hedged P&L into gamma (what the option gains from the move), theta
    (what it loses from time passing) and vega (a change of implied vol), using the Greeks of the previous day. What is
    left is the residual. A long option gains when the volatility that is realised exceeds the one it was bought at.
    """),
    code("""
    from commodities_quant.option_models import delta_hedged_pnl


    def hedged(real_vol: float, implied: float = 0.20, seed: int = 0, n: int = 126) -> tuple[dict, np.ndarray]:
        rng = np.random.default_rng(seed)
        f = 100.0 * np.exp(np.cumsum(np.r_[0.0, rng.normal(-0.5 * real_vol**2 / 252, real_vol / np.sqrt(252), n)]))
        t = np.linspace(0.5, 0.5 - n / 252, n + 1)
        return delta_hedged_pnl(f, 100.0, t, implied), f


    one, path = hedged(0.30)
    vols = np.linspace(0.10, 0.40, 13)
    final = np.array([[hedged(v, seed=s)[0]["pnl"].sum() for s in range(60)] for v in vols])
    med, lo, hi = np.median(final, 1), np.percentile(final, 25, axis=1), np.percentile(final, 75, axis=1)
    cross = float(np.interp(0.0, med, vols))
    print(f"RESULT final_pnl_real30 {one['pnl'].sum():.2f}")
    print(f"RESULT zero_cross_vol {cross:.3f}")
    print(f"RESULT residual_share {np.abs(one['residual']).sum() / np.abs(one['gamma']).sum():.3f}")
    print(f"RESULT gamma_theta_sum {one['gamma'].sum() + one['theta'].sum():.2f}")
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                             subplot_titles=("One path, realised vol 30 %, bought at 20 %", "Final hedged P&L by realised vol"))
    days = np.arange(1, one["pnl"].size + 1)
    for key, col in (("gamma", GREEN), ("theta", RED), ("residual", GREY)):
        fig.add_scatter(x=days, y=np.cumsum(one[key]), name=key, mode="lines", line=dict(color=col, width=2.5), row=1, col=1)
    fig.add_scatter(x=days, y=np.cumsum(one["pnl"]), name="hedged P&L", mode="lines", line=dict(color="#191919", width=3.5), row=1, col=1)
    fig.add_scatter(x=vols * 100, y=hi, mode="lines", line=dict(width=0), showlegend=False, row=1, col=2)
    fig.add_scatter(x=vols * 100, y=lo, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(37,125,224,0.2)",
                    name="middle half of 60 paths", row=1, col=2)
    fig.add_scatter(x=vols * 100, y=med, mode="lines+markers", line=dict(color=BLUE, width=3), name="median", row=1, col=2)
    fig.add_hline(y=0, line=dict(color="#191919", width=1, dash="dot"), row=1, col=2)
    fig.add_vline(x=20, line=dict(color=ORANGE, width=2, dash="dash"), row=1, col=2)
    fig.update_xaxes(title_text="trading days held", row=1, col=1)
    fig.update_yaxes(title_text="cumulative P&L (price units)", row=1, col=1)
    fig.update_xaxes(title_text="realised volatility (%)", row=1, col=2)
    fig.update_yaxes(title_text="P&L at expiry (price units)", row=1, col=2)
    fig.update_layout(title="Delta-hedged long call: gamma earns, theta pays, and the sign follows realised minus implied (synthetic, seeded)")
    show(fig, 500)
    """),
    md("""
    **What to see.** Left: theta (red) drains the position every day, gamma (green) adds a jagged gain that is larger
    when the market moves more; with realised vol above the 20 % paid, gamma wins and the black line ends above zero.
    The residual (grey) is small next to gamma (printed). Right: the middle half of 60 paths per volatility; the median
    crosses zero close to the implied volatility (the dashed orange line), with a wide band: a single path is mostly
    luck, the sign only shows on average.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. Selling volatility when it is dear  *(synthetic, seeded)*

    **Question.** Implied volatility usually exceeds the volatility that follows. Does the gap between today's implied
    vol and recent realised vol say when the premium is largest?

    **Setup.** Daily returns with a persistent volatility, and an implied vol that follows it with a 10 % mark-up and
    noise. `iv_minus_rv` is the signal (implied less the trailing 21-day realised vol, uses only the past).
    `variance_risk_premium` is how it is judged: implied variance less the variance of the next 21 days (this one looks
    forward; it is the yardstick, never the signal). Rows are sorted into fifths by the signal.
    """),
    code("""
    from commodities_quant.option_models import iv_minus_rv, variance_risk_premium

    rng = np.random.default_rng(15)
    n = 2520
    lv = np.zeros(n)
    for t in range(1, n):
        lv[t] = 0.985 * lv[t - 1] + 0.12 * rng.normal()
    dvol = 0.011 * np.exp(lv)
    idx = pd.bdate_range("2012-01-02", periods=n)
    rets = pd.Series(rng.normal(size=n) * dvol, index=idx)
    iv = pd.Series(1.10 * dvol * np.sqrt(252) * np.exp(0.06 * rng.normal(size=n)), index=idx)
    signal = iv_minus_rv(iv, rets, 21)
    vrp = variance_risk_premium(iv, rets, 21)
    both = pd.concat([signal.rename("signal"), vrp.rename("vrp")], axis=1).dropna()
    both["fifth"] = pd.qcut(both["signal"], 5, labels=False)
    by_fifth = both.groupby("fifth")["vrp"].mean()
    trades = both.iloc[::21]
    short_all = trades["vrp"]
    median_so_far = signal.expanding(252).median().reindex(trades.index)  # point in time: only the past
    short_sig = trades["vrp"].where(trades["signal"] > median_so_far, 0.0)
    print(f"RESULT vrp_mean {both['vrp'].mean():.4f}")
    print(f"RESULT vrp_top_minus_bottom {by_fifth.iloc[-1] - by_fifth.iloc[0]:.4f}")
    print(f"RESULT corr_signal_vrp {both['signal'].corr(both['vrp']):.2f}")
    print(f"RESULT trade_sharpe_all {short_all.mean() / short_all.std():.2f}")
    print(f"RESULT trade_sharpe_signal {short_sig.mean() / short_sig.std():.2f}")
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                             subplot_titles=("Premium by fifth of the signal", "Selling variance every 21 days"))
    fig.add_bar(x=[f"{i + 1}" for i in by_fifth.index], y=by_fifth.to_numpy(), marker_color=[GREY] * 4 + [BLUE],
                name="mean realised premium", row=1, col=1)
    fig.add_scatter(x=trades.index, y=short_all.cumsum(), name="always sell", mode="lines", line=dict(color=GREY, width=2.5), row=1, col=2)
    fig.add_scatter(x=trades.index, y=short_sig.cumsum(), name="sell only above its median so far", mode="lines",
                    line=dict(color=BLUE, width=3), row=1, col=2)
    fig.update_xaxes(title_text="fifth of iv - realised vol (1 = lowest)", row=1, col=1)
    fig.update_yaxes(title_text="implied var minus next-21-day var", row=1, col=1)
    fig.update_xaxes(title_text="Date", row=1, col=2)
    fig.update_yaxes(title_text="cumulative variance premium", row=1, col=2)
    fig.update_layout(title="The variance premium by signal fifth, and two ways to sell it (synthetic, seeded)")
    show(fig, 480)
    """),
    md("""
    **What to see.** Left: the mean premium rises from the lowest to the highest fifth of the signal: when implied sits
    far above recent realised, the options were dearer than what followed (the correlation with the premium is printed);
    nearly all of it sits in the top fifth.
    Right: selling every 21 days earns the premium (grey). Switching the selling off when the signal is below its median
    so far (blue) does *not* improve the ratio of mean to spread per trade here (both printed, about the same): the
    premium is positive in nearly every period of this sample, so the signal is better used to size the position than
    to turn it off. The mark-up and the noise are planted: real option markets carry the premium with sharp, rare
    losses that a smooth sample like this understates.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. A second American formula, and a SABR smile  *(synthetic, seeded)*

    **Question.** Two closed formulas price American options. On which side of the true price does each one err?

    **Setup.** `bjs_price` (Bjerksund and Stensland, 2002) values a simple exercise rule with two flat triggers. The best
    rule is worth at least as much, so this price is a lower bound: it may underprice, never overprice. `baw_price`
    has no such side. Both are compared with a binomial tree of 1000 steps for a put on a future at 100, at a rate of 5 %.
    `price_option(..., model=...)` calls any of them; the command is `commodities-quant price-option`.
    """),
    code("""
    from commodities_quant.option_models import bjs_price, price_option

    kp = np.linspace(70.0, 160.0, 19)
    GAPS = {}
    for vol, ten in ((0.30, 0.5), (0.30, 3.0)):
        ref = price_option(100.0, kp, ten, vol, 0.05, False, model="tree", steps=1000).price
        GAPS[ten] = {m: price_option(100.0, kp, ten, vol, 0.05, False, model=m).price - ref for m in ("bjs", "baw")}
    print(f"RESULT bjs_above_tree_max {max(g['bjs'].max() for g in GAPS.values()):.4f}")
    print(f"RESULT bjs_shortfall_half_year {-GAPS[0.5]['bjs'].min():.3f}")
    print(f"RESULT bjs_shortfall_three_years {-GAPS[3.0]['bjs'].min():.3f}")
    print(f"RESULT baw_excess_three_years {GAPS[3.0]['baw'].max():.3f}")
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.12, shared_yaxes=True,
                             subplot_titles=("Half a year to expiry", "Three years to expiry"))
    for c, gaps in enumerate(GAPS.values(), start=1):
        for (m, label), col in zip((("bjs", "Bjerksund-Stensland"), ("baw", "Barone-Adesi-Whaley")), (BLUE, ORANGE), strict=True):
            fig.add_scatter(x=kp, y=gaps[m], name=label, mode="lines+markers", line=dict(color=col, width=2.5),
                            showlegend=c == 1, row=1, col=c)
        fig.add_hline(y=0, line=dict(color="#191919", width=1, dash="dot"), row=1, col=c)
        fig.update_xaxes(title_text="strike (future at 100)", row=1, col=c)
    fig.update_yaxes(title_text="formula minus tree (price units)", row=1, col=1)
    fig.update_layout(title="American put: one formula errs only downwards, the other on both sides (synthetic, seeded)")
    show(fig, 480)
    """),
    md("""
    **What to see.** The blue line never rises above zero: Bjerksund-Stensland underprices, by almost nothing out of
    the money and more as the put gets close to being exercised at once (up to 0.3 at half a year; 0.5 at three years, at the
    highest strike shown; both printed).
    The orange line crosses zero at half a year and sits above it at three years (up to 0.3): Barone-Adesi-Whaley is
    closer for short expiries, but it can overprice. Use the tree when a long, volatile option matters.
    """),
    md("""
    ### How large the shortfall of the lower bound gets near the money

    The same gap, now as the worst case over calls and puts, three vols (15, 30, 60 %) and four rates (1, 1.75, 4 and
    9.5 %), for futures within 20 % of the strike.
    """),
    code("""
    from itertools import product

    money = np.exp(np.linspace(-np.log(1.2), np.log(1.2), 13))
    vol, rate = np.array(list(product((0.15, 0.30, 0.60), (0.01, 0.0175, 0.04, 0.095)))).T
    WORST = {}
    for ten in (0.5, 1.0, 3.0):
        gap = []
        for call in (True, False):
            args = (100.0 * money[:, None], 100.0, ten, vol, rate, call)
            pair = [price_option(*args, model="tree", steps=n).price for n in (300, 301)]  # their errors cancel
            gap.append(np.mean(pair, axis=0) - bjs_price(*args))
        WORST[ten] = np.max(gap, axis=(0, 2))  # per 100 of strike: per cent
        print(f"RESULT bjs_near_worst_{ten}y {WORST[ten].max():.3f}")
    """),
    code("""
    fig = go.Figure()
    for (ten, worst), col in zip(WORST.items(), (BLUE, ORANGE, GREEN), strict=True):
        fig.add_scatter(x=money, y=worst, name=f"{ten:g} year{'s' * (ten != 1)}", mode="lines+markers", line=dict(color=col, width=3))
    fig.update_xaxes(title_text="future / strike")
    fig.update_yaxes(title_text="largest shortfall (% of the strike)", rangemode="tozero")
    fig.update_layout(title="Bjerksund-Stensland falls further below the tree with time and away from the strike (synthetic, seeded)")
    show(fig, 440)
    """),
    md("""
    **What to see.** The shortfall grows with the expiry and with the distance from the strike, a little more on the right,
    where calls are in the money. At the limit of 20 % it reaches about 0.1 % of the strike at half a year, 0.2 % at one year and 0.7 % at three (printed). A finer scan
    of rates and expiries gives at most 0.16, 0.21 and 0.73 %, the numbers in the documentation of `bjs_price`.
    """),
    md("""
    ### A SABR smile and its wings

    `sabr_fit` matches three numbers (level, skew, vol of vol) to one expiry; `beta` is chosen by the user. The formula
    is an expansion, and far from the forward it can imply a negative density: a butterfly with a negative price. The fit
    is therefore checked beyond the quoted strikes, and the result names the strikes that fail. Here two expiries are
    fitted to quotes with a 1 % noise: a short one, and a long one with a high vol of vol.
    """),
    code("""
    from commodities_quant.option_models import sabr_density, sabr_fit, sabr_vol

    rng = np.random.default_rng(16)
    SMILES = {}
    for name, ten, nu, half in (("3 months", 0.25, 0.9, 0.25), ("5 years", 5.0, 0.90, 0.70)):
        quoted = 100.0 * np.exp(np.linspace(-half, half, 13))
        noisy = sabr_vol(100.0, quoted, ten, 0.28, 1.0, -0.3, nu) * (1 + rng.normal(0, 0.01, 13))
        with captured_logs() as log:  # the warning of the second fit
            fit = sabr_fit(100.0, quoted, ten, noisy, beta=1.0)
        SMILES[name] = (ten, quoted, noisy, fit)
        print(f"{name}: rho {fit.params.rho:+.2f}, nu {fit.params.nu:.2f}, rmse {fit.rmse:.4f}. {fit.note or 'No arbitrage found.'}")
    short, long = (s[3] for s in SMILES.values())
    close = np.linspace(95.0, 105.0, 11)  # strikes close to the money are enough when the quotes have no noise
    narrow = sabr_fit(100.0, close, 1.0, sabr_vol(100.0, close, 1.0, 0.40, 1.0, 0.5, 0.6), beta=1.0).params
    print(f"RESULT sabr_narrow_rho {narrow.rho:.4f}")
    print(f"RESULT sabr_narrow_nu {narrow.nu:.4f}")
    print(f"RESULT sabr_short_ok {short.butterfly_ok}")
    print(f"RESULT sabr_long_ok {long.butterfly_ok}")
    print(f"RESULT sabr_long_min_g {long.min_g:.3f}")
    print(f"RESULT sabr_long_fails_below {long.arbitrage[0][1]:.1f}")
    print(f"RESULT sabr_rmse_max {max(short.rmse, long.rmse):.4f}")
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                             subplot_titles=("Quotes and SABR fits", "Density factor (below zero: arbitrage)"))
    for (name, (ten, quoted, noisy, fit)), col in zip(SMILES.items(), (BLUE, ORANGE), strict=True):
        p, x = fit.params, np.log(quoted / 100.0)
        wide = 100.0 * np.exp(np.linspace(2.0 * x[0], 2.0 * x[-1], 300))
        smile = sabr_vol(100.0, wide, ten, p.alpha, p.beta, p.rho, p.nu)
        g = sabr_density(p, 100.0, wide, ten)
        fig.add_scatter(x=quoted, y=noisy * 100, name=f"quotes, {name}", mode="markers", marker=dict(color=col, size=8, opacity=0.55), row=1, col=1)
        fig.add_scatter(x=wide, y=smile * 100, name=f"SABR, {name}", mode="lines", line=dict(color=col, width=3), row=1, col=1)
        fig.add_scatter(x=wide, y=g, name=f"density, {name}", mode="lines", line=dict(color=col, width=3), showlegend=False, row=1, col=2)
        fig.add_scatter(x=wide, y=np.where(g < 0, g, np.nan), name="negative density", mode="lines", line=dict(color=RED, width=8),
                        opacity=0.5, showlegend=name == "5 years", row=1, col=2)
    fig.add_hline(y=0, line=dict(color="#191919", width=1, dash="dot"), row=1, col=2)
    for c in (1, 2):
        fig.update_xaxes(title_text="strike (future at 100, log scale)", type="log", tickvals=[25, 50, 100, 200, 400], row=1, col=c)
    fig.update_yaxes(title_text="implied volatility (%)", row=1, col=1)
    fig.update_yaxes(title_text="density against a flat smile", row=1, col=2)
    fig.update_layout(title="SABR fits both smiles; the long one allows arbitrage beyond its quotes (synthetic, seeded)")
    show(fig, 500)
    """),
    md("""
    **What to see.** Left: both curves follow their quotes to a fraction of a vol point (printed). Right: the short smile
    keeps a positive density everywhere. The long one drops below zero under about 45, and slightly above about 350.
    Both are outside the quotes (50 to 201), where nothing warns of it. The fit returns `butterfly_ok = False` and both
    stretches of strikes, and logs a warning; it does not repair the smile. Do not price those strikes with it.
    """),
    md("""
    ---
    ## 7. American quotes read as European  *(synthetic, seeded)*

    **Question.** CBOT grain options are American. What goes wrong when their premiums are turned into vols with Black-76?

    **Setup.** A chain of one-year premiums is priced with `baw_price` at a flat 20 % vol, for three rates. `implied_vols`
    then reads it twice: as European (`model="black76"`, the default) and as American (`model="baw"`). A correct reading
    gives back 20 % everywhere. The command is `commodities-quant iv chain.csv --model baw`.
    """),
    code("""
    from commodities_quant.options import implied_vols

    base, expiry = pd.Timestamp("2026-06-25"), pd.Timestamp("2027-06-25")
    strikes = np.linspace(1100.0, 1700.0, 25)
    READ = {}
    for rate in (0.02, 0.05, 0.08):
        chain = pd.DataFrame({"base_date": base, "underlying": "ZS", "contract": "ZSN27", "expiry": expiry,
                              "strike": np.tile(strikes, 2), "kind": np.repeat(["C", "P"], strikes.size), "forward": 1400.0})
        chain["price"] = baw_price(1400.0, chain["strike"], 1.0, 0.20, rate, chain["kind"] == "C")
        READ[rate] = {m: implied_vols(chain, rate=rate, model=m) for m in ("black76", "baw")}
        euro, amer = (READ[rate][m] for m in ("black76", "baw"))
        otm = euro["otm"]
        print(f"RESULT iv_gap_otm_{rate:.0%} {100 * (euro['iv'][otm] - 0.20).max():.2f}")
        print(f"RESULT iv_gap_itm_{rate:.0%} {100 * (euro['iv'][~otm] - 0.20).max():.2f}")
        print(f"RESULT iv_american_error_{rate:.0%} {(amer['iv'] - 0.20).abs().max():.1e}")
    """),
    code("""
    fig = psub.make_subplots(rows=1, cols=2, horizontal_spacing=0.12, shared_yaxes=True,
                             subplot_titles=("Out-of-the-money quotes", "In-the-money quotes"))
    for (rate, read), col in zip(READ.items(), (BLUE, ORANGE, GREEN), strict=True):
        for c, side in enumerate((True, False), start=1):
            rows = read["black76"][read["black76"]["otm"] == side].sort_values("strike")
            fig.add_scatter(x=rows["strike"], y=rows["iv"] * 100, name=f"rate {rate:.0%}", mode="lines+markers", line=dict(color=col, width=3),
                            showlegend=c == 1, row=1, col=c)
    for c in (1, 2):
        fig.add_hline(y=20, line=dict(color="#191919", width=1, dash="dot"), row=1, col=c)
        fig.update_xaxes(title_text="strike (future at 1400)", row=1, col=c)
    fig.update_yaxes(title_text="Black-76 implied volatility (%)", row=1, col=1)
    fig.update_layout(title="Black-76 reads the right to exercise early as extra volatility; the true vol is 20 % (synthetic, seeded)")
    show(fig, 460)
    """),
    md("""
    **What to see.** The dotted line is the true vol. Out of the money (left) Black-76 is close: at most 0.1, 0.3 and 0.6 vol
    points too high at rates of 2, 5 and 8 % (printed). In the money (right) the error grows to 1.1, 3.2 and 5.6 points,
    because there the right to exercise early is worth the most. The surfaces use the out-of-the-money quotes, so they move
    little; a table of all vols moves a lot. Read as American, every quote gives back 20 %. A premium at its intrinsic value
    would have no vol, because any low vol gives that price; none is here.
    """),
]

if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "14_option_models.ipynb")

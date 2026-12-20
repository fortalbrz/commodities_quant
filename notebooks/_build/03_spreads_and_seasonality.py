"""Generator of notebooks/03_spreads_and_seasonality.ipynb: spreads, seasonality and mean-reversion statistics (M2).

Run from the repo root::

    make nb-03
    uv run --group notebooks --all-extras python notebooks/_build/03_spreads_and_seasonality.py [--no-exec]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import ROOT, SETUP_CELL, build, code, md  # noqa: E402

CELLS = [
    md("""
    # Spreads, seasonality and mean reversion

    A spread is a **package** of futures held together: long one, short another, in fixed quantities. This notebook
    shows how `commodities_quant` turns spread metadata into a tradable series, how to read its seasonality without
    looking ahead, and how to test whether it mean-reverts.

    | # | Section | Module(s) |
    |---|---|---|
    | 1 | Units and conversion | `units` |
    | 2 | Spreads are metadata | `spreads` |
    | 3 | Board crush: depths 1-4 and a fixed package | `spreads` |
    | 4 | Brazil FOB premium: two exchanges, common dates | `spreads` |
    | 5 | Calendar spread | `spreads` |
    | 6 | Seasonal profiles, and the expanding (no look-ahead) mean | `seasonality` |
    | 7 | Half-life, ADF and Engle-Granger | `stats` |
    | 8 | The command line | `commodities-quant` |
    | 9 | Non-stop behaviour | everywhere |

    **Everything runs offline** on the seed histories in `data/curves/` (read only). Yahoo only serves contracts that
    are still listed, so the seed is short: the examples say where that limits them.
    """),
    code(SETUP_CELL),
    code("""
    import numpy as np

    from commodities_quant.storage import load_history

    HIST = {r: load_history(DATA / "curves" / f"{r.lower()}_curve_history.parquet")
            for r in ("ZS", "ZM", "ZL", "SOY", "CL", "RB", "HO")}
    pd.DataFrame({r: {"rows": len(h), "from": h["base_date"].min().date(), "to": h["base_date"].max().date(),
                      "contracts": h["contract"].nunique()} for r, h in HIST.items()}).T
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. Units and conversion

    **What.** A price unit is `currency/quantity`, e.g. `USc/lb` or `US$/st`. `price_factor(leg_unit, qty_unit, out)`
    is the number that turns one leg's price, times a quantity in `qty_unit`, into the spread's unit `out`.

    **Why.** Crush legs quote in three units (soybeans in cents per bushel, meal in dollars per short ton, oil in cents
    per pound). Getting a factor wrong by 100 or 2000 is the classic spread bug; the registry makes it data. Converting
    across currencies (BRL vs USD) is refused: there is no FX in this library.
    """),
    code("""
    from commodities_quant import UnitError
    from commodities_quant.units import parse_price_unit, price_factor, quantity_factor

    for leg, qty, out in (("USc/bu", "bu", "US$/bu"), ("US$/st", "lb", "US$/bu"), ("USc/lb", "lb", "US$/bu"),
                          ("US$/bbl", "gal", "US$/bbl"), ("USc/bu", "bu", "US$/t")):
        f = price_factor(parse_price_unit(leg), qty, parse_price_unit(out))
        print(f"1 {qty} of a {leg:8s} leg -> {f:.6g} x price in {out}")
    print(f"1 t = {quantity_factor('t', 'lb') / 60:.4f} bu of soybeans (60 lb a bushel)")
    try:
        price_factor(parse_price_unit("R$/sc"), "sc", parse_price_unit("US$/sc"))
    except UnitError as exc:
        print("UnitError:", exc)
    """),
    md("""
    **Takeaway.** A cents leg carries a 0.01 factor, mass and volume convert within their dimension, and a currency
    mismatch stops at load time instead of producing a number.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. Spreads are metadata

    **What.** Built-in spreads live in `spreads.toml`; `config.toml [spreads.<name>]` adds or overrides them. Each leg
    is a root, a signed quantity and its unit; the first leg (the **driver**) sets the roll cycle and roll dates. Each
    other leg holds the first of its listed months on or after the driver's delivery month.

    **Why.** A new spread is a table, not code. Every rule is checked when the table loads: unknown roots, unit
    mismatches, and a leg that would have to roll **before** the driver are `ConfigError`s.
    """),
    code("""
    from commodities_quant.spreads import load_spreads

    SPREADS = load_spreads()
    with pd.option_context("display.max_colwidth", None):
        display(pd.DataFrame([
            {"name": s.name, "unit": s.unit,
             "legs": ", ".join(f"{l.qty:+g} {l.unit} {l.root}" for l in s.legs),
             "coefficients": ", ".join(f"{c:+.6g}" for c in s.coefficients),
             "cycle": "".join("FGHJKMNQUVXZ"[m - 1] for m in s.driver.roll_cycle)}
            for s in SPREADS.values()]).set_index("name"))
    for name, driver in (("crush", "ZSF27"), ("crush", "ZSQ27"), ("fob_premium", "SOYK27"), ("crack321", "CLG27")):
        print(f"{name:12s} {driver} -> {SPREADS[name].package(driver)}")
    """),
    md("""
    **Takeaway.** The crush holds the ZS listing (FHKNQUX), and meal and oil list every one of those months, so each
    package is one delivery month across the three legs. The coefficients turn each leg's quoted price into the spread
    unit, so the value is `sum(coefficient x price)`.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. Board crush: depths 1-4 and a fixed package

    **What.** `spread_series(histories, spread, depth)` returns, per common date, the booked package, its `value` and
    the tradable `pnl` of that package since the previous row. `depth=1` holds the front package, `depth=2` the next,
    ... `contracts=(...)` books one fixed package on every row instead.

    **Why.** The pnl of row `t` always refers to the contracts held over `(t_prev, t]`, so it is what a trader holding
    the package would have earned: no roll gap is booked as profit.
    """),
    code("""
    from commodities_quant.spreads import spread_series

    CRUSH = SPREADS["crush"]
    with captured_logs() as logs:
        by_depth = {d: spread_series(HIST, CRUSH, depth=d) for d in (1, 2, 3, 4)}
        fixed = spread_series(HIST, CRUSH, contracts=("ZSN27", "ZMN27", "ZLN27"))
    print("\\n".join(logs))
    pd.DataFrame({f"depth {d}": {"rows": len(s), "NaN pnl": int(s["pnl"].iloc[1:].isna().sum()),
                                 "rolls": int(s["rolled"].sum()), "last package": s["contract_1"].iloc[-1]}
                  for d, s in by_depth.items()}).T
    """),
    md("""
    Depths 1-3 are mostly NaN on the seed: the meal and oil contracts they held have expired, and Yahoo no longer
    serves them. NaN is what a missing booked price gives, never a filled value. Depth 4 and the fixed N27 package are
    complete.
    """),
    code("""
    fig = go.Figure()
    d4 = by_depth[4]
    fig.add_scatter(x=d4["base_date"], y=d4["value"], name="depth 4 (rolling)", mode="lines")
    fig.add_scatter(x=fixed["base_date"], y=fixed["value"], name="fixed ZSN27/ZMN27/ZLN27", mode="lines")
    for d in d4.loc[d4["rolled"], "base_date"]:
        fig.add_vline(x=d, line=dict(color="#bbbbbb", width=1))
    fig.update_layout(title="Soybean board crush (grey lines: roll dates of the depth-4 package)",
                      yaxis_title=CRUSH.unit)
    show(fig)
    print(f"depth-4 value range: {d4['value'].min():.2f}..{d4['value'].max():.2f} {CRUSH.unit}")
    d4[d4["rolled"]][["base_date", "value", "pnl", "contract_1", "contract_2", "contract_3"]]
    """),
    md("""
    **Takeaway.** The board crush is the gross margin per bushel crushed (here between about 1.4 and 2.6 US$/bu). On
    a roll date the row still books the old package (its pnl is that package's change); the next row books the new
    one.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. Brazil FOB premium: two exchanges, common dates

    **What.** `fob_premium` is SOY (FOB Santos, B3, US$/t) minus CBOT soybeans converted to US$/t (36.7437 bu per
    tonne). Its legs trade on different calendars.

    **Why.** Rows are the dates on which **both** legs priced. The pnl of a row spans any date on which only one
    exchange traded, so no move is lost and none is counted twice.
    """),
    code("""
    FOB = SPREADS["fob_premium"]
    with captured_logs() as logs:
        fob = spread_series(HIST, FOB)
    print("\\n".join(logs))
    soy_days = set(HIST["SOY"]["base_date"]); zs_days = set(HIST["ZS"]["base_date"])
    print(f"{len(fob)} rows; SOY-only dates in range: "
          f"{len({d for d in soy_days - zs_days if d >= fob['base_date'].min()})}, "
          f"ZS-only: {len({d for d in zs_days - soy_days if d >= fob['base_date'].min()})}")
    fig = go.Figure()
    fig.add_scatter(x=fob["base_date"], y=fob["value"], mode="lines", name="FOB premium")
    fig.add_hline(y=0, line=dict(color="#999999", width=1))
    fig.update_layout(title="Santos FOB minus CBOT soybeans (SOY drives, H/K/X)", yaxis_title=FOB.unit)
    show(fig, height=420)
    fob.tail(3)
    """),
    md("""
    **Takeaway.** Santos traded at a discount to Chicago for most of the sample. One-exchange holidays are absorbed
    into the next common row's pnl.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. Calendar spread

    **What.** `calendar_spread(history, spec, near, far)` is long the `near` contract and short the `far` one of the
    same root, in the root's own unit; it is a two-leg spread built on the fly (the second leg has an `offset`).
    """),
    code("""
    from commodities_quant.instruments import load_instruments
    from commodities_quant.spreads import calendar_spread

    ZS = load_instruments()["ZS"]
    window = HIST["ZS"][(HIST["ZS"]["base_date"] >= "2026-06-05") & (HIST["ZS"]["base_date"] <= "2026-10-09")]
    cal = calendar_spread(window, ZS, near=1, far=2)
    print(f"{len(cal)} rows, {int(cal['rolled'].sum())} rolls, NaN pnl: {int(cal['pnl'].iloc[1:].isna().sum())}")
    cal[cal["rolled"] | cal["rolled"].shift(1, fill_value=False)][["base_date", "value", "pnl", "contract_1", "contract_2"]]
    """),
    md("""
    **Takeaway.** Front minus second ZS; on each roll the pair moves one step along the cycle.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. Seasonal profiles, and the expanding mean

    **What.** `seasonal_profile(increments, by)` sums the increments per (year, bucket), then describes those sums
    across years: mean, median, std, quartiles and the hit rate (share of positive years). `expanding_seasonal` gives,
    on each date, the mean of **earlier years only**.

    **Why.** A profile over all years uses the future when it is read as a signal on a past date. The expanding mean is
    the honest one; it needs `min_years` of history before it says anything.
    """),
    code("""
    from commodities_quant.continuous import continuous_series
    from commodities_quant.seasonality import expanding_seasonal, seasonal_profile

    zs = continuous_series(HIST["ZS"], ZS).set_index("base_date")
    logret = pd.Series(np.log1p(zs["ret"].to_numpy()), index=zs.index)
    seasonal_profile(logret, by="month").round(4)
    """),
    md("""
    Two seed years are not a seasonal study: every month has one or two observations. The mechanics show better on a
    synthetic series with a planted seasonal (+2 % every January, -1 % every July, plus 0.2 % daily noise, about 0.9 % a month) over 15 years.
    """),
    code("""
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2010-01-01", "2024-12-31")
    month = days.month.to_numpy()
    planted = np.where(month == 1, 0.02, np.where(month == 7, -0.01, 0.0))
    n_in_month = pd.Series(1, index=days).groupby([days.year, days.month]).transform("size").to_numpy()
    synth = pd.Series(planted / n_in_month + rng.normal(0, 0.002, len(days)), index=days)
    prof = seasonal_profile(synth, by="month")
    exp = expanding_seasonal(synth, by="month", min_years=3)
    jan = exp[(exp.index.month == 1)].groupby(exp[(exp.index.month == 1)].index.year).first()
    fig = go.Figure()
    fig.add_bar(x=prof.index, y=prof["mean"] * 100, name="full-sample mean")
    fig.add_scatter(x=prof.index, y=prof["median"] * 100, mode="markers", name="median")
    fig.update_layout(title="Synthetic monthly profile (planted +2 % Jan, -1 % Jul)", yaxis_title="% per month",
                      xaxis=dict(tickmode="linear"))
    show(fig, height=400)
    print("January expanding mean known at the start of each year (%):")
    print((jan * 100).round(2).to_string())
    """),
    md("""
    **Takeaway.** The full-sample profile recovers the planted months. The expanding mean is NaN for the first three
    years, then uses on each date only the years before it: it starts below +2 % (this seed drew negative noise in
    the early Januaries) and climbs toward it as years accumulate. Small samples mislead; the expanding mean shows by
    how much.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 7. Half-life, ADF and Engle-Granger

    **What.** `half_life(x)` fits `dx_t = a + b x_{t-1}` and returns `-ln 2 / ln(1 + b)` rows; it is vectorised over
    columns and runs on the GPU when one is usable. `adf` and `engle_granger` need the `stats` extra (statsmodels).

    **Why.** A spread worth trading on mean reversion should revert in a horizon you can hold. Engle-Granger also
    gives the hedge ratio the market implies, to compare with the physical one (36.7437 bu per tonne).
    """),
    code("""
    from commodities_quant import gpu_available
    from commodities_quant.stats import adf, engle_granger, half_life

    s = fob.set_index("base_date")
    soy_t = s["price_1"]
    zs_t = s["price_2"] * 0.01 * 36.7437  # USc/bu -> US$/t
    print(f"half-life of the FOB premium: {half_life(s['value']):.1f} rows (GPU usable: {gpu_available()})")
    a = adf(s["value"])
    print(f"ADF on the premium: stat {a.stat:.2f}, p {a.pvalue:.3f}, 5 % critical {a.critical['5%']:.2f}")
    eg = engle_granger(soy_t, zs_t)
    print(f"Engle-Granger SOY on ZS (US$/t): beta {eg.beta:.3f}, p {eg.pvalue:.3f}, residual half-life {eg.half_life:.1f}")
    """),
    md("""
    The premium's rows straddle contract rolls, so these numbers mix packages; treat them as a demonstration of the
    calls on 18 months of data, not as a finding. The same calls take a DataFrame of many spreads at once:
    """),
    code("""
    rng = np.random.default_rng(1)
    many = np.zeros((2_000, 4))
    for t in range(1, 2_000):
        many[t] = np.array([0.5, 0.8, 0.95, 1.0]) * many[t - 1] + rng.normal(0, 1, 4)
    print(half_life(pd.DataFrame(many, columns=["phi 0.5", "phi 0.8", "phi 0.95", "random walk"])).round(1))
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 8. The command line

    **What.** `commodities-quant spreads` lists the spreads; `spread NAME [--depth N]` writes
    `data_dir/spreads/<name>_c<depth>.parquet` (or `--output`); `seasonal TARGET [--by month|week|dayofyear]` prints
    the profile of a spread's pnl or of a root's front log returns. Exit codes: `0` done, `1` no data, `2` bad
    arguments.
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


    cli("spreads")
    cli("spread", "crack321", "--output", str(TMP / "crack.parquet"))
    cli("spread", "crush", "--depth", "0")
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 9. Non-stop behaviour

    **What.** A leg with no history gives an empty frame (logged); a missing booked price gives NaN value and pnl
    (logged, never filled). Only bad inputs raise: a fixed package of the wrong length or root, or `near >= far`.
    """),
    code("""
    from commodities_quant import ContractError

    with captured_logs() as logs:
        empty = spread_series({**HIST, "ZL": None}, CRUSH)
    print("\\n".join(logs))
    print("empty frame, columns kept:", empty.empty, list(empty.columns)[:5])
    for bad in (lambda: spread_series(HIST, CRUSH, contracts=("ZSN27", "ZMN27")),
                lambda: calendar_spread(window, ZS, near=2, far=2)):
        try:
            bad()
        except ContractError as exc:
            print("ContractError:", exc)
    """),
    md("""
    **Takeaway.** A missing leg never stops a batch of spreads; the log says which root was missing.
    """),
]


if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "03_spreads_and_seasonality.ipynb")

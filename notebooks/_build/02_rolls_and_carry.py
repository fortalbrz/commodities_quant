"""Generator of notebooks/02_rolls_and_carry.ipynb: roll schedules, continuous series and roll yield (M1b).

Run from the repo root::

    make nb-02
    uv run --group notebooks --all-extras python notebooks/_build/02_rolls_and_carry.py [--no-exec]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import ROOT, SETUP_CELL, build, code, md  # noqa: E402

CELLS = [
    md("""
    # Rolls, continuous series and roll yield

    A futures position has to be rolled: before its contract enters delivery it is closed and the next one is bought.
    This notebook shows how `commodities_quant` decides **when** to roll, what a **continuous series** of the rolled
    position looks like, and what the curve pays (or costs) for rolling: the **roll yield**.

    | # | Section | Module(s) |
    |---|---|---|
    | 1 | Roll rules are metadata; the 2027 roll calendar | `contracts`, `instruments` |
    | 2 | The held contract around a roll | `rolls` |
    | 3 | ZS continuous series on the seed data | `continuous` |
    | 4 | Why `ret`, and not the adjusted levels | `continuous` |
    | 5 | Roll yield, and a user-defined roll cycle | `carry` |
    | 6 | The command line | `commodities-quant` |
    | 7 | Non-stop behaviour | everywhere |

    **Everything runs offline** on the seed history in `data/curves/` (read only); anything written goes to a scratch
    directory. Nothing here is specific to soybeans: every function takes any `ContractSpec`.
    """),
    code(SETUP_CELL),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. Roll rules are metadata

    **What.** Each instrument may carry a `roll` rule in `instruments.toml` (or `config.toml`): either an expiry-style
    rule (`business_days_before_month_end`, `business_days_before`, `day_of_month`) or `before_expiry = n` sessions.
    Without one, the default is five sessions before expiry. `roll_months` optionally restricts which listed months the
    position holds.

    **Why.** Grains and softs must leave before **first notice day** (end of the month before delivery), long before
    the last trading day; energy can stay until a few sessions before expiry. The rule is data, checked at load time:
    a roll that falls after its expiry is a `ConfigError`.
    """),
    code("""
    from commodities_quant.contracts import DEFAULT_ROLL
    from commodities_quant.instruments import load_instruments
    from commodities_quant.rolls import held_contract, roll_schedule

    SPECS = load_instruments()
    US = [r for r, s in SPECS.items() if s.calendar != "b3"]


    def rule_text(spec) -> str:
        r = spec.roll
        if r.before_expiry is not None:
            return f"{r.before_expiry} sessions before expiry" + (" (default)" if r == DEFAULT_ROLL else "")
        e = r.rule
        return f"{e.kind}(n={e.n}, month_offset={e.month_offset})"


    with pd.option_context("display.max_colwidth", None):
        display(pd.DataFrame(
            {"root": US, "name": [SPECS[r].name for r in US], "roll rule": [rule_text(SPECS[r]) for r in US],
             "cycle": ["".join("FGHJKMNQUVXZ"[m - 1] for m in SPECS[r].roll_cycle) for r in US]}
        ).set_index("root"))
    """),
    code("""
    rows = []
    for r in US:
        spec = SPECS[r]
        for c in roll_schedule(spec, dt.date(2027, 1, 1), dt.date(2027, 12, 31))["contract"]:
            expiry, roll = spec.maturity(c), spec.roll_date(c)
            rows.append({"root": r, "contract": c, "roll": roll, "last trade": expiry,
                         "calendar days before": (expiry - roll).days})
    calendar = pd.DataFrame(rows)
    calendar[calendar["root"].isin(["ZS", "KC", "CL", "GC"])].groupby("root").head(4).set_index(["root", "contract"])
    """),
    md("""
    **Takeaway.** ZS, ZC, ZW, ZM, ZL and GC roll on the fifth-last session of the month before delivery, KC on the
    tenth-last, CL and NG five sessions before their last trading day.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. The held contract around a roll

    **What.** `held_contract(spec, day, depth)` is the contract the position holds **after the close** of `day`: the
    first cycle contract whose roll date is after `day` (`depth=1`), or the one after it (`depth=2`), ...

    **Why.** Roll dates come from the calendar alone, never from prices, so the schedule cannot peek at the future.
    """),
    code("""
    ZS = SPECS["ZS"]
    roll = ZS.roll_date("ZSN27")
    days = pd.bdate_range(roll - dt.timedelta(days=4), roll + dt.timedelta(days=4)).date
    pd.DataFrame({"day": days,
                  "front (depth 1)": [held_contract(ZS, d) for d in days],
                  "second (depth 2)": [held_contract(ZS, d, depth=2) for d in days],
                  "roll day": [d == roll for d in days]}).set_index("day")
    """),
    md("""
    **Takeaway.** On ZSN27's roll date (2027-06-24) the position closes ZSN27 at the settle and holds ZSQ27 from then on.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. ZS continuous series on the seed data

    **What.** `continuous_series(history, spec, depth=1)` returns one row per date with the contract **booked** over
    `(t_prev, t]`, its `price`, its own return `ret` and a `rolled` flag on the roll date. `ratio_adjusted` and
    `difference_adjusted` are back-adjusted levels anchored at the last price, for charts.

    **Why.** A return across a roll must be the return of **one** contract; stitching raw front prices would book the
    price gap between two contracts as profit or loss.
    """),
    code("""
    from commodities_quant.continuous import continuous_series
    from commodities_quant.storage import load_history

    seed = load_history(DATA / "curves" / "zs_curve_history.parquet")
    with captured_logs() as logs:
        cont = continuous_series(seed, ZS)
    print("\\n".join(logs))
    print(f"{len(cont)} rows {cont['base_date'].min().date()}..{cont['base_date'].max().date()}, "
          f"{int(cont['rolled'].sum())} rolls")
    cont[cont["rolled"]].tail(6)
    """),
    md("""
    The seed lacks the front contract on 8 dates (only deferred contracts were stored). Each gap gives a NaN return and,
    by design, breaks the adjusted chain: every adjusted level **before** the last gap is NaN, because nothing is
    filled. To look at the adjustment, take the longest gap-free stretch, 2026-06-05..2026-10-09 (three rolls).
    """),
    code("""
    window = seed[(seed["base_date"] >= "2026-06-05") & (seed["base_date"] <= "2026-10-09")]
    part = continuous_series(window, ZS)
    print("NaN returns in the window:", int(part["ret"].iloc[1:].isna().sum()))
    fig = go.Figure()
    fig.add_scatter(x=part["base_date"], y=part["price"], name="held contract (raw)", mode="lines")
    fig.add_scatter(x=part["base_date"], y=part["ratio_adjusted"], name="ratio adjusted", mode="lines")
    fig.add_scatter(x=part["base_date"], y=part["difference_adjusted"], name="difference adjusted", mode="lines",
                    line=dict(dash="dot"))
    for d in part.loc[part["rolled"], "base_date"]:
        fig.add_vline(x=d, line=dict(color="#bbbbbb", width=1))
    fig.update_layout(title="ZS front continuous series, 2026-06-05..2026-10-09 (grey lines: roll dates)",
                      yaxis_title=f"{ZS.unit}")
    show(fig)
    """),
    md("""
    **Takeaway.** The raw series jumps at each roll (the price gap between two contracts); the adjusted ones do not,
    and they meet the raw price on the last day, where they are anchored.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. Why `ret`, and not the adjusted levels

    **What.** Recompute the series with data only up to an earlier date and compare.

    **Why.** Adjusted levels are anchored at the **last** price: every new day (and every roll) rewrites the whole past.
    A signal computed from adjusted levels on a past date would use prices from after that date. `ret` never changes.
    """),
    code("""
    cut = pd.Timestamp("2026-08-14")  # before the 2026-08-25 roll
    then = continuous_series(window[window["base_date"] <= cut], ZS)
    both = then.merge(part, on="base_date", suffixes=("_then", "_now")).iloc[1:]
    print(f"{len(both)} common dates up to {cut.date()}")
    print("max |ret then - ret now|            :", float((both["ret_then"] - both["ret_now"]).abs().max()))
    gap = (both["ratio_adjusted_then"] - both["ratio_adjusted_now"]).abs()
    print(f"max |ratio level then - level now| : {gap.max():.2f} {ZS.unit}")
    """),
    md("""
    **Takeaway.** Returns are identical with or without the later data; adjusted levels are not. Use `ret` for P&L and
    signals; use adjusted levels only to look at.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. Roll yield, and a user-defined roll cycle

    **What.** `roll_yield(history, spec, near=1, far=2)` gives `ln(F_near / F_far) * 365.25 / days` per date, with
    `near` and `far` following the held cycle. Positive means backwardation: rolling forward buys cheaper. A missing
    price gives a NaN row.

    **Why.** The roll yield is the carry a long position earns (or pays) from the shape of the curve alone.
    """),
    code("""
    from commodities_quant.carry import roll_yield

    with captured_logs() as logs:
        carry = roll_yield(seed, ZS)
    print("\\n".join(logs))
    fig = go.Figure()
    fig.add_scatter(x=carry["base_date"], y=carry["roll_yield"] * 100, mode="lines", name="front/second")
    fig.add_hline(y=0, line=dict(color="#999999", width=1))
    fig.update_layout(title="ZS annualised roll yield, front vs second held contract", yaxis_title="% a year")
    show(fig, height=420)
    carry.dropna().tail(3)
    """),
    md("""
    The early seed dates hold only ZSN25 and ZSX25, not the front pair, so those rows are NaN rather than silently
    using other contracts.

    A user can hold only some months, e.g. July and November soybeans (the crop-year pair), with one line of
    `config.toml`: `[instruments.ZS] roll_months = "NX"`.
    """),
    code("""
    NX = load_instruments({"ZS": {"roll_months": "NX"}})["ZS"]
    print(roll_schedule(NX, dt.date(2025, 6, 1), dt.date(2026, 12, 31)).to_string(index=False))
    nx = continuous_series(seed, NX)
    print(nx.loc[nx["rolled"], ["base_date", "contract"]].to_string(index=False))
    roll_yield(seed, NX).dropna().tail(3)
    """),
    md("""
    **Takeaway.** The cycle is metadata too: the same functions hold N/X only, and the roll yield is then measured
    between July and November.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. The command line

    **What.** `commodities-quant continuous ROOT [--depth N]` and `commodities-quant carry ROOT [--near 1 --far 2]` read
    the stored history (or `--input`) and write `data_dir/continuous/<root>_c<depth>.parquet` and
    `data_dir/carry/<root>_carry.parquet` (or `--output`). Exit codes as before: `0` written, `1` no data or nothing
    usable, `2` bad arguments.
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


    src = str(DATA / "curves" / "zs_curve_history.parquet")
    cli("continuous", "ZS", "--input", src, "--output", str(TMP / "zs_c1.parquet"))
    cli("carry", "ZS", "--input", src, "--output", str(TMP / "zs_carry.parquet"))
    cli("continuous", "ZS", "--depth", "0", "--input", src)
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 7. Non-stop behaviour

    **What.** Missing prices give NaN rows (logged, never filled), rows of other roots are dropped (logged), backfilled
    rows are ignored (their levels embed look-ahead). Only a programming error, such as `depth=0`, raises.
    """),
    code("""
    from commodities_quant import ContractError
    from commodities_quant.backfill import backfill_history

    mixed = pd.concat([seed, seed.assign(contract=seed["contract"].str.replace("ZS", "ZC"))], ignore_index=True)
    with captured_logs() as logs:
        same = continuous_series(mixed, ZS)
        filled = continuous_series(backfill_history(seed, ZS), ZS)
    print("\\n".join(logs))
    print("other roots change nothing   :", same.equals(cont))
    print("backfilled rows change nothing:", filled[["contract", "ret"]].dropna().equals(cont[["contract", "ret"]].dropna()))
    try:
        continuous_series(seed, ZS, depth=0)
    except ContractError as exc:
        print("ContractError:", exc)
    """),
    md("""
    **Takeaway.** Bad or foreign rows never stop the batch and never leak into the series; the log says what was
    skipped and why.
    """),
]


if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "02_rolls_and_carry.ipynb")

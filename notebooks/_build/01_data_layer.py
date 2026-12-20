"""Generator of notebooks/01_data_layer.ipynb: a runnable tour of the free data layer (M1a).

Run from the repo root::

    make nb-01
    uv run --group notebooks --all-extras python notebooks/_build/01_data_layer.py [--no-exec]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import ROOT, SETUP_CELL, build, code, md  # noqa: E402

CELLS = [
    md("""
    # The free data layer: instruments, providers, curves and backfill

    This notebook walks through the data layer of `commodities_quant` in the order the data flows. **Nothing in it is
    specific to soybeans**: every product is metadata (`instruments.toml`, extendable from `config.toml`), and soybeans
    (`ZS`) are only the first worked example.

    | # | Section | Module(s) |
    |---|---|---|
    | 1 | Instruments as metadata: listing months, expiry rules, symbols | `instruments`, `contracts` |
    | 2 | `config.toml` and a user-defined instrument | `config` |
    | 3 | Parquet storage, schema validation, merge | `storage` |
    | 4 | Providers: Yahoo, B3, B3 mirror, CSV drop | `providers.*` |
    | 5 | Priority fetch across providers | `fetch` |
    | 6 | Curve service on any history source | `curves` |
    | 7 | Proxy backfill into constant positions | `backfill` |
    | 8 | The command line | `commodities-quant` |
    | 9 | Non-stop behaviour | everywhere |

    **Everything runs offline.** Network examples use the canned fixtures in `tests/fixtures/` behind a fake HTTP
    session; the seed data in `data/` is only read, and anything written goes to a scratch directory. Live variants sit
    behind `LIVE` (export `NOTEBOOK_LIVE=1` to enable them).
    """),
    code(SETUP_CELL),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. Instruments are metadata

    **What.** `load_instruments()` reads the built-in `instruments.toml` and returns one frozen `ContractSpec` per root:
    exchange, holiday calendar, listed delivery months, a parametric expiry rule, unit, currency, provider symbol
    templates and the provider priority list.

    **Why.** Adding coffee, corn or crude is a table entry, not code. The same functions (maturity, listing, symbols,
    backfill) serve every root.
    """),
    code("""
    from commodities_quant.contracts import MONTH_CODES, listed_contracts
    from commodities_quant.instruments import get_spec, load_instruments

    SPECS = load_instruments()
    pd.DataFrame(
        [
            {
                "root": s.root,
                "name": s.name,
                "exchange": s.exchange,
                "calendar": s.calendar,
                "months": "".join(MONTH_CODES[m] for m in s.months),
                "unit": s.unit,
                "expiry rule": s.expiry_rule.kind,
                "providers": ", ".join(s.providers),
                "backfill": s.backfill,
            }
            for s in sorted(SPECS.values(), key=lambda s: s.root)
        ]
    )
    """),
    code("""
    ZS = get_spec(SPECS, "zs")  # case-insensitive
    print(ZS.expiry_rule)
    print("ZSF27 expires", ZS.maturity("ZSF27"), "| Yahoo symbol", ZS.symbol("yahoo", "ZSF27"))
    print("parsed back :", ZS.parse_symbol("yahoo", "ZSF27.CBT"))
    print("listed on 2026-12-07:", listed_contracts(dt.date(2026, 12, 7), 8, ZS))
    """),
    md("""
    The same call gives the next expiries of every starter product. Each rule was checked against published exchange
    calendars (see the sources cited in `instruments.toml`).
    """),
    code("""
    base = dt.date(2026, 12, 7)
    pd.DataFrame(
        {root: [f"{c} {spec.maturity(c)}" for c in listed_contracts(base, 4, spec)] for root, spec in sorted(SPECS.items())},
        index=["1st", "2nd", "3rd", "4th"],
    ).T
    """),
    md("""
    **Takeaway.** A root is a row of metadata. Maturities, listings and symbols are computed from it, never hard-coded.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. `config.toml` and a user-defined instrument

    **What.** `load_settings(path)` resolves the data directory, the device and provider options, and merges an
    `[instruments.<ROOT>]` table over the built-ins: a new root, or a few keys overriding a built-in one.

    **Why.** A product the package does not ship (here rough rice, `ZR`) becomes usable everywhere (fetch, curves,
    backfill, CLI) without touching the package.
    """),
    code("""
    from commodities_quant.config import load_settings

    cfg = TMP / "config.toml"
    cfg.write_text(
        '''
    data_dir = "data"            # relative to this file

    [instruments.ZR]
    name = "Rough rice"
    exchange = "CBOT"
    calendar = "us"
    months = "FHKNUX"
    unit = "US$/cwt"
    expiry = { rule = "business_days_before", day = 15, n = 1 }
    symbols = { yahoo = "{root}{month}{yy}.CBT" }
    providers = ["yahoo"]

    [instruments.KC]
    providers = ["yahoo", "csv"]  # override one key of a built-in
    ''',
        encoding="utf-8",
    )
    settings = load_settings(cfg)
    ZR = settings.spec("ZR")
    print(scrub(f"data_dir    : {settings.data_dir}"))
    print(f"ZR          : {ZR.name}, months {''.join(MONTH_CODES[m] for m in ZR.months)}, {ZR.unit}")
    print(f"ZRF27       : expires {ZR.maturity('ZRF27')}, Yahoo symbol {ZR.symbol('yahoo', 'ZRF27')}")
    print(f"KC providers: {settings.spec('KC').providers}")
    print(scrub(f"ZR history  : {settings.history_path('ZR')}"))
    """),
    md("""
    **Takeaway.** Configuration is data too, validated on load: a bad key raises `ConfigError` with the offending name.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. Storage

    **What.** One long parquet per root, `HISTORY_COLUMNS = (base_date, contract, maturity, last_price)`, written
    atomically after a schema check. `merge_history(old, new, prefer=...)` decides who wins on a
    `(base_date, contract)` conflict.

    **Why.** Re-running a fetch must be idempotent, and an unreadable file must never be overwritten by a partial one.
    """),
    code("""
    from commodities_quant.storage import load_history, merge_history, save_history

    seed = load_history(DATA / "curves" / "zs_curve_history.parquet")
    print(f"seed ZS history: {len(seed):,} rows, {seed['base_date'].min().date()}..{seed['base_date'].max().date()}, "
          f"{seed['contract'].nunique()} contracts")
    print(seed.dtypes.to_string())

    old = seed[seed["base_date"] == seed["base_date"].max()].head(2)
    new = old.assign(last_price=old["last_price"] + 1)
    print("prefer new:", merge_history(old, new)["last_price"].tolist())
    print("prefer old:", merge_history(old, new, prefer="old")["last_price"].tolist())

    path = TMP / "zs.parquet"
    print("saved:", save_history(old, path), "| reloaded rows:", len(load_history(path)))
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. Providers

    **What.** A provider turns a `ContractSpec` and a date range into history rows:
    `curve_history(spec, start, end)`. Four are free:

    | name | source | needs |
    |---|---|---|
    | `yahoo` | Yahoo chart API, one series per contract | a `yahoo` symbol template |
    | `b3` | B3 daily settlement file (all B3 futures) | a `b3` symbol template |
    | `b3_mirror` | a B3 cross-listing converted to the CME contract (`SJC` -> `ZS`) | a `mirror` table |
    | `csv` | a file you drop in (any vendor export) | nothing |

    **Why.** A provider without what it needs for a root logs one warning and returns nothing; it never guesses.
    Below, the HTTP session is a fake that serves the canned fixtures.
    """),
    code("""
    import json

    from commodities_quant.providers import B3MirrorProvider, B3Provider, CsvProvider, YahooProvider


    class Response:
        def __init__(self, status: int, payload=None, content: bytes = b""):
            self.status_code, self._payload, self.content = status, payload, content
            self.text = json.dumps(payload) if payload is not None else ""

        def json(self):
            return self._payload


    class YahooFixtures:
        \"\"\"Serves the canned ZSF27 chart; any other symbol is a Yahoo 404.\"\"\"

        def get(self, url, **_):
            if "ZSF27" in url:
                return Response(200, json.loads((FIX / "yahoo_zsf27_chart.json").read_text()))
            return Response(404, json.loads((FIX / "yahoo_not_found.json").read_text()))


    class B3Fixtures:
        \"\"\"Serves the canned 2026-12-04 settlement file through B3's two-step download.\"\"\"

        def get(self, url, params=None, **_):
            if url.endswith("requestname"):
                return Response(200, {"token": params["date"]}) if params["date"] == "2026-12-04" else Response(400, {})
            return Response(200, content=(FIX / "b3_trade_information_20261204.csv").read_bytes())


    yahoo = YahooProvider(session=YahooFixtures(), sleep=lambda s: None)
    zsf27 = yahoo.history("ZSF27", ZS)
    print(f"Yahoo ZSF27: {len(zsf27)} closes, last {zsf27.index[-1].date()} = {zsf27.iloc[-1]:.2f} {ZS.unit}")
    """),
    code("""
    b3 = B3Provider(session=B3Fixtures(), sleep=lambda s: None, pause=0)
    day = dt.date(2026, 12, 4)
    for root in ("SJC", "SOY"):
        frame = b3.day(day, SPECS[root])
        print(f"B3 {root}: {len(frame)} contracts in {SPECS[root].unit}, front {frame.iloc[0]['contract']} = {frame.iloc[0]['last_price']}")

    mirror = B3MirrorProvider(b3=b3)
    mirrored = mirror.curve_history(ZS, day, day)
    print(f"\\nSJC -> ZS mirror (factor {ZS.mirror.factor}, tick {ZS.mirror.tick}):")
    mirrored.head(4)
    """),
    code("""
    drop = TMP / "kc_vendor.csv"
    drop.write_text(
        "base_date,contract,maturity,last_price\\n"
        "2026-12-04,KCH27,2027-03-19,355.10\\n"
        "2026-12-04,KCK27,2027-05-18,348.40\\n",
        encoding="utf-8",
    )
    CsvProvider(drop).curve_history(SPECS["KC"], day, day)  # maturities are recomputed from the KC spec
    """),
    code("""
    # Live: the same provider against Yahoo (any configured root). Off unless NOTEBOOK_LIVE=1.
    if LIVE:
        live = YahooProvider()
        for root in ("ZS", "KC", "CL"):
            spec = SPECS[root]
            code_ = listed_contracts(dt.date.today(), 1, spec)[0]
            series = live.history(code_, spec)
            print(root, code_, "->", f"{series.iloc[-1]:.2f} {spec.unit}" if len(series) else "no data")
    else:
        print("LIVE is off: skipped the network call")
    """),
    md("""
    **Takeaway.** Providers are interchangeable behind one protocol; symbol templates and mirrors come from metadata.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. Priority fetch

    **What.** `fetch_history(spec, start, end, settings)` builds every provider in `spec.providers` first (a
    configuration error stops before any download), runs them in order, and merges: **the earlier provider wins**, the
    later ones only fill gaps. Failures are collected, not raised.

    **Why.** Yahoo has gaps; the B3 mirror fills them without ever overriding a CME print.
    """),
    code("""
    from commodities_quant.fetch import fetch_history

    factories = {"yahoo": lambda **_: yahoo, "b3_mirror": lambda **_: mirror}
    with captured_logs() as logs:
        result = fetch_history(ZS, dt.date(2026, 12, 3), dt.date(2026, 12, 8), settings, factories)
    misses = [line for line in logs if "HTTP 404" in line]
    print("\\n".join([*misses[:2], f"... {len(misses) - 2} more Yahoo 404s (the fixture only has ZSF27)"]))
    print("\\n".join(line for line in logs if "HTTP 404" not in line))
    print("failed dates:", result.failed_dates, "| errors:", result.errors)
    result.history[result.history["contract"].isin(["ZSF27", "ZSH27"])]
    """),
    md("""
    `ZSF27` comes from Yahoo on 12-03, 12-07 and 12-08; Yahoo has no 12-04 close, so the mirror fills that day, and
    every other contract comes from the mirror. Where both had a row, the first provider's row was kept.
    (The canned Yahoo series is synthetic, which is why it sits near 1100 against the mirror's real ~1258.)
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. Curve service

    **What.** `CurveService(source, spec)` builds one curve (`get_curve`), the latest available one (`latest_curve`)
    or a history (`build_history`) from any object with `history(code, spec) -> Series`.

    **Why.** The service does not care where prices come from: here, a ten-line source over the seed parquet.
    """),
    code("""
    from commodities_quant.curves import CurveService


    class StoredSource:
        \"\"\"A HistorySource over a stored long history.\"\"\"

        def __init__(self, history: pd.DataFrame):
            self.by_code = {c: g.set_index("base_date")["last_price"] for c, g in history.groupby("contract")}

        def history(self, code: str, spec) -> pd.Series:
            return self.by_code.get(code, pd.Series(dtype="float64"))


    service = CurveService(StoredSource(seed), ZS)
    res = service.latest_curve(dt.date(2026, 12, 8), n=8)
    print("ok:", res.ok, res.error)
    res.curve
    """),
    md("""
    The same market at several base dates, each point one listed contract at its maturity. `latest_curve` walks back
    up to five days when the exact date has no print (a holiday).
    """),
    code("""
    # Curves of the same market at different base dates (each point = one listed contract at its maturity)
    last = seed["base_date"].max().date()
    fig = go.Figure()
    for i, (label, back) in enumerate(
        [("latest", 0), ("1 month ago", 30), ("3 months ago", 91), ("6 months ago", 182), ("12 months ago", 365)]
    ):
        res = service.latest_curve(last - dt.timedelta(days=back), n=12, max_lookback=5)
        if not res.ok:
            continue
        curve = res.curve
        fig.add_trace(go.Scatter(
            x=curve["maturity"], y=curve["last_price"], mode="lines+markers", name=label,
            line=dict(width=2.5, color=COLORS[i]), customdata=curve["contract"],
            hovertemplate="%{customdata} (%{x|%b %Y})<br>%{y:,.2f} " + ZS.unit + "<extra>" + label + "</extra>",
        ))
    fig.update_layout(title="ZS futures curve at several base dates", xaxis_title="Contract maturity",
                      yaxis_title=f"Settlement / close ({ZS.unit})", hovermode="closest")
    show(fig)
    """),
    md("""
    `build_history` stacks the curves of a whole range. Its `position` is the rank of the contract in the **true**
    listing of that date (1 = front), so a contract missing from the stored file leaves a gap (NaN, never filled)
    instead of shifting the others.
    """),
    code("""
    # Term-structure surface: base date x curve position x price (weekly sample keeps the figure light)
    hist = service.build_history(seed["base_date"].min().date(), last, n=12)
    print(hist.shape, "| identical to the stored file:", hist.equals(seed))
    hist["position"] = [
        listed_contracts(d.date(), 12, ZS).index(c) + 1 for d, c in zip(hist["base_date"], hist["contract"])
    ]
    weekly = hist[hist["base_date"].dt.day_of_week == 2]  # Wednesdays
    surface = weekly.pivot(index="position", columns="base_date", values="last_price").reindex(range(1, 13))
    fig = go.Figure(go.Surface(
        x=surface.columns, y=surface.index, z=surface.values, colorscale="Blues", connectgaps=False,
        colorbar=dict(title=ZS.unit, thickness=14),
        hovertemplate="%{x|%Y-%m-%d}<br>position %{y}<br>%{z:,.2f} " + ZS.unit + "<extra></extra>",
    ))
    fig.update_layout(
        title="ZS term-structure surface (stored history, Wednesdays)",
        scene=dict(xaxis_title="Base date", yaxis_title="Curve position (1 = front)", zaxis_title=f"Price ({ZS.unit})",
                   camera=dict(eye=dict(x=1.6, y=-1.6, z=0.8))),
    )
    show(fig, height=560)
    print(f"gaps (stored file lacks the contract): {int(surface.isna().sum().sum())} of {surface.size} cells")
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 7. Proxy backfill into constant positions

    **What.** `backfill_history(history, spec, n_positions)` ranks contracts by maturity on each date (`<prefix>01` is
    the first unexpired one, using the **true** listing from the spec) and extends each contract backwards before its
    first print with its same-month-previous-year proxy, scaled at the anchor.

    **Why.** Long constant-maturity series (for seasonality, rolls and signals) need prices for far contracts before
    they listed. ZS keeps the position prefix `SB` (`position_prefix` in the metadata) for continuity with the seed data.
    """),
    code("""
    from commodities_quant.backfill import backfill_history, to_wide

    with captured_logs() as logs:
        filled = backfill_history(seed, ZS, n_positions=18)
    print("\\n".join(logs))
    print(filled["source"].value_counts().to_string())
    wide = to_wide(filled)
    wide.tail(3).round(2)
    """),
    code("""
    src_wide = to_wide(filled, value="source")
    fig = go.Figure()
    blues = [f"rgba(37,125,224,{0.25 + 0.75 * (18 - k) / 17:.2f})" for k in range(1, 19)]
    for k, col in enumerate(wide.columns):
        fig.add_scatter(x=wide.index, y=wide[col], mode="lines", name=col, line=dict(width=1.4, color=blues[k]))
    share = (src_wide == "backfilled").mean().round(2)
    fig.update_layout(
        title="ZS constant positions SB01..SB18 (darker = nearer)",
        xaxis_title="base date",
        yaxis_title=ZS.unit,
        legend=dict(orientation="v", y=1, x=1.02),
    )
    show(fig, height=560)
    print("share of backfilled points per position:")
    print(share.to_frame("backfilled").T.to_string())
    """),
    md("""
    The same call works for any product whose spec has `backfill = true`; `SOY` (no regular listing) is refused with a
    `ContractError`, and rows of other roots are dropped with a warning.

    **Look-ahead.** A backfilled price at date `s` is scaled at the anchor `t0 > s`. Its day-to-day *returns* are the
    proxy's own (no look-ahead), but backfilled *levels* and level spreads (e.g. `SB18 - SB11`) embed the `t0` price
    ratio. Point-in-time signals must use returns, or rows with `source == "actual"`.

    **Takeaway.** Positions come from the listing in the spec, so a missing contract in the input never shifts the
    ranking.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 8. The command line

    **What.** `commodities-quant` (extra `cli`) wraps the same functions: `fetch ROOT`, `backfill ROOT`, `show ROOT`,
    `instruments`. Exit codes: `0` success (including "already up to date"), `1` nothing fetched or file missing,
    `2` bad arguments or configuration.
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
        print(scrub(run.stdout or run.stderr))


    cli("instruments")
    cli("show", "ZS")
    cli("show", "ZR", "--config", str(cfg))  # no ZR history stored yet: exit 1, a message, no traceback
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 9. Non-stop behaviour

    **What.** Batch code logs and carries on: a failing provider becomes a line in `errors`, an unreadable file loads as
    an empty frame, garbage rows are counted and dropped. Exceptions are kept for programming and configuration errors.
    """),
    code("""
    class Broken:
        name = "broken"

        def curve_history(self, spec, start, end):
            raise ConnectionError("vendor down")


    import dataclasses

    ZS_TWO = dataclasses.replace(ZS, providers=("broken", "b3_mirror"))
    with captured_logs(logging.ERROR) as logs:
        out = fetch_history(ZS_TWO, day, day, settings, {"broken": lambda **_: Broken(), "b3_mirror": lambda **_: mirror})
    print("errors:", out.errors, "| rows still fetched:", len(out.history))

    bad = TMP / "corrupt.parquet"
    bad.write_bytes(b"not a parquet file")
    with captured_logs() as logs:
        print("rows from a corrupt file:", len(load_history(bad)), "| saved over it:", save_history(old, bad))
    print("\\n".join(logs))

    garbage = pd.DataFrame({"base_date": ["x", "2026-12-04"], "contract": ["??", "ZSF27"], "last_price": [1.0, float("nan")]})
    with captured_logs() as logs:
        print("backfill of garbage:", len(backfill_history(garbage, ZS)), "rows")
    print("\\n".join(logs))
    """),
    md("""
    **Takeaway.** One bad provider, file or row never stops the batch; the log says what was skipped and why.
    """),
]


if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "01_data_layer.ipynb")

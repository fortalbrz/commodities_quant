"""Generator of notebooks/06_http_api.ipynb: the local HTTP API (M5).

Run from the repo root::

    make nb-06
    uv run --group notebooks --all-extras python notebooks/_build/06_http_api.py [--no-exec]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import ROOT, SETUP_CELL, build, code, md  # noqa: E402

CELLS = [
    md("""
    # The HTTP API

    `commodities-quant serve` exposes the library on `http://127.0.0.1:8765` (and only there) for programs written in
    other languages, spreadsheets and dashboards. Every route calls the same `commodities_quant.services` function as
    the command line, so a number from the API is the number from the library.

    | # | Section | Routes |
    |---|---|---|
    | 1 | Starting it, and this notebook's in-process client | `serve`, `create_app` |
    | 2 | Health and configuration | `GET /v1/health`, `/v1/instruments`, `/v1/spreads` |
    | 3 | Stored data | `GET /v1/curves`, `/v1/continuous`, `/v1/carry`, `/v1/seasonal` |
    | 4 | Computations next to the library calls | `POST /v1/options/*`, `/v1/risk`, `/v1/backtest` |
    | 5 | Errors and limits | every route |
    | 6 | Concurrent requests | `POST /v1/risk`, `/v1/options/iv` |

    **Everything runs offline and in-process** (FastAPI's `TestClient`; no port is opened). It reads the seed data and
    writes nothing.
    """),
    code(SETUP_CELL),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. Starting it, and this notebook's in-process client

    **What.** With the `api` extra installed (`pip install "commodities-quant[api]"`), `commodities-quant serve
    [--port 8765] [--config FILE]` serves the routes below until Ctrl+C; the interactive documentation is at
    `http://127.0.0.1:8765/docs`. There is no option to bind another address: the server is for this machine.
    `commodities_quant.api.create_app(settings)` returns the application itself, which this notebook drives through
    FastAPI's `TestClient`: the same requests, without a network socket.
    """),
    code("""
    import json
    import time
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import asdict

    import warnings

    import numpy as np

    with warnings.catch_warnings():  # Starlette's notice about its HTTP client library, unrelated to this package
        warnings.simplefilter("ignore")
        from fastapi.testclient import TestClient

    from commodities_quant import services
    from commodities_quant.api import DEFAULT_PORT, HOST, create_app, to_records
    from commodities_quant.config import load_settings

    cfg_path = TMP / "config.toml"
    cfg_path.write_text(f'data_dir = "{DATA.as_posix()}"\\n', encoding="utf-8")  # the seed data, read only
    settings = load_settings(cfg_path)
    client = TestClient(create_app(settings), raise_server_exceptions=False)


    def call(method: str, path: str, **kwargs):
        \"\"\"One request; prints the status line and returns the JSON body.\"\"\"
        response = client.request(method, path, **kwargs)
        print(f"{method} {path} -> {response.status_code}")
        return response.json()


    print(f"serve binds {HOST}:{DEFAULT_PORT} by default")
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. Health and configuration

    **What.** `health` reports the package version and the device the configuration resolves to; `instruments` and
    `spreads` list the configured products, as `commodities-quant instruments` and `spreads` print them.
    """),
    code("""
    print(call("GET", "/v1/health"))
    inst = pd.DataFrame(call("GET", "/v1/instruments")["instruments"])
    print(inst[["root", "name", "exchange", "unit", "currency"]].head(8).to_string(index=False))
    spreads = pd.DataFrame(call("GET", "/v1/spreads")["spreads"])
    print(spreads[["name", "unit", "legs"]].to_string(index=False))
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. Stored data

    **What.** GET routes read the stored histories. Frames come back as records: one JSON object per row, dates as
    ISO strings, NaN as `null`. `start` / `end` cut a result after it is computed on the whole history, so the first
    return of a window is the same number as in the full series.
    """),
    code("""
    curve = call("GET", "/v1/curves/ZS")
    print(curve["base_date"], curve["unit"])
    print(pd.DataFrame(curve["rows"]).head(4).to_string(index=False))

    full = call("GET", "/v1/continuous/ZS")["rows"]
    window = call("GET", "/v1/continuous/zs", params={"start": "2026-11-02", "end": "2026-11-06"})["rows"]
    print(pd.DataFrame(window)[["base_date", "contract", "price", "ret"]].to_string(index=False))
    same = [r for r in full if "2026-11-02" <= r["base_date"] <= "2026-11-06"] == window
    print("window rows equal the full series' rows:", same)
    print("API rows equal the library's:", window == to_records(services.continuous(settings, "ZS", start="2026-11-02", end="2026-11-06")))

    carry = pd.DataFrame(call("GET", "/v1/carry/ZS")["rows"])
    print(carry.tail(3).to_string(index=False))
    season = call("GET", "/v1/seasonal/ZS", params={"by": "month"})
    print(season["series"], "|", season["unit"])
    print(pd.DataFrame(season["rows"]).head(4).to_string(index=False))
    """),
    md("""
    **Takeaway.** A lower-case root works as in the CLI, and a `start` / `end` window returns exactly the rows of the
    full series on those dates, its first return included.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. Computations next to the library calls

    **What.** POST routes take JSON bodies with the library's defaults. Option prices take scalars or equal-length
    lists; implied vols and surfaces take quote rows (forwards missing from a row are read from the stored history of
    its root); risk takes portfolio rows. Each result is printed next to the direct call.
    """),
    code("""
    from commodities_quant.options import black76_price, implied_vols
    from commodities_quant.risk import historical_var

    haug = call("POST", "/v1/options/price", json={"f": 19, "k": 19, "t": 0.75, "sigma": 0.28, "r": 0.1})
    print(f"Black-76 (Haug: 1.7011): API {haug['price']:.6f}, library {float(black76_price(19, 19, 0.75, 0.28, 0.1)):.6f}")

    # a ZS chain priced at 25 % on the stored F27 forward of the last curve date
    zs = pd.DataFrame(curve["rows"])
    f = float(zs.loc[zs["contract"] == "ZSF27", "last_price"].iloc[0])
    quotes = [
        {"base_date": curve["base_date"], "underlying": "ZS", "contract": "ZSF27", "expiry": "2026-12-24",
         "strike": round(f * m, 2), "kind": kind, "price": float(black76_price(f, round(f * m, 2), 17 / 365, 0.25, is_call=kind == "C"))}
        for m in (0.95, 1.0, 1.05) for kind in ("C", "P")
    ]
    iv = pd.DataFrame(call("POST", "/v1/options/iv", json={"quotes": quotes})["rows"])
    print(iv[["strike", "kind", "forward", "k", "iv", "otm"]].round(6).to_string(index=False))

    surface = call("POST", "/v1/options/surface", json={"quotes": quotes, "grid": {"k": [-0.03, 0.0, 0.03], "t": [0.02, 0.04]}})
    print("expiries:", surface["expiries"], "| arbitrage rows:", len(surface["arbitrage"]))
    print("vol(k, t) on the grid:", np.round(surface["vols"], 4).tolist())
    """),
    code("""
    portfolio = [
        {"underlying": "ZS", "kind": "F", "quantity": 25_000, "forward": f},
        {"underlying": "ZS", "kind": "P", "strike": round(0.95 * f), "expiry": "2027-02-19", "quantity": 25_000, "forward": f, "vol": 0.2},
        {"underlying": "ZS", "kind": "C", "strike": round(1.05 * f), "expiry": "2027-02-19", "quantity": -25_000, "forward": f, "vol": 0.2},
    ]
    risk = call("POST", "/v1/risk", json={"portfolio": portfolio, "level": 0.95, "window": 250, "paths": 50_000, "device": "cpu"})
    print("as of", risk["as_of"], risk["currency"])
    run = services.risk_run(settings, pd.DataFrame(portfolio), level=0.95, window=250, paths=50_000, device="cpu")
    for api_row, lib in zip(risk["results"], run.results, strict=True):
        print(f"  {api_row['method']:12s} API VaR {api_row['var']:10,.2f}  ES {api_row['es']:10,.2f} | "
              f"library VaR {lib.var:10,.2f}  ES {lib.es:10,.2f}")
    exact = [(r["var"], r["es"]) for r in risk["results"]] == [(r.var, r.es) for r in run.results]
    print("bit-identical to the library:", exact)

    bt = call("POST", "/v1/backtest", json={"signal": "momentum", "assets": ["ZS", "ZC"], "lookback": 63, "skip": 5})
    print("assets:", bt["assets"], "| skipped:", bt["skipped"])
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in bt["stats"].items()})
    """),
    md("""
    **Takeaway.** Every number the API returns is the library's, to the last digit: the routes add parsing and JSON,
    nothing else. An asset without stored data (ZC is not in the seed) is listed under `skipped`, not an error.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 5. Errors and limits

    **What.** Errors are `{"error": <exception type>, "detail": <message>}`: 400 for configuration, unit, contract and
    device errors, 404 when stored data the request names is absent, 422 for a malformed request, 501 for a missing
    optional dependency, 500 (with no detail; the exception goes to the server log) for anything else. Requests are
    bounded: 10^6 option elements or quotes, 10^7 Monte Carlo paths, 10^4 sweep combinations, 10^4 portfolio rows.
    """),
    code("""
    for method, path, kwargs in [
        ("GET", "/v1/continuous/ZC", {}),                        # configured, nothing stored
        ("GET", "/v1/continuous/QQ", {}),                        # not a configured root
        ("GET", "/v1/curves/ZS", {"params": {"date": "2026-12-05"}}),  # a Saturday: no curve on that date
        ("GET", "/v1/curves/ZS", {"params": {"date": "2026-13-01"}}),  # not a date
        ("POST", "/v1/risk", {"json": {"portfolio": portfolio, "paths": 10**8}}),
        ("POST", "/v1/options/price", {"json": {"f": [1, 2, 3], "k": [1, 2], "t": 1, "sigma": 0.2}}),
    ]:
        print("   ", call(method, path, **kwargs))

    raw = '{"f": [100, NaN], "k": 100, "t": 0.5, "sigma": 0.2}'  # JSON from some languages carries NaN
    print("   ", call("POST", "/v1/options/price", content=raw, headers={"content-type": "application/json"}))
    """),
    md("""
    **Takeaway.** A missing file is a 404 that names the root, never a path; a NaN input gives a `null` output for its
    element only.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 6. Concurrent requests

    **What.** Routes are plain functions that FastAPI runs in a thread pool; the library holds no shared state, so
    eight requests in flight at once give the bodies of eight requests made one after another.
    """),
    code("""
    risk_body = {"portfolio": portfolio, "level": 0.95, "window": 250, "paths": 50_000, "device": "cpu"}
    calls = [("/v1/risk", risk_body), ("/v1/options/iv", {"quotes": quotes})] * 4
    t0 = time.perf_counter()
    sequential = [client.post(p, json=b).json() for p, b in calls]
    t1 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        concurrent = list(pool.map(lambda c: client.post(c[0], json=c[1]).json(), calls))
    t2 = time.perf_counter()
    print(f"8 requests: one by one {t1 - t0:.2f} s, eight at once {t2 - t1:.2f} s; identical bodies: {concurrent == sequential}")
    """),
    md("""
    **Takeaway.** Concurrency changes the wall time, never the answer.
    """),
]


if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "06_http_api.ipynb")

# M5 — Interfaces and release: design

Status: autonomous period (author away until 2026-12-21); every choice below is a **(default)** recorded in the
decision table, open to the author's correction. Branch `feat/m5-interfaces` from `feat/m4-options-risk` (`388c3dd`).

## Intent

The vision names three users: the researcher (Python API in notebooks), the command line, and "other tools and agents:
a local HTTP API (FastAPI) over the same core". M1–M4 built the core and the CLI; M5 adds the HTTP service and makes
the package ready for its first public release (0.1.0) so the author can publish it with one command.

Why now: the library surface is complete through options and risk; the roadmap's last milestone is interfaces and
release, and the author asked to publish on PyPI "when finished".

## Goals

1. A local HTTP service (`commodities-quant serve`) exposing the library's read and compute operations as JSON:
   instruments, spreads, stored histories and curves, continuous series, carry, spread series, seasonality, backtests,
   sweeps, Black-76 prices and Greeks, implied vols, vol surfaces and VaR/ES.
2. The CLI and the API are thin shells over **one** orchestration layer, so a number is computed the same way
   whichever interface asks for it (the CLI today holds orchestration: loading stored data by settings, building
   panels, choosing the risk date).
3. A release-ready package: single-source version 0.1.0, complete metadata, a CHANGELOG, a clean sdist and wheel that
   pass `twine check`, an `api` extra, CI and a tag-triggered release workflow — everything except the act of
   publishing.
4. Notebook 06 shows the API end to end, offline.

## Non-goals

- Publishing to PyPI or creating a release tag (the author's call; queued as a question).
- Authentication, multiple users, remote hosting, TLS, Docker, a web UI, websockets, background job queues.
- Fetching or writing data through the API (`fetch`, `backfill`, saving files stay on the CLI): the API reads the
  stored data and computes.
- Paid-vendor data (M1b part 2 is not built; see decision 8).

## Anti-goals (a failure even if it works)

- The server listening on anything but `127.0.0.1`.
- An endpoint that takes a server-side file path (that would let any local process read arbitrary files through it).
- Business logic duplicated between `cli.py` and `api.py`, so the two interfaces can disagree.
- Stack traces, absolute paths of the machine or secrets in responses.
- `fastapi` imported by `import commodities_quant` (it stays an optional extra).

## Approaches

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | Extract the CLI's orchestration into `services.py` (pure functions taking `Settings` and returning frames / dataclasses); `cli.py` formats them for a terminal, `api.py` (FastAPI, `api` extra) for JSON | One computation path; a refactor of `cli.py` guarded by its 60+ tests |
| B | `api.py` calls the library directly and re-implements the CLI's orchestration | No refactor, but two copies of "load the stored data and run X" that will drift |
| C | Generic RPC: `POST /call/{function}` with keyword arguments | Tiny code, but untyped, no OpenAPI schema, exposes internals, unsafe argument types |

A is chosen: it is the only one where the interfaces cannot disagree, and the CLI tests guard the refactor.

## Design

### Orchestration (`services.py`)

Functions that take `Settings` (and plain arguments) and return library objects; no printing, no `typer`, no HTTP.
Raise `ConfigError` / `ContractError` / `UnitError` / `BackendError` for bad input and a new
`DataNotFoundError(CommoditiesQuantError)` when stored data a call needs is missing (today the CLI prints and exits 1).

- `history(settings, root, start=None, end=None)`, `curve(settings, root, date=None)` (latest curve on or before
  `date`), `continuous(settings, root, depth, start, end)`, `carry(settings, root, near, far, start, end)`,
  `spread(settings, name, depth, start, end)`, `seasonal(settings, target, by, depth)`.
- `backtest_run(settings, signal, assets, params) -> BacktestRun(result, stats, used, skipped)` and
  `sweep_run(settings, assets, grid, ...) -> DataFrame` — the panel assembly now in `cli.py`.
- `quotes_with_vols(settings, quotes, rate)` (forwards from stored histories when missing, then `implied_vols`),
  `surface_from_quotes(...)`.
- `risk_run(settings, portfolio, methods, level, horizon, window, paths, seed, as_of, device) -> RiskRun(book,
  results, as_of)` — today's `_risk_inputs` + `_risk_date` + method dispatch.

The CLI keeps every flag, message and exit code it has today (its tests do not change except where a message names a
moved function); exit 1 now comes from `DataNotFoundError`.

### HTTP API (`api.py`, extra `api` = `fastapi`, `uvicorn`)

`create_app(settings: Settings | None = None) -> FastAPI` (a factory: tests pass a temporary data dir) and
`serve(port=8765, settings=None)`, which runs uvicorn on **127.0.0.1** only (no host option). CLI:
`commodities-quant serve [--port 8765] [--config F]`. Missing extra: `DependencyError` naming
`pip install "commodities-quant[api]"` (CLI exit 2).

Every route is under `/v1`. GET for stored data, POST for computations with a JSON body:

| Route | Returns |
|---|---|
| `GET /v1/health` | `version`, resolved `device`, `gpu_available` |
| `GET /v1/instruments`, `GET /v1/spreads` | the configured products and spreads (same fields as the CLI tables) |
| `GET /v1/history/{root}?start&end` | stored history rows |
| `GET /v1/curves/{root}?date` | `base_date`, `unit`, points (`contract`, `maturity`, `price`) |
| `GET /v1/continuous/{root}?depth&start&end` | continuous series rows |
| `GET /v1/carry/{root}?near&far&start&end` | roll-yield rows |
| `GET /v1/spreads/{name}/series?depth&start&end` | spread series rows |
| `GET /v1/seasonal/{target}?by&depth` | seasonal profile |
| `POST /v1/backtest` | statistics, assets used / skipped, optionally the daily frame (`include_daily`) |
| `POST /v1/sweep` | the sweep table |
| `POST /v1/options/price` | price (and Greeks with `greeks: true`) for scalars or equal-length lists |
| `POST /v1/options/iv` | quote rows (in the body) + `T`, `k`, `iv`, `otm` |
| `POST /v1/options/surface` | the surface's quoted points, its arbitrage rows, and `vol(k, t)` on an optional grid |
| `POST /v1/risk` | one result per method (`var`, `es`, `n_scenarios`, `note`, `currency`, `as_of`) |

Request bodies are Pydantic models with the library's defaults; portfolios and quotes travel as rows in the body,
never as paths. Frames are returned as **records** (`[{col: value}]`), dates as ISO strings, NaN and ±inf as `null`
(decision 6).

Errors (`{"error": <type>, "detail": <message>}`): `ConfigError` (and `UnitError`), `ContractError`, `BackendError` →
400; `DataNotFoundError` → 404; request validation → 422 (FastAPI); `DependencyError` → 501; anything else → 500 with
a generic message (the exception is logged, never returned).

Size limits (422 beyond): 10^6 elements per options array or quote list, 10^7 Monte Carlo paths, 10^4 sweep
combinations, 10^4 portfolio rows. Endpoints are synchronous `def` functions (FastAPI runs them in its thread pool);
the library is pure, so concurrent requests are safe.

### Release

- Single-source version: `__version__ = "0.1.0"` in `__init__.py`, read by hatch (`dynamic = ["version"]`).
- Metadata: `api` extra; `all = cli, stats, api`; URLs (Homepage, Documentation, Issues, Changelog); keywords add
  options, implied-volatility, value-at-risk, fastapi.
- sdist: `src/`, `tests/`, `README.md`, `LICENSE`, `CHANGELOG.md`, `pyproject.toml` only (no `data/`, notebooks,
  `.superpowers/`, `docs/superpowers/`). Wheel: the package with `instruments.toml`, `spreads.toml`, `py.typed`.
  Tests that need `data/` seed files skip when it is absent (so the sdist's tests run).
- `CHANGELOG.md` (Keep a Changelog): 0.1.0 summarising M0–M5.
- `make dist-check`: `uv build`, `uvx twine check dist/*`, install the wheel in a scratch venv, run
  `commodities-quant --version` and `commodities-quant serve --help`.
- `.github/workflows/ci.yml`: on pull requests and pushes to `main` only (no run on feature-branch pushes): ruff,
  pyrefly, pytest on ubuntu and windows × Python 3.10 and 3.13 (no GPU: GPU tests skip).
  `.github/workflows/release.yml`: on tags `v*`: build, `twine check`, publish with PyPI trusted publishing
  (needs the author to register the publisher; no token in the repository).

### Notebook 06 (`notebooks/06_http_api.ipynb`)

In-process with FastAPI's `TestClient` (no server, no network): health, instruments, a curve, a continuous series, a
backtest, implied vols and a surface, a risk report; each next to the library call that gives the same number; an
error response of each kind; how to start the real server.

## Tests

- `services.py`: each function against the library called directly on fixture data (equal frames / numbers).
- `api.py` (`TestClient`, temporary data dir): every route's happy path; the response equals the service's result;
  each error mapping (400, 404, 422, 501, 500 without detail); NaN → null; no absolute path in any response;
  `serve` passes host `127.0.0.1` to uvicorn (uvicorn monkeypatched); missing `fastapi` → `DependencyError`;
  `import commodities_quant` does not import fastapi.
- CLI: the existing tests pass unchanged; `serve --help`; `serve` without the extra exits 2.
- Release: version single-sourced (`importlib.metadata.version == __version__` in an installed env); `test_docs.py`
  covers the new extra and routes in `llms-full.txt`.

## Left to the builder

Pydantic model names and field order; how `services.py` splits helpers; the exact wording of messages that are not
already fixed by CLI tests.

## Decision table (all **(default)**, autonomous period)

| # | Decision | Choice | Why | Cost if wrong |
|---|---|---|---|---|
| 1 | Architecture | Shared `services.py`; CLI and API as shells (approach A) | Interfaces cannot disagree | A refactor of `cli.py` |
| 2 | Framework | FastAPI + uvicorn, `api` extra | Named in the vision; typed bodies and OpenAPI for free | Extra dependency weight in `all` |
| 3 | Binding | `127.0.0.1` only, no host option; port 8765 | AGENTS hard rule; local tool | Remote use needs a reverse proxy |
| 4 | Scope | Read stored data + compute; no fetch/backfill/write endpoints | Side effects and network stay on the CLI | Agents must call the CLI to refresh data |
| 5 | Inputs | Quotes and portfolios as JSON rows; never server paths | No arbitrary file reads | Large books are verbose JSON |
| 6 | JSON shape | Records, ISO dates, NaN/inf → null | Usual for tools and agents; valid JSON | Larger than column arrays |
| 7 | Errors | 400 / 404 / 422 / 501 / 500 (generic), `{error, detail}` | Clear for callers; no internals leaked | — |
| 8 | Vendor data | API serves the stored histories (today: free data only); a vendor-sourced root will need a guard when M1b part 2 lands | AGENTS: vendor data never returned raw | Must be revisited with paid providers |
| 9 | Limits | 10^6 array elements / quotes, 10^7 paths, 10^4 combinations / rows | Keeps a local server responsive | A legitimate huge job uses the library |
| 10 | Auth | None (loopback only) | Single local user | Any local process can call it |
| 11 | Version | 0.1.0, single-sourced in `__init__.py` | First public release; one place to bump | — |
| 12 | Publishing | Not done; trusted-publishing workflow on `v*` tags prepared | Outside the autonomous authorization | Author registers the publisher and tags |
| 13 | CI | PRs and `main` only, ubuntu + windows, 3.10 + 3.13 | No runs on the author's account until a PR | Feature branches unchecked by CI |
| 14 | sdist | No `data/`; seed-dependent tests skip without it | Small, clean sdist | Fewer tests run from the sdist |
| 15 | API versioning | `/v1` prefix | Room for change after 0.1 | Longer URLs |

## Calls made after the builder check (all **(default)**)

1. **404 vs empty.** `DataNotFoundError` (HTTP 404, CLI exit 1) means only "the stored data this call names is
   absent": no stored history for a root (or a spread leg, or a portfolio root), no backfill file, no curve on the
   requested date. When the data exists but the computation yields nothing (all-NaN series, nothing to profile, every
   asset skipped, no implied vol, no common return date, a `start`/`end` window without rows), services return the
   empty frame or a NaN result with its `note`; the API answers 200 with empty rows / null values; the CLI keeps its
   current messages and exit 1 for those cases (they stay in `cli.py`).
2. **Curve date.** Exact match, as `show --date` does today (no "on or before"): `services.curve(settings, root,
   date=None, backfilled=False)`; `date=None` is the latest curve. `GET /v1/curves/{root}?date&backfilled=false`.
   A date without rows is a `DataNotFoundError` naming the date.
3. **Landing.** M5 stacks on M4 like M1b–M4 stack on each other; the PR base and merge order are the author's
   (queued). `CHANGELOG.md` has `## [0.1.0] — Unreleased` until the author tags; CI and the release workflow take
   effect once the stack is on `main`.
4. **Frames in services.** Services accept an optional frame instead of a path (the CLI's `--input` flags read the
   file and pass the frame); `start`/`end` slice the output after computing on the full history.
5. **Messages.** `DataNotFoundError` messages name the root / spread / date, never an absolute path (the CLI adds the
   path when it prints).
6. **Packaging details.** `httpx` joins the dev group (for `TestClient`); CI installs `--extra cli --extra stats
   --extra api` (never `gpu`); `tests/test_docs.py` and the seed-data tests skip when their files are absent (sdist);
   `make publish` stays as a token-based fallback.

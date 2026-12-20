# M5 Interfaces and Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One orchestration layer (`services.py`) under both the CLI and a local FastAPI service, and a 0.1.0 package
ready to publish.

**Architecture:** `services.py` holds what `cli.py` does today between "parse flags" and "print" (load stored data by
`Settings`, build panels, choose the risk date), raising `DataNotFoundError` when named stored data is absent.
`cli.py` and `api.py` only translate arguments and results. `api.py` imports FastAPI lazily (`api` extra).

**Tech Stack:** Python >= 3.10, pandas, FastAPI + uvicorn (extra `api`), httpx (dev, for `TestClient`), hatchling.

**Spec:** `docs/superpowers/specs/2026-12-20-interfaces-release-design.md` (decision table 1–15, calls 1–6).

## Global Constraints

- The server binds `127.0.0.1` only; there is no host option; default port 8765.
- No endpoint takes a server-side path; no response contains an absolute path, a traceback or a secret.
- `import commodities_quant` (and `commodities_quant.cli`) never imports `fastapi`.
- Every CLI flag, message substring and exit code that `tests/test_cli.py` checks today keeps working.
- `DataNotFoundError` = named stored data absent (404 / exit 1); empty computations return empty rows or NaN with a
  note (200; the CLI keeps its exit 1 for them).
- Routes under `/v1`; JSON frames are records, dates ISO strings, NaN/±inf → `null`.
- Errors: `{"error": <exception type>, "detail": <message>}`; 400 ConfigError/UnitError/ContractError/BackendError,
  404 DataNotFoundError, 422 validation, 501 DependencyError, 500 generic ("internal error"), exception logged.
- Limits (422 beyond): 10^6 options elements or quotes, 10^7 paths, 10^4 sweep combinations, 10^4 portfolio rows.
- Version 0.1.0 single-sourced in `src/commodities_quant/__init__.py`.
- Docs in sync (`tests/test_docs.py`); `make check` exit 0; coverage >= 90 %.

## Review Focus

1. Concurrent API requests (several risk / IV calls at once) give the same numbers as the same calls made one by one
   (Task 6, `test_concurrent_requests_identical`).
2. NaN or infinity inside a JSON body (Python's parser accepts `NaN`) comes back as `null`, never a 500 (Task 6,
   `test_nan_in_body`).
3. A malformed date or an out-of-range integer in a query string is a 422, not a 500 (Task 5, `test_bad_query_422`).
4. A root written in lower case or with spaces (`/v1/continuous/ zs`) works as the CLI does (Task 5,
   `test_root_case_insensitive`).
5. `serve` on a port already in use prints a one-line message and exits 1, no traceback (Task 4,
   `test_serve_port_in_use`).

---

### Task 1: `DataNotFoundError` and data services; CLI data commands on them

**Files:** Modify `src/commodities_quant/errors.py`, `src/commodities_quant/__init__.py` (export),
`src/commodities_quant/cli.py`; Create `src/commodities_quant/services.py`, `tests/test_services.py`.

**Interfaces — Produces:**
- `class DataNotFoundError(CommoditiesQuantError)`.
- `stored_history(settings, root, frame=None) -> pd.DataFrame` (the stored history, or `frame`; empty → raise
  `DataNotFoundError(f"no stored history for {root} (fetch it first)")`).
- `curve(settings, root, date=None, backfilled=False, frame=None) -> CurveView` (frozen dataclass: `root, base_date,
  unit, currency, rows: DataFrame` with the CLI's columns); exact `date`; none → `DataNotFoundError` naming the date.
- `continuous(settings, root, depth=1, start=None, end=None, frame=None)`, `carry(settings, root, near=1, far=2,
  start=None, end=None, frame=None)`, `spread(settings, name, depth=1, start=None, end=None)`,
  `seasonal(settings, target, by="month", depth=1, frame=None) -> SeasonalView(series_label, unit, profile)`;
  all return frames computed on the full history then sliced to `[start, end]`.
- `spread_histories(settings, spec) -> dict[str, DataFrame]` (a leg without data → `DataNotFoundError`).

- [ ] **Step 1: tests** in `tests/test_services.py` (fixture data written with `save_history` into a `tmp_path`
  config as in `tests/test_cli.py`):
  `test_stored_history_missing_raises` (`pytest.raises(DataNotFoundError, match="ZS")`, message contains no `tmp_path`
  string); `test_continuous_equals_library` (`pd.testing.assert_frame_equal(services.continuous(s, "ZS"),
  continuous_series(load_history(path), spec))`); `test_slice_after_compute` (`services.continuous(s, "ZS",
  start=d)` equals the full result's rows with `base_date >= d`, including the first row's `ret`);
  `test_curve_exact_date` (a weekend date → `DataNotFoundError` matching the date; `date=None` → latest);
  `test_curve_backfilled` (reads `settings.backfill_path`); `test_spread_leg_missing`; `test_seasonal_root_and_spread`
  (profile equals `seasonal_profile` of the library series).
- [ ] **Step 2:** `uv run pytest tests/test_services.py -q --no-cov` → fails (no module).
- [ ] **Step 3:** implement `services.py`; switch `show`, `continuous`, `carry`, `spread`, `seasonal` in `cli.py` to it.
  The CLI catches `DataNotFoundError` and prints `f"{exc}"` plus the path it used (`no data in <path> ...` substrings
  kept), exit 1; `--input` reads the file and passes `frame=`.
- [ ] **Step 4:** `uv run pytest tests/test_services.py tests/test_cli.py -q --no-cov` → all pass.
- [ ] **Step 5:** gate; commit `feat(m5): data services shared by the cli`.

### Task 2: Backtest and sweep services; CLI on them

**Files:** Modify `services.py`, `cli.py`; Test `tests/test_services.py`.

**Interfaces — Produces:**
- `SIGNALS`, `DEFAULT_LOOKBACK` move to `services.py` (`cli.SIGNALS` stays importable).
- `asset_frames(settings, assets, depth) -> AssetFrames(frames, yields, spread_names, skipped: dict[str, str])`
  (unknown asset → `ContractError`; missing data → `skipped[asset] = reason`, no exception).
- `backtest_run(settings, signal, assets, lookback=None, skip=21, target=0.10, vol_window=60, cost_bps=2.0,
  by="month", min_years=3, depth=1) -> BacktestRun(result: BacktestResult, stats: PerformanceStats, assets:
  list[str], skipped: dict[str, str])`; no asset with data → `BacktestRun` with an empty result (CLI exit 1).
- `sweep_run(settings, assets, lookbacks, skips, vol_windows, target=0.10, cost_bps=2.0, device=None, depth=1)
  -> SweepRun(table, assets, skipped)`.

- [ ] **Step 1: tests:** `test_backtest_run_equals_library` (net pnl equals the library chain on the same panel);
  `test_backtest_skips_missing` (`skipped == {"ZC": ...}`, no exception); `test_unknown_asset_contract_error`;
  `test_sweep_run_equals_momentum_sweep`.
- [ ] **Step 2:** run → fail. **Step 3:** implement; CLI `backtest`/`sweep` print `skipped` lines as today.
- [ ] **Step 4:** `tests/test_services.py tests/test_cli.py` pass. **Step 5:** gate; commit
  `feat(m5): backtest and sweep services`.

### Task 3: Options and risk services; CLI on them

**Files:** Modify `services.py`, `cli.py`; Test `tests/test_services.py`.

**Interfaces — Produces:**
- `quotes_with_vols(settings, quotes: DataFrame, rate=0.0, device=None) -> DataFrame` (validates with the same rules
  as `load_option_quotes` — factor that validation into `options.validate_quotes(frame, source) -> DataFrame`;
  forwards from stored histories when missing; roots without history keep NaN forwards, no exception).
- `surface_from_quotes(settings, quotes, rate=0.0) -> VolSurface`.
- `risk_run(settings, portfolio: DataFrame, methods=("historical", "parametric", "mc"), level=0.99, horizon=1,
  window=500, paths=100_000, seed=0, as_of=None, device=None) -> RiskRun(book: Book | None, results:
  list[RiskResult], as_of: pd.Timestamp | None)`; a root without history → `DataNotFoundError`; no common return
  date → `RiskRun` with NaN results whose note says so (CLI keeps its message and exit 1).
- `RISK_METHODS` moves to `services.py`.

- [ ] **Step 1: tests:** `test_quotes_with_vols_fills_forwards`; `test_risk_run_equals_library` (each `var` equals
  the direct `historical_var` / `parametric_var` / `monte_carlo_var` call); `test_risk_run_missing_root`;
  `test_risk_run_no_common_date` (NaN results with a note, no exception).
- [ ] **Step 2:** fail. **Step 3:** implement; CLI `iv` / `risk` use them (messages unchanged).
- [ ] **Step 4:** pass. **Step 5:** gate; commit `feat(m5): options and risk services`.

### Task 4: API skeleton, `serve`

**Files:** Create `src/commodities_quant/api.py`, `tests/test_api.py`; Modify `pyproject.toml` (extra
`api = ["fastapi>=0.115", "uvicorn>=0.32"]`, `all` adds `api`; dev group `httpx`), `cli.py` (`serve`).

**Interfaces — Produces:** `create_app(settings: Settings | None = None) -> FastAPI`; `serve(port: int = 8765,
settings: Settings | None = None) -> None` (`uvicorn.run(app, host="127.0.0.1", port=port)`); `HOST = "127.0.0.1"`,
`DEFAULT_PORT = 8765`; `to_records(frame) -> list[dict]` (ISO dates, NaN/inf → None); `jsonable(value)` for scalars
and arrays; routes `GET /v1/health`, `/v1/instruments`, `/v1/spreads`; exception handlers per Global Constraints.

- [ ] **Step 1: tests:** `test_health` (`version == __version__`, `device in {"cpu", "gpu"}`);
  `test_instruments_and_spreads` (roots equal `settings.instruments`); `test_error_mapping` (a test-only route via
  `app.add_api_route` raising each type → 400/404/501/500; 500 body `{"error": "InternalError", "detail": "internal
  error"}`); `test_serve_binds_loopback` (monkeypatched `uvicorn.run` receives `host == "127.0.0.1"`);
  `test_import_does_not_load_fastapi` (subprocess: `import commodities_quant, commodities_quant.cli; assert "fastapi"
  not in sys.modules`); `test_missing_extra` (monkeypatch import to fail → `DependencyError` naming `[api]`; CLI
  `serve` exit 2); `test_serve_port_in_use` (uvicorn raising `OSError` → CLI exit 1, one-line message, no
  "Traceback"); `test_to_records_nan_null`.
- [ ] **Step 2:** fail. **Step 3:** implement (`uv add --optional api fastapi uvicorn`, `uv add --dev httpx`).
- [ ] **Step 4:** pass. **Step 5:** gate; commit `feat(m5): http api skeleton and serve`.

### Task 5: Data routes

**Files:** Modify `api.py`; Test `tests/test_api.py`.

**Interfaces — Consumes:** Task 1 services. **Produces:** `GET /v1/history/{root}`, `/v1/curves/{root}`,
`/v1/continuous/{root}`, `/v1/carry/{root}`, `/v1/spreads/{name}/series`, `/v1/seasonal/{target}` with the query
parameters of the spec; responses `{"root"|"name"|"target": ..., "unit": ..., "rows": [...]}` (curves add
`base_date`; seasonal adds `series`).

- [ ] **Step 1: tests:** `test_routes_equal_services` (each route's rows equal `to_records(service(...))`);
  `test_missing_history_404` (`{"error": "DataNotFoundError"}`, detail has no `tmp_path`);
  `test_unknown_root_400`; `test_empty_window_200` (`start` after the last date → `rows == []`);
  `test_bad_query_422` (`?date=2026-13-01`, `?depth=0`, `?depth=abc`); `test_root_case_insensitive`
  (`/v1/continuous/zs` equals `/v1/continuous/ZS`).
- [ ] **Step 2–4:** fail, implement, pass. **Step 5:** gate; commit `feat(m5): data routes`.

### Task 6: Compute routes

**Files:** Modify `api.py`; Test `tests/test_api.py`.

**Interfaces — Consumes:** Tasks 2–3 services. **Produces:** `POST /v1/backtest`, `/v1/sweep`,
`/v1/options/price`, `/v1/options/iv`, `/v1/options/surface`, `/v1/risk`; Pydantic bodies with the services'
defaults; `/v1/options/price` takes scalars or equal-length lists (`greeks: bool = False`); `/v1/options/surface`
returns `expiries`, `points` (records `expiry, t, k, vol`), `arbitrage` (records) and, with `grid: {k: [...], t:
[...]}`, `vols` (len(t) × len(k)).

- [ ] **Step 1: tests:** `test_backtest_route_equals_service` (stats equal; `include_daily` adds `daily` records);
  `test_sweep_route`; `test_price_scalar_and_list` (Haug 1.7011 to 4 decimals; lists broadcast; Greeks keys
  `GREEKS`); `test_iv_route_equals_service`; `test_surface_route` (planted calendar violation listed);
  `test_risk_route_equals_service` (each method's `var`, `es`, `note`, `as_of` ISO); `test_limits_422`
  (10^6 + 1 elements, `paths = 10**7 + 1`, sweep combinations > 10^4, 10^4 + 1 portfolio rows);
  `test_nan_in_body` (`{"f": NaN, ...}` sent with `content=` raw JSON → 200 and `price` null);
  `test_concurrent_requests_identical` (8 threads posting the same risk and IV bodies → identical JSON to a
  sequential call).
- [ ] **Step 2–4:** fail, implement, pass. **Step 5:** gate; commit `feat(m5): compute routes`.

### Task 7: Release packaging

**Files:** Modify `pyproject.toml`, `src/commodities_quant/__init__.py`, `Makefile`, tests that read `data/` or docs
(skip guards); Create `CHANGELOG.md`, `.github/workflows/ci.yml`, `.github/workflows/release.yml`,
`tests/test_release.py`.

- [ ] **Step 1: tests** (`tests/test_release.py`): `test_version_single_source` (`pyproject.toml` has
  `dynamic = ["version"]` and no `version =` key; `__version__ == "0.1.0"`); `test_changelog_has_version`
  (`## [0.1.0]` in `CHANGELOG.md`); `test_sdist_excludes` (`[tool.hatch.build.targets.sdist]` `only-include` is
  `["src", "tests", "README.md", "LICENSE", "CHANGELOG.md", "pyproject.toml"]`); `test_workflows`
  (`ci.yml` triggers are `pull_request` and `push: branches: [main]` only and installs `--extra cli --extra stats
  --extra api`; `release.yml` triggers on tags `v*` and uses `pypa/gh-action-pypi-publish` with `id-token: write`,
  no token secret).
- [ ] **Step 2:** fail. **Step 3:** implement; `[tool.hatch.version] path = "src/commodities_quant/__init__.py"`;
  URLs `Homepage, Documentation (README), Issues, Changelog`; keywords add `options, implied-volatility,
  value-at-risk, fastapi`; seed-data tests and `tests/test_docs.py` skip with a reason when their files are absent;
  Makefile `serve`, `dist-check` (build, `uvx twine check dist/*`, scratch-venv wheel install, `commodities-quant
  --version`, `commodities-quant serve --help`).
- [ ] **Step 4:** `uv run pytest tests/test_release.py -q --no-cov` pass; `make dist-check` exit 0 (twine
  "PASSED" for both files). **Step 5:** gate; commit `build(m5): release 0.1.0 packaging, ci and release workflows`.

### Task 8: Notebook 06

**Files:** Create `notebooks/_build/06_http_api.py`, `notebooks/06_http_api.ipynb`; Modify `Makefile` (`nb-06`,
`notebooks`).

- [ ] **Step 1:** sections per the spec (TestClient in-process; each response next to the library/service call that
  gives the same number; one error response of each kind; how to start the server). Takeaways state only printed
  numbers. **Step 2:** `COMMODITIES_QUANT_DEVICE=cpu make nb-06` → 0 error outputs; read every output.
  **Step 3:** commit `docs(m5): notebook 06 http api`.

### Task 9: Docs and checks

**Files:** `README.md` (HTTP API section, `serve`), `llms.txt`, `llms-full.txt` (`<http_api>` section: every route,
body fields, status codes; `services` functions; `DataNotFoundError`; extra `api`), `docs/architecture.md` (modules
`services.py`, `api.py`; decisions log M5), `docs/roadmap.md` (M5 done, publishing pending), `docs/development.md`
("Releasing": `make dist-check`, trusted publishing, tag `v0.1.0`).

- [ ] **Step 1:** write. **Step 2:** `make check` exit 0; Python 3.10 suite in a scratch `UV_PROJECT_ENVIRONMENT`;
  `make dist-check` exit 0. **Step 3:** commit `docs(m5): interfaces and release`.

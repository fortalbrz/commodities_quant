# Free-data layer (M1a) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port bshare's verified soybean data pipeline (contracts, storage, Yahoo/B3/CSV providers, curves, proxy backfill, CLI) into `commodities_quant` as a **generic** layer: every product is described by TOML metadata (`instruments.toml` + `config.toml`), soybeans (ZS) are the first test case, with a committed seed dataset and the first executed notebook.

**Architecture:** Pure pandas/numpy modules on the CPU. `ContractSpec` objects (built from TOML, parametric expiry rules, named calendars, provider symbol templates) flow through every function; nothing below the CLI/`Settings` boundary looks a root up. Providers implement `curve_history(spec, start, end)`; `fetch.fetch_history` merges the spec's providers in priority order; storage is schema-checked parquet. Thin Typer CLI.

**Tech Stack:** Python >= 3.10, numpy, pandas, pyarrow, requests, tomli (3.10 only), typer (extra `cli`), nbformat/nbclient/ipykernel/plotly (group `notebooks`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-19-free-data-layer-design.md` (read "Instrument metadata" and "Calls made after the builder check").

**Reference code (read-only):** `D:\dev\git\bshare\src\osbc` and `D:\dev\git\bshare\tests`. Never import or port `osbc/gabillon`.

## Global Constraints

- Python >= 3.10: `dt.timezone.utc` (not `dt.UTC`); `tomllib` on 3.11+, `tomli` on 3.10 (`sys.version_info` branch).
- Dependencies added with `uv add` in the task that first imports them: `pandas` (T1), `pyarrow`, `tomli; python_version < '3.11'` (T2), `requests` (T5); `uv add --group notebooks nbformat nbclient ipykernel plotly`, `uv add --group dev nbformat` (T11).
- No hard-coded roots, months, units or symbols outside `instruments.toml` and tests. Functions take a `ContractSpec`; only `cli.py` and `config.py` turn a root string into a spec (via `Settings.spec(root)`).
- Errors: `ContractError(CommoditiesQuantError, ValueError)` (malformed code, unknown root, code of another root, backfill of a non-backfill spec); `ConfigError(CommoditiesQuantError)` (invalid metadata/config, unknown provider). Both in `errors.py`, exported from the package.
- Recoverable data problems never raise: log (`logging.getLogger(__name__)`, lazy `%` args) and return an empty frame / empty Series / `ok=False` sentinel / `False`. A provider without a symbol template for the spec: warning + empty.
- History schema `HISTORY_COLUMNS = ("base_date", "contract", "maturity", "last_price")` (datetime64[ns], str, datetime64[ns], float64) is unchanged from bshare, so the seed parquet files load as-is.
- No hidden clocks: dates are parameters; the CLI has exactly one `_today()` seam.
- `functools.cache` on pure calendar/expiry functions is allowed; no other module-level mutable state.
- Offline tests (fakes, fixtures); network tests carry `@pytest.mark.live`. `make check` green, coverage >= 90 % after every task.
- Each task ends with a commit on branch `feat/m1a-free-data-layer` (message `feat(m1a): ...`, trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`).

## Review Focus

1. A root defined only in a temporary `config.toml` (`ZR`) goes through `fetch`, `show` and `backfill` via the CLI with fake providers — no code path falls back to the built-in registry (Task 10).
2. `fetch ROOT` run twice on the same day (nothing new): "already up to date", exit 0 (Task 10).
3. A relative `data_dir` in `config.toml` with the CLI started from another directory: resolves next to the config file (Task 8).
4. One provider raising an unexpected exception during `fetch_history`: the other providers' rows are still returned and the error is reported (Task 9).
5. The installed wheel finds `instruments.toml` (package data), and the suite passes on Python 3.10 (Task 12).

---

### Task 0: Branch — done

`feat/m1a-free-data-layer` exists; commit `fb9c33c` holds the template setup. Commit the spec and this plan as `docs(m1a): free-data layer spec and plan`.

### Task 1: Calendars, contract codes, expiry rules, `ContractSpec`

**Files:**
- Modify: `src/commodities_quant/errors.py`, `src/commodities_quant/__init__.py`, `pyproject.toml` (`uv add pandas`)
- Create: `src/commodities_quant/calendars.py`, `src/commodities_quant/contracts.py`
- Test: `tests/test_calendars.py`, `tests/test_contracts.py` (port `bshare/tests/test_contracts.py` and the calendar/expiry tests of `bshare/tests/test_b3.py`)

**Interfaces:**
- Produces (`calendars.py`): `us_holidays(year) -> frozenset[dt.date]` (bshare `CmeGrainHolidayCalendar`), `b3_holidays(year) -> frozenset[dt.date]`, `is_us_session(day)`, `is_b3_session(day)`, `is_weekday(day) -> bool`; `CALENDARS: Mapping[str, Callable[[dt.date], bool]]` = `{"us", "b3", "weekdays"}` (read-only).
- Produces (`contracts.py`): `MONTH_CODES`, `CODE_MONTHS`; `parse_months(text: str) -> tuple[int, ...]` (`"FHKNQUX"` -> `(1, 3, 5, 7, 8, 9, 11)`; empty, duplicate, unsorted or invalid letter -> `ConfigError`); `ContractId(root, year, month)` frozen, `.code`; `contract_code(root, year, month) -> str`; `parse_code(code) -> ContractId` (root = all but the last 3 characters, alphanumeric, non-empty; month letter + 2-digit year; else `ContractError`); `ExpiryRule` frozen `(kind: Literal["business_days_before", "business_days_before_month_end", "day_of_month"], day: int = 1, n: int = 0, month_offset: int = 0, n_if_holiday: int | None = None)`; `expiry_date(rule: ExpiryRule, calendar: str, year: int, month: int) -> dt.date` (cached); `Mirror` frozen `(spec: ContractSpec, factor: float, tick: float | None)`; `ContractSpec` frozen `(root, name, exchange, calendar: str, months: tuple[int, ...], expiry_rule: ExpiryRule, unit: str, currency: str, symbols: Mapping[str, str], providers: tuple[str, ...], backfill: bool, position_prefix: str, mirror: Mirror | None)` with `is_session(day) -> bool`, `expiry(year, month) -> dt.date`, `maturity(code) -> dt.date` (`ContractError` if the code's root is not `self.root`), `code(year, month) -> str`, `symbol(provider, code) -> str | None` (template fields `{root} {month} {yy} {yyyy} {code}`), `symbol_pattern(provider) -> re.Pattern[str] | None` (template regex-escaped, `{month}`/`{yy}`/`{yyyy}` as named groups, full match); `listed_contracts(base_date, n, spec) -> list[str]` (first `n` codes with `expiry >= base_date`, ordered by expiry; starts the scan one year before `base_date.year` so offsets of -1 month are covered); `same_month_previous_year(code) -> str`.
- Rule semantics (spec): `business_days_before` = the `n`-th session strictly before day `day` of (contract month + `month_offset`), `n_if_holiday` replaces `n` when that day is not a session; `business_days_before_month_end` = last session of (month + offset), then `n` sessions back; `day_of_month` = that day of (month + offset), moved forward to the next session.

- [ ] **Step 1: Write the failing tests.** Port bshare tests (expiry tests now build a `ContractSpec`/`ExpiryRule` with the ZS, SJC, SOY parameters of the spec; `ValueError` expectations become `ContractError`). Add:
```python
def test_parse_code_roots_of_any_length():
    assert parse_code("KCH27") == ContractId("KC", 2027, 3)
    assert parse_code("SJCF27").root == "SJC"
    assert parse_code("CLF27").month == 1

def test_cl_style_rule_counts_four_when_25th_is_holiday():
    rule = ExpiryRule("business_days_before", day=25, n=3, month_offset=-1, n_if_holiday=4)
    assert expiry_date(rule, "us", 2026, 1) == dt.date(2025, 12, 19)   # Dec 25 closed -> 4 sessions back

def test_listed_contracts_crosses_year_with_negative_offset():
    spec = _spec(months="FG", expiry=ExpiryRule("business_days_before_month_end", n=0, month_offset=-1))
    assert listed_contracts(dt.date(2026, 12, 15), 2, spec) == ["XXF27", "XXG27"]

def test_symbol_and_pattern_round_trip():
    spec = _spec(root="KC", symbols={"yahoo": "{root}{month}{yy}.NYB"})
    assert spec.symbol("yahoo", "KCH27") == "KCH27.NYB"
    assert spec.symbol("b3", "KCH27") is None
    assert spec.symbol_pattern("yahoo").fullmatch("KCH27.NYB")["month"] == "H"
    assert spec.symbol_pattern("yahoo").fullmatch("KCAH27.NYB") is None

def test_maturity_rejects_other_root():
    with pytest.raises(ContractError):
        _spec(root="ZS").maturity("ZCH27")
```
- [ ] **Step 2:** `uv run pytest tests/test_calendars.py tests/test_contracts.py -x` — FAIL.
- [ ] **Step 3:** Add `ContractError`, `ConfigError`; implement `calendars.py` (port) and `contracts.py` (port + rule engine). Export the errors from `__init__.py`.
- [ ] **Step 4:** Run — PASS; `make check` green.
- [ ] **Step 5:** Commit `feat(m1a): calendars, contract codes and parametric expiry rules`.

### Task 2: Instrument metadata (`instruments.toml`) and seed data

**Files:**
- Create: `src/commodities_quant/instruments.toml`, `src/commodities_quant/instruments.py`; `uv add pyarrow "tomli; python_version < '3.11'"`
- Copy: `bshare/data/curves/zs_curve_history.parquet`, `sjc_curve_history.parquet` -> `data/curves/`; `soy_santos_curve_history.parquet` -> `data/curves/soy_curve_history.parquet`; `bshare/data/backfill/sb_curve_backfilled.parquet` -> `data/backfill/zs_backfilled.parquet` (bytes unchanged)
- Modify: `.gitignore` (delete `/data/` and `*.parquet`; add `data/cache/`, `data/vendor/`, `data/drop/`)
- Test: `tests/test_instruments.py`

**Interfaces:**
- Consumes: `ContractSpec`, `ExpiryRule`, `Mirror`, `parse_months`, `CALENDARS`.
- Produces: `load_instruments(overrides: Mapping[str, Mapping[str, Any]] | None = None) -> Mapping[str, ContractSpec]` (read-only; reads the package file with `importlib.resources.files("commodities_quant") / "instruments.toml"`; overrides merge key by key per root, a new root must carry every required key; mirrors resolved after merging); `spec_from_table(root, table, ...)` is internal; `get_spec(instruments: Mapping[str, ContractSpec], root: str) -> ContractSpec` (case-insensitive, `ContractError("unknown root ...")`).
- Keys: required `exchange calendar months expiry unit`; optional `name` (default root), `currency` (`"USD"`), `symbols` (`{}`), `providers` (`[]`), `backfill` (`true`), `position_prefix` (root), `mirror` (`{root, factor, tick?}`). `ConfigError` for: unknown key, unknown calendar, unknown rule kind or rule parameter, invalid months, missing required key, mirror root unknown or with different months, non-string symbol template, unknown template field.
- Starter set: ZS, SJC, SOY (parameters in the spec) plus ZC, KC, CL (required) and ZW, ZM, ZL, SB, NG, GC **only if** confirmed: before writing each entry, look up the exchange's contract specification (CME Group / ICE product pages) for listed months and last-trading-day rule, and confirm the Yahoo symbol with one live chart request; cite the source URL in a TOML comment. Drop any entry that cannot be confirmed.

- [ ] **Step 1: Write the failing tests:** `test_every_builtin_loads` (each spec has months, a calendar in `CALENDARS`, an expiry in the right year range for every listed month of 2027); `test_zs_matches_reference` (`months == (1,3,5,7,8,9,11)`, `symbol("yahoo","ZSF27") == "ZSF27.CBT"`, `providers == ("yahoo","b3_mirror")`, `position_prefix == "SB"`, `mirror.spec.root == "SJC"`, `mirror.factor == 45.36`); `test_seed_maturities_match_rules` (**pin**: for each of `zs`, `sjc`, `soy` seed files, `spec.maturity(c) == stored maturity` for every distinct contract — skip if the file is absent); `test_published_expiry_dates` (parametrised, one row per confirmed starter instrument, each with a `# source:` comment); `test_override_merges_key_by_key` (override `ZS.providers` only, everything else intact); `test_new_root_from_overrides` (`ZR` table from the spec example); `test_override_mirror_is_resolved_after_merge` (override `SJC.months` breaks the mirror -> `ConfigError`); one `ConfigError` test per validation rule; `test_get_spec_unknown_root_raises`.
- [ ] **Step 2:** Run — FAIL.
- [ ] **Step 3:** Research and confirm the starter entries (Step note above); write `instruments.toml` and `instruments.py`; copy the seed files; update `.gitignore`. If the pin test shows a ZS date that differs between bshare's federal-calendar rule and the `us` calendar, stop and report it.
- [ ] **Step 4:** Run — PASS; `make check` green.
- [ ] **Step 5:** Commit `feat(m1a): instrument metadata and seed data`.

### Task 3: Result models and parquet storage

**Files:**
- Create: `src/commodities_quant/models.py`, `src/commodities_quant/storage.py`
- Test: `tests/test_models.py`, `tests/test_storage.py` (port `bshare/tests/test_storage.py`)

**Interfaces:**
- Produces (`models.py`): `CURVE_COLUMNS`, `HISTORY_COLUMNS`, `ContractQuote(contract, maturity, last_price)`, `CurveResult(ok: bool, curve: pd.DataFrame, error: str = "")`, `empty_history() -> pd.DataFrame` (zero rows, canonical dtypes).
- Produces (`storage.py`): `save_frame(df, path) -> bool`, `load_frame(path, columns=None) -> pd.DataFrame`, `save_history(df, path, *, force=False) -> bool`, `load_history(path) -> pd.DataFrame`, `merge_history(old, new, prefer: Literal["new", "old"] = "new") -> pd.DataFrame` — behaviour identical to `osbc/storage.py`.

- [ ] **Step 1:** Port the storage tests; add `test_empty_history_has_canonical_dtypes` and `test_seed_file_loads` (`load_history("data/curves/zs_curve_history.parquet")` has > 4000 rows and `HISTORY_COLUMNS`).
- [ ] **Step 2–4:** FAIL, port, PASS; `make check` green.
- [ ] **Step 5:** Commit `feat(m1a): result models and schema-checked parquet storage`.

### Task 4: Provider protocol and curve service

**Files:**
- Create: `src/commodities_quant/providers/__init__.py` (docstring only), `src/commodities_quant/providers/base.py`, `src/commodities_quant/curves.py`
- Test: `tests/test_curves.py` (port `bshare/tests/test_curves.py`)

**Interfaces:**
- Produces (`providers/base.py`): `class Provider(Protocol)`: `name: str`; `curve_history(self, spec: ContractSpec, start: dt.date, end: dt.date) -> pd.DataFrame`. `class ContractProvider(Provider, Protocol)`: `history(self, code: str, spec: ContractSpec) -> pd.Series` (float, tz-naive normalized DatetimeIndex, empty on failure). Optional `failed_dates: list[dt.date]` read with `getattr(p, "failed_dates", [])`.
- Produces (`curves.py`): `DEFAULT_N = 12`, `DEFAULT_LOOKBACK_DAYS = 7`; `CurveService(source: ContractProvider, spec: ContractSpec)` with `get_curve(base_date, n=DEFAULT_N) -> CurveResult`, `latest_curve(today, n=DEFAULT_N, max_lookback=DEFAULT_LOOKBACK_DAYS) -> CurveResult`, `build_history(start, end, n=DEFAULT_N) -> pd.DataFrame`. Contracts from `listed_contracts(..., spec)`, maturities from `spec.maturity`, sessions from `spec.is_session`.

- [ ] **Step 1:** Port the curve tests (fake source `history(code, spec)`); add `test_curve_for_non_soy_spec` (a `KC`-like spec with months `HKNUZ`: `get_curve` asks the fake only for KC codes).
- [ ] **Step 2–4:** FAIL, implement, PASS; `make check` green.
- [ ] **Step 5:** Commit `feat(m1a): provider protocol and curve service`.

### Task 5: Yahoo provider

**Files:**
- Create: `src/commodities_quant/providers/yahoo.py`; `uv add requests`
- Copy: `bshare/tests/fixtures/yahoo_zsf27_chart.json`, `yahoo_not_found.json` -> `tests/fixtures/`
- Test: `tests/test_yahoo.py` (port `test_yahoo_cme.py`), `tests/test_live_yahoo.py` (port `test_live_cme.py`, `live`; one live request per starter instrument with a Yahoo template)

**Interfaces:**
- Consumes: `ContractSpec.symbol`, `CurveService`, `empty_history`.
- Produces: `YahooProvider(session=None, timeout: float = 20.0, retries: int = 3, backoff: float = 1.0, sleep=time.sleep, now=<utc clock>, n: int = DEFAULT_N)`, `name = "yahoo"`; `history(code, spec) -> pd.Series` (symbol `spec.symbol("yahoo", code)`; `None` -> warning `"no Yahoo symbol for %s"`, empty); `curve_history(spec, start, end) = CurveService(self, spec).build_history(start, end, n=self.n)` (no template -> one warning, empty, no request).

- [ ] **Step 1:** Port the Yahoo tests (fake session). Add `test_spec_without_yahoo_template_returns_empty` (session that fails if called; warning in `caplog`), `test_symbol_comes_from_template` (a KC spec requests `KCH27.NYB`), `test_curve_history_builds_from_contracts` (fixture served for every symbol: rows only for listed contracts, `HISTORY_COLUMNS`).
- [ ] **Step 2–4:** FAIL, port `osbc/sources/yahoo_cme.py`, PASS; `make check` green.
- [ ] **Step 5:** Commit `feat(m1a): Yahoo chart provider`.

### Task 6: B3 provider and B3 mirror provider

**Files:**
- Create: `src/commodities_quant/providers/b3.py`, `src/commodities_quant/providers/b3_mirror.py`
- Copy: `bshare/tests/fixtures/b3_trade_information_20261204.csv` -> `tests/fixtures/`
- Test: `tests/test_b3.py`, `tests/test_b3_mirror.py` (port `test_b3.py` minus calendars, `test_b3_zs.py`), `tests/test_live_b3.py` (`live`)

**Interfaces:**
- Produces (`b3.py`): `BASE_URL`; `parse_settlement(content: bytes, spec: ContractSpec) -> pd.DataFrame` (rows whose ticker fully matches `spec.symbol_pattern("b3")`; contract = `spec.code(year, month)`; maturity = `spec.expiry`); `B3Provider(session=None, base_url=BASE_URL, pause: float = 0.3, timeout: float = 60.0, retries: int = 3, backoff: float = 2.0, sleep=time.sleep)`, `name = "b3"`, `fetch(day) -> bytes | None`, `day(day, spec) -> pd.DataFrame`, `curve_history(spec, start, end)`, `failed_dates: list[dt.date]`. No `b3` template -> warning + empty.
- Produces (`b3_mirror.py`): `mirror_to_spec(frame: pd.DataFrame, spec: ContractSpec) -> pd.DataFrame` (price × `spec.mirror.factor`, rounded to `tick` when set; contract codes rewritten to `spec.root`; maturities from `spec.expiry`); `B3MirrorProvider(b3: B3Provider | None = None, **b3_options)`, `name = "b3_mirror"`, `curve_history(spec, start, end) = mirror_to_spec(b3.curve_history(spec.mirror.spec, start, end), spec)` (no mirror -> warning + empty); `failed_dates` delegates.

- [ ] **Step 1:** Port the tests with specs from `load_instruments()`; `sjc_to_zs` expectations become `mirror_to_spec(..., zs_spec)` (same numbers: factor 45.36 = 1 / bshare's `BAG_PER_CENT_BUSHEL`). Add `test_parse_settlement_other_product` (a fixture line for a non-soy B3 ticker, e.g. `CCMH27`, parsed with a user spec `{"b3": "CCM{month}{yy}"}`), `test_parse_settlement_exact_root` (`SJCF27` is not matched by a spec whose template is `SJ{month}{yy}`), `test_mirror_without_mirror_returns_empty`.
- [ ] **Step 2–4:** FAIL, port, PASS; `make check` green.
- [ ] **Step 5:** Commit `feat(m1a): B3 settlement and mirror providers`.

### Task 7: CSV drop provider

**Files:**
- Create: `src/commodities_quant/providers/csv_drop.py`
- Test: `tests/test_csv_drop.py` (port)

**Interfaces:**
- Produces: `CsvProvider(path: str | Path)`, `name = "csv"`, `load() -> pd.DataFrame`, `curve_history(spec, start, end)` (rows with `parse_code(contract).root == spec.root`, dates in `[start, end]`, maturity from `spec.maturity`), `history(code, spec) -> pd.Series`.

- [ ] **Step 1:** Port the CSV tests; add `test_curve_history_filters_root_exactly` (CSV with `ZS`, `ZSA`-free mix incl. `SJC` rows: only the requested root returned).
- [ ] **Step 2–4:** FAIL, port, PASS; `make check` green.
- [ ] **Step 5:** Commit `feat(m1a): CSV drop provider`.

### Task 8: `config.toml` settings

**Files:**
- Create: `src/commodities_quant/config.py`
- Modify: `config.example.toml` (every key of the spec's example, commented), `.env.example` (`COMMODITIES_QUANT_CONFIG`, `COMMODITIES_QUANT_HOME`), `.gitignore` (`/config.toml`), `llms-full.txt` (a `<config>` entry per new env var, required by `tests/test_docs.py`)
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: `load_instruments`, `get_spec`.
- Produces: `CONFIG_ENV`, `HOME_ENV`; `Settings` frozen `(data_dir: Path, device: str, instruments: Mapping[str, ContractSpec], provider_options: Mapping[str, Mapping[str, Any]], source: Path | None)` with `spec(root) -> ContractSpec`, `history_path(root) -> Path` (`data_dir/"curves"/f"{root.lower()}_curve_history.parquet"`), `backfill_path(root) -> Path` (`data_dir/"backfill"/f"{root.lower()}_backfilled.parquet"`); `load_settings(path: str | Path | None = None) -> Settings`.
- Rules: search `path` > `$COMMODITIES_QUANT_CONFIG` > `./config.toml` > defaults. Allowed top-level keys `data_dir device providers instruments`. `[instruments.*]` go to `load_instruments(overrides)`. `data_dir` relative to the config file's directory; without a file `$COMMODITIES_QUANT_HOME/data`, else `./data` (absolute). `ConfigError`: explicit path missing, TOML syntax error, unknown top-level key, `device` not in `auto|cpu|gpu`, `providers.<name>` not a table, any metadata error.

- [ ] **Step 1:** Tests: `test_defaults_without_file`, `test_home_env_sets_data_dir`, `test_env_path_beats_cwd_file`, `test_argument_beats_env`, `test_instrument_override_and_addition` (spec example: `ZS.providers` overridden, `ZR` added, `settings.spec("zr").months == (1,3,5,7,9,11)`), `test_relative_data_dir_resolves_next_to_config` (Review Focus 3), one `ConfigError` test per rule, `test_history_and_backfill_paths`.
- [ ] **Step 2–4:** FAIL, implement, PASS; `make check` green.
- [ ] **Step 5:** Commit `feat(m1a): config.toml settings`.

### Task 9: Provider registry and priority fetch

**Files:**
- Modify: `src/commodities_quant/providers/__init__.py`
- Create: `src/commodities_quant/fetch.py`
- Test: `tests/test_providers.py`, `tests/test_fetch.py`

**Interfaces:**
- Produces (`providers/__init__.py`): `PROVIDERS: Mapping[str, Callable[..., Provider]]` = `{"yahoo": YahooProvider, "b3": B3Provider, "b3_mirror": B3MirrorProvider, "csv": CsvProvider}`; `build_provider(name, options, factories=PROVIDERS) -> Provider` (`ConfigError` for an unknown name or options the factory rejects with `TypeError`).
- Produces (`fetch.py`): `FetchResult` frozen `(history: pd.DataFrame, failed_dates: tuple[dt.date, ...], errors: tuple[str, ...])`; `fetch_history(spec, start, end, settings, factories=PROVIDERS) -> FetchResult`: providers in `spec.providers` order with `settings.provider_options.get(name, {})`; `merge_history(acc, frame, prefer="old")` so earlier providers win per `(base_date, contract)`; a provider raising anything: `logger.exception`, message in `errors`, next provider runs; empty `spec.providers` -> `ConfigError`.

- [ ] **Step 1:** Tests with fake factories: `test_earlier_provider_wins_conflicts`, `test_later_provider_fills_gaps`, `test_failing_provider_does_not_stop_others` (Review Focus 4), `test_failed_dates_are_collected`, `test_unknown_provider_name_raises_config_error`, `test_bad_options_raise_config_error`, `test_spec_without_providers_raises`.
- [ ] **Step 2–4:** FAIL, implement, PASS; `make check` green.
- [ ] **Step 5:** Commit `feat(m1a): provider registry and priority fetch`.

### Task 10: Backfill and CLI

**Files:**
- Create: `src/commodities_quant/backfill.py`
- Modify: `src/commodities_quant/cli.py`
- Test: `tests/test_backfill.py` (port), `tests/test_cli.py` (extend with the ported CLI tests)

**Interfaces:**
- Consumes: `ContractSpec`, `parse_code`, `same_month_previous_year`, storage, `load_settings`, `fetch_history`, `CurveService`.
- Produces (`backfill.py`): `RESULT_COLUMNS = ("base_date", "position", "contract", "maturity", "price", "source")`, `DEFAULT_TOLERANCE_BDAYS = 5`; `backfill_history(history, spec, n_positions: int | None = None, tolerance_bdays: int = 5) -> pd.DataFrame` (`ContractError` when `spec.backfill` is false; labels `f"{spec.position_prefix}{k:02d}"`; listing from `spec.months`; maturities from `spec.expiry`; rows of other roots dropped with a warning); `to_wide(result, value="price")`; `backfill_files(in_path, out_path, spec, n_positions=None) -> pd.DataFrame`.
- Produces (`cli.py`): `fetch ROOT [--start] [--end] [--config] [--out]`, `backfill ROOT [--n-positions 18] [--config] [--input] [--output]`, `show ROOT [--date] [--backfilled] [--config] [--input]` (prints unit and currency), `instruments [--config]` (root, name, exchange, months, unit, providers); callback keeps `--version`, adds `-v/--verbose`; seams `_today()` and `_factories()`. Exit codes: 0 ok (incl. "already up to date"), 1 nothing fetched / file missing / save failed, 2 bad arguments, unknown root, backfill of a non-backfill root, `ConfigError`. `fetch` merges the fetched rows into the stored file with fresh rows winning (spec call 3) and prints `failed_dates` and provider errors.

- [ ] **Step 1:** Port `bshare/tests/test_backfill.py` (ZS spec from `load_instruments()`) and `bshare/tests/test_cli.py` (`fetch-zs` -> `fetch ZS`; providers via `_factories`). Add:
```python
def test_backfill_non_backfill_spec_raises(instruments):
    with pytest.raises(ContractError, match="backfill"):
        backfill_history(empty_history(), instruments["SOY"])

def test_backfill_year_boundary_product():
    # synthetic spec: months "FG", expiry month_end n=0 offset -1, prefix "XX"; two years of fake prices
    out = backfill_history(history, spec, n_positions=2)
    assert set(out["position"]) == {"XX01", "XX02"}
    assert (out.loc[out["source"] == "backfilled", "price"] > 0).all()

def test_seed_backfill_reproduces(instruments):
    out = backfill_history(load_history("data/curves/zs_curve_history.parquet"), instruments["ZS"], n_positions=18)
    expected = load_frame("data/backfill/zs_backfilled.parquet")
    pd.testing.assert_frame_equal(out.reset_index(drop=True), expected, check_dtype=False)

def test_fetch_up_to_date_exits_zero(tmp_path, monkeypatch):   # Review Focus 2
    # config with data_dir in tmp_path; stored ZS history whose last base_date == _today()
    result = runner.invoke(app, ["fetch", "ZS", "--config", str(cfg)])
    assert result.exit_code == 0 and "up to date" in result.stdout
    assert load_history(path).equals(before)

def test_config_only_root_through_cli(tmp_path, monkeypatch):  # Review Focus 1
    # config.toml defines [instruments.ZR] (spec example) with providers = ["fake"]; _factories -> {"fake": FakeZR}
    assert runner.invoke(app, ["fetch", "ZR", "--config", str(cfg), "--start", ..., "--end", ...]).exit_code == 0
    assert runner.invoke(app, ["show", "ZR", "--config", str(cfg)]).exit_code == 0
    assert runner.invoke(app, ["backfill", "ZR", "--config", str(cfg)]).exit_code == 0
    assert (tmp_path / "data" / "backfill" / "zr_backfilled.parquet").exists()
```
- [ ] **Step 2:** Run — FAIL.
- [ ] **Step 3:** Port `osbc/backfill.py` (spec instead of `ZS_MONTHS`/`maturity`); rewrite `cli.py` from `osbc/__main__.py` around `load_settings` + `fetch_history`.
- [ ] **Step 4:** Run — PASS; `uv run commodities-quant show ZS` prints the 2026-12-07 curve; `uv run commodities-quant instruments` lists the starter set; `make check` green.
- [ ] **Step 5:** Commit `feat(m1a): generic proxy backfill and CLI commands`.

### Task 11: Notebook convention and notebook 01

**Files:**
- Create: `notebooks/_build/_common.py`, `notebooks/_build/01_data_layer.py`, `notebooks/01_data_layer.ipynb` (generated), `tests/test_notebooks.py`
- Modify: `Makefile` (`nb-01`, `notebooks`), `pyproject.toml` (groups `notebooks`, `dev`)

**Interfaces:**
- Produces (`_common.py`): `md(text)`, `code(src)`, `build(cells, path, *, execute=True, timeout=300) -> Path` (nbformat v4, kernel `python3`, executes with `nbclient.NotebookClient` in the repo root); `SETUP_CELL: str` (first code cell: `find_root()`, `sys.path` fallback, `NOTEBOOK_LIVE` switch, plotly template, `show()`, `captured_logs()`, scratch `TMP` dir — adapted from bshare's `02_package_usage.ipynb` cell 1).
- Notebook 01 sections (each **What / Why / code / Takeaway**, offline unless `NOTEBOOK_LIVE=1`): 1 instruments and metadata (table of the starter set; ZS spec; expiry rules); 2 config.toml and a user-defined instrument; 3 storage; 4 providers (Yahoo, B3, B3 mirror, CSV) on fixtures, live cells guarded; 5 priority fetch; 6 curves; 7 backfill on the seed data (wide table + plotly figure of `SB01..SB18`); 8 CLI (`subprocess`: `--help`, `instruments`, `show ZS`); 9 non-stop behaviour.
- `tests/test_notebooks.py`: for every `notebooks/*.ipynb`: `nbformat.validate`; every code cell has `execution_count`; no `error` outputs; < 8 MB; first code cell contains `find_root`; no private strings (home dir, `/users/`, `/home/`).

- [ ] **Step 1:** Write `tests/test_notebooks.py` (skips when no notebook exists) — SKIP.
- [ ] **Step 2:** Write `_common.py` and `01_data_layer.py`; `make nb-01`.
- [ ] **Step 3:** `uv run pytest tests/test_notebooks.py` — PASS; `make check` green.
- [ ] **Step 4:** Commit `feat(m1a): notebook convention and data-layer notebook`.

### Task 12: Docs, rules, wheel and Python 3.10 checks

**Files:**
- Modify: `AGENTS.md`, `README.md`, `llms.txt`, `llms-full.txt`, `docs/architecture.md`, `docs/roadmap.md`, `docs/development.md`

- [ ] **Step 1:** `AGENTS.md` hard rules: add "**Every feature ships unit tests and a notebook**"; add "**Products are data**: roots, months, expiry rules, units and symbols live in `instruments.toml` / `config.toml`, never in code"; reword "Licensed data stays local" to paid-vendor data (`data/vendor/`), merging "Secrets" into it; keep <= 10 rules.
- [ ] **Step 2:** `llms-full.txt`: one block per new public symbol; `README.md` quick start (list instruments, load the seed history, show a curve, backfill, add a product in `config.toml`); `docs/architecture.md` modules table and decisions log (metadata-driven products, parametric expiry rules); `docs/roadmap.md` M1 split into M1a (done) / M1b (paid providers); `docs/development.md` notebook workflow and how to add an instrument.
- [ ] **Step 3:** Wheel check (Review Focus 5): `uv build`; in a scratch venv `uv venv <scratch>/v && uv pip install --python <scratch>/v dist/*.whl typer` then `<scratch>/v/Scripts/commodities-quant instruments` lists the starter set; remove `dist/`.
- [ ] **Step 4:** `uv run --python 3.10 pytest -x -q` — PASS; `make check` green.
- [ ] **Step 5:** Commit `docs(m1a): document the free-data layer`.

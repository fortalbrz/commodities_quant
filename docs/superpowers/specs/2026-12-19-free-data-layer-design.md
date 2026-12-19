# Free-data layer (M1a) — design

Status: approved 2026-12-19, with one change by the author: **generic, not soybean-only** — any instrument a provider
lists must work (coffee `KC`, corn `ZC`, crude `CL`, ...); roots, contract months, expiry rules and units come from
metadata and config, never from code. Soybeans (`ZS`) are the first test case. Piece 1 of 3; piece 2 (paid providers:
Bloomberg, LSEG, Databento) and later milestones get their own specs.

## Intent

Give `commodities-quant` its data foundation: futures contracts, curve histories and continuous constant-position
series, from **free sources by default**, with a `config.toml` that selects and configures providers and instruments so
paid providers and new products plug in without touching the core. The reference implementation is the author's
`bshare` project (`D:\dev\git\bshare\src\osbc`): its Yahoo chart client, B3 sources, curve service, parquet storage and
proxy backfill are verified against real soybean data and are ported, not reinvented — with every soybean constant
replaced by instrument metadata. Its stochastic-volatility package (`osbc.gabillon`) is **out of scope**.

Why: research needs long, gap-free curve histories for many products; free sources only serve live contracts, so the
backfill and the B3 recovery of expired contracts are what make free data usable.

## Goals

- **Instrument metadata, not code.** One `ContractSpec` per root, built from data: exchange, holiday calendar (by
  name), listed months, expiry rule (one of a few parametric rule kinds), unit, currency, provider symbol templates,
  default provider order, backfill flag, optional mirror (cross-listing) conversion. Shipped as package data
  (`instruments.toml`), extended or overridden by `[instruments.<ROOT>]` tables in `config.toml`. A new product = a
  TOML table, no code.
- Starter set in `instruments.toml`: `ZS ZC ZW ZM ZL` (CBOT), `KC SB` (ICE US), `CL NG` (NYMEX), `GC` (COMEX),
  `SJC SOY` (B3). `ZS`, `SJC`, `SOY` are verified against stored data; the others carry the exchange rule text in a
  comment and are checked by loading tests and a few published expiry dates.
- Providers behind one protocol, free by default: Yahoo chart API (any root with a `yahoo` symbol template), B3 public
  settlement files (any root with a `b3` template), B3 mirror (a CME product recovered from its B3 cross-listing via the
  spec's `mirror` — today ZS from SJC), CSV drop (guaranteed fallback).
- `config.toml`: data directory, device, per-provider options, instrument additions/overrides (incl. provider order).
- Curve service (single date, latest, stacked history), parquet storage (schema-validated, atomic, corruption-safe),
  proxy backfill into constant positions `<ROOT>01..<ROOT>nn` for any root with a regular listing.
- CLI commands as thin shells over the library: `fetch ROOT`, `backfill ROOT`, `show ROOT`, `instruments`.
- Imported seed data from `bshare/data` committed under `data/`.
- Notebook convention (piece 3, delivered with this piece because every feature needs one): generator script,
  executed notebook committed with outputs, notebook test.

## Non-goals

- Verifying every starter instrument against stored history (only ZS/SJC/SOY have seed data); the user corrects
  metadata through `config.toml`.
- Product-specific code paths: if a product cannot be described by the metadata, the metadata grows a field.
- Paid-vendor adapters (piece 2). The provider protocol, symbol templates and config shape must accept them without
  core changes.
- Stochastic volatility, options, signals, backtests (later milestones).
- GPU: this layer is per-series pandas work, not heavy array work, so it runs on the CPU (AGENTS.md rule).

## Anti-goals

- Fabricated prices: no carry-forward of an older quote onto a date; backfilled cells are always flagged
  `source="backfilled"` and never overwrite actual prices.
- Silent loss of the accumulated history (a corrupt or unreadable parquet is never overwritten without `force`).
- Unsettled intraday bars stored as closes; daylight-saving date shifts.
- Recoverable data problems raised as exceptions (non-stop batch: log + sentinel/empty result).
- Hard-coded roots, months or units anywhere outside `instruments.toml` and tests.

## Constraints

- Python >= 3.10; core stays numpy-first; new dependencies are added only with the code that imports them:
  `pandas`, `pyarrow`, `requests` (core), `tomli` on Python 3.10 only (metadata and config are TOML).
  Notebook tooling (`nbformat`, `nbclient`, `ipykernel`, `plotly`) goes to a `notebooks` dependency group;
  `nbformat` also to `dev` (the notebook test reads notebooks).
- Errors: `ContractError(CommoditiesQuantError, ValueError)` for malformed codes, unknown roots and unsupported
  operations on a root (backfill of a non-backfill root); `ConfigError(CommoditiesQuantError)` for invalid
  configuration or metadata. Everything else — including a provider asked for a root it has no symbol template for —
  is a logged warning and a sentinel or empty result.
- Offline tests only (fakes, fixtures copied from bshare); network tests behind the `live` marker. Coverage >= 90 %.
- No hidden clocks: "today" is a parameter (CLI has one `_today()` seam).

## Approaches considered

1. **Port bshare's modules; describe products with data-driven specs** (chosen). Keeps every verified fix (time zones,
   unsettled bar, B3 retention, corruption guard); generalisation replaces the hard-coded ZS constants by
   `ContractSpec` lookups, and the specs come from TOML with parametric expiry rules.
2. **Specs in Python (one registry entry + expiry function per product).** Simpler typing, but every new product is
   a code change and a release; rejected by the author ("from config/metadata, not hard-coded").
3. **Use the `yfinance` library instead of the raw chart API.** Less code, but loses bshare's verified handling
   (daylight-saving date shift, weekly-bar downgrade on `range=max`, unsettled bar) and adds a heavier dependency
   whose behaviour changes between releases. Rejected.

## Design

### Instrument metadata

`src/commodities_quant/instruments.toml` (package data), one table per root:

```toml
[ZS]
name = "Soybeans"
exchange = "CBOT"
calendar = "us"                 # us | b3 | weekdays
months = "FHKNQUX"              # listed delivery months as month codes
unit = "USc/bu"
currency = "USD"
expiry = { rule = "business_days_before", day = 15, n = 1 }   # last trading day: business day before the 15th
symbols = { yahoo = "{root}{month}{yy}.CBT" }
providers = ["yahoo", "b3_mirror"]                           # default order; first wins on conflicts
mirror = { root = "SJC", factor = 45.36, tick = 0.25 }       # ZS (USc/bu) = SJC (US$/60 kg bag) * 45.36
backfill = true
position_prefix = "SB"                                      # labels SB01..; defaults to the root
```

- **Expiry rule kinds** (`rule` + parameters, all counted on the instrument's calendar):
  `business_days_before` (`day`, `n`, `month_offset = 0`, `n_if_holiday`): the n-th session strictly before day `day`
  of the contract month shifted by `month_offset`; `n_if_holiday` replaces `n` when that day is not a session
  (NYMEX crude). `business_days_before_month_end` (`n`, `month_offset = 0`): last session of the month, then `n`
  sessions back. `day_of_month` (`day`, `month_offset = 0`): that day, moved to the next session if it has none.
  ZS = before-15th n=1; SJC = before day 1, n=2; SOY = day 16, offset -1; CL = before day 25, offset -1, n=3,
  n_if_holiday=4; NG = before day 1, n=3; GC = month end, n=2; KC = month end, n=8; SB = month end, n=0, offset -1.
- **Calendars** by name: `us` (bshare's CME grain closures; used for all US exchanges, documented as an
  approximation outside CBOT), `b3` (Easter-based B3 closures), `weekdays` (no holidays; the fallback for a user
  instrument on another exchange).
- **Symbol templates** use `{root} {month} {yy} {yyyy} {code}`. Providers render them to request a contract and turn
  them into a regex to recognise contracts in bulk files (B3). Piece 2 adds `bloomberg`, `lseg`, ... keys.
- **Mirror**: `root` (the cross-listed contract), `factor` (mirror price -> this root's price), `tick` (rounding of the
  converted price, or absent). `load_instruments` resolves `root` to the mirror's own `ContractSpec` (after config
  overrides), so the mirror provider never looks anything up; an unknown mirror root or different months ->
  `ConfigError`.
- `backfill` defaults to `true`; `false` for products without a regular listing (SOY lists irregular months, so
  "same month previous year" is undefined). Positions are labelled `<position_prefix>01..`; `position_prefix`
  defaults to the root (ZS keeps the author's `SB`, so the seed backfill file is unchanged).
- Unknown keys, an unknown rule kind or calendar, a malformed month string, missing required keys (`exchange`,
  `calendar`, `months`, `expiry`, `unit`) -> `ConfigError`.

`config.toml` may add roots or override keys of built-in ones, key by key at the top level of each table (an override
of `expiry` replaces the whole rule).

### Modules (`src/commodities_quant/`)

| Module | Ported from | Responsibility |
|---|---|---|
| `calendars.py` | `osbc/contracts.py`, `osbc/sources/b3.py` | Holiday calendars `us` / `b3` / `weekdays`; `CALENDARS` name -> session predicate. |
| `contracts.py` | `osbc/contracts.py` | Month codes, `ContractId`, `contract_code`, `parse_code` (root = all but the last 3 characters), `ExpiryRule`, `Mirror`, `ContractSpec` (+ `expiry(year, month)`, `symbol(provider, code)`), `listed_contracts(base_date, n, spec)`, `same_month_previous_year`. |
| `instruments.py` | new | `load_instruments(overrides=None) -> Mapping[str, ContractSpec]` (package TOML via `importlib.resources` + overrides, validated, mirrors resolved), `get_spec(instruments, root)`. No module-level default registry: below the CLI / `Settings` boundary code receives `ContractSpec` objects, never a root to look up. |
| `models.py` | `osbc/models.py` | `CURVE_COLUMNS`, `HISTORY_COLUMNS`, `ContractQuote`, `CurveResult` (sentinel), `empty_history()`. |
| `storage.py` | `osbc/storage.py` | `save_frame`/`load_frame` (atomic), `save_history`/`load_history` (schema-checked, `force`), `merge_history(prefer=)`. |
| `providers/base.py` | `osbc/sources/base.py` | `Provider` protocol: `curve_history(spec, start, end) -> HISTORY frame`; `ContractProvider` adds `history(code, spec)`. |
| `providers/yahoo.py` | `osbc/sources/yahoo_cme.py` | `YahooProvider`: chart API, symbol from `spec.symbols["yahoo"]`. |
| `providers/b3.py` | `osbc/sources/b3.py` | `B3Provider`: daily consolidated file, settlements for any spec with a `b3` template, `failed_dates`. |
| `providers/b3_mirror.py` | `osbc/sources/b3_zs.py` | `B3MirrorProvider`: a product's settlements recovered from its B3 cross-listing (`spec.mirror`). |
| `providers/csv_drop.py` | `osbc/sources/csv_drop.py` | `CsvProvider(path)`. |
| `providers/__init__.py` | new | `PROVIDERS` name -> factory(options); `build_provider`; unknown name -> `ConfigError`. Piece 2 adds entries. |
| `config.py` | new | `Settings` (frozen): `data_dir`, `device`, `instruments`, `provider_options`, `source`; `load_settings(path=None)`. |
| `fetch.py` | new | `fetch_history(root, start, end, settings)`: the spec's providers in order, earlier wins per `(base_date, contract)`. |
| `curves.py` | `osbc/curves.py` | `CurveService(source, spec)`: `get_curve`, `latest_curve`, `build_history`. |
| `backfill.py` | `osbc/backfill.py` | `backfill_history(history, spec, n_positions, tolerance_bdays)`, `to_wide`, `backfill_files`. Months, maturities and labels from the spec. |
| `cli.py` | `osbc/__main__.py` | `fetch ROOT`, `backfill ROOT`, `show ROOT`, `instruments`; exit codes 0/1/2. |

### `config.toml`

Search order: `path` argument > `$COMMODITIES_QUANT_CONFIG` > `./config.toml` > built-in defaults (free providers).
`config.toml` holds no secrets (paid-provider credentials are environment variables) and is git-ignored, being
per-machine; `config.example.toml` documents every key and is committed. Invalid file -> `ConfigError` before work
starts.

```toml
data_dir = "data"          # curves/, backfill/ live here; relative to the config file's directory
device = "auto"            # auto | cpu | gpu (COMMODITIES_QUANT_DEVICE overrides)

[providers.yahoo]
timeout = 20.0
retries = 3

[providers.b3]
timeout = 30.0

[providers.csv]
path = "data/drop/curves.csv"

[instruments.ZS]           # override a built-in key
providers = ["yahoo", "b3_mirror", "csv"]

[instruments.ZR]           # add a product: no code needed
name = "Rough rice"
exchange = "CBOT"
calendar = "us"
months = "FHKNUX"
unit = "US$/cwt"
expiry = { rule = "business_days_before", day = 15, n = 1 }
symbols = { yahoo = "{root}{month}{yy}.CBT" }
providers = ["yahoo"]
```

### Data

Copy `bshare/data/curves/{zs,sjc,soy_santos}_curve_history.parquet` to `data/curves/{zs,sjc,soy}_curve_history.parquet`
and `bshare/data/backfill/sb_curve_backfilled.parquet` to `data/backfill/zs_backfilled.parquet` (content unchanged),
and commit them (free public data, 96 KB). Paths: `curves/<root>_curve_history.parquet`,
`backfill/<root>_backfilled.parquet` (lower-case root, so ICE sugar `SB` never collides with the old soybean label).
`.gitignore`: stop ignoring `/data/` and `*.parquet`; ignore `data/cache/`, `data/vendor/` (piece 2 paid data),
`data/drop/` and `config.toml`. AGENTS.md "Licensed data stays local" is reworded to cover paid-vendor data only.

### Notebook convention

- `notebooks/_build/<NN>_<topic>.py` builds the notebook with `nbformat`, executes it with `nbclient` (offline;
  network cells guarded by `NOTEBOOK_LIVE=1`) and writes `notebooks/<NN>_<topic>.ipynb` with outputs.
- First cell: `find_root()`, imports, plotly template, scratch dir (`tempfile`) — notebooks never write into `data/`.
- Sections per module: **What / Why / code / Takeaway**, as in bshare's `02_package_usage.ipynb`.
- `tests/test_notebooks.py`: valid nbformat, every code cell executed, no error outputs, < 8 MB, no private paths
  (home dir, user name), first code cell contains `find_root`.
- Makefile: `nb-01`, `notebooks`. AGENTS.md hard rule: every new feature ships unit tests **and** a notebook.
- This piece's notebook: `notebooks/01_data_layer.ipynb` (instruments and metadata, a user-defined instrument from
  config, storage, providers, fetch, curves, backfill, CLI, non-stop behaviour).

### Tests

Port bshare's `test_contracts`, `test_storage`, `test_yahoo_cme`, `test_b3`, `test_b3_zs`, `test_csv_drop`,
`test_curves`, `test_backfill`, `test_cli` and the fixtures (`b3_trade_information_20261204.csv`,
`yahoo_zsf27_chart.json`, `yahoo_not_found.json`), adapted to the new names; add `test_calendars`, `test_instruments`
(every starter spec loads; published expiry dates with their source; overrides and validation; seed-maturity pin), `test_config`,
`test_providers`, `test_fetch`, `test_notebooks`. Genericity is pinned by tests that run the same code paths on a
non-soybean root (Yahoo symbol for `KC`, B3 parsing of a non-soy ticker, backfill of a synthetic two-month product
whose expiry falls in the previous month, a root defined only in a temporary `config.toml` through the CLI). Roots
are matched exactly in bulk files (`parse_code(...).root == spec.root`, templates regex-escaped). The built wheel is
checked to contain `instruments.toml`.
Live tests (`test_live_*`) port with the `live` marker.

## Calls made after the builder check (author: please check)

1. **Backfill needs a regular listing.** `ContractSpec.backfill` is `false` for SOY (irregular B3 listing: only H/K/X
   seen) and `backfill SOY` refuses (`ContractError` / exit code 2). SJC is backfillable by metadata but its role is
   to feed ZS through the mirror.
2. **Provider protocol = bulk first.** Every provider implements `curve_history(spec, start, end) -> HISTORY frame`
   (the shape bulk vendors in piece 2 also have). Per-contract providers (Yahoo, CSV) also expose `history(code, spec)`;
   Yahoo's `curve_history` is built from `listed_contracts` + `history` through the curve logic. Factories take
   `options` only; dates and specs go to the call, never to constructors. A provider with no symbol template for the
   spec logs a warning and returns an empty frame.
3. **Merging: priority within a run, fresh beats stored.** Within one `fetch`, the spec's provider order wins per
   `(base_date, contract)`; the merged result then replaces stored rows on the same key (bshare's verified behaviour).
   The history schema stays unchanged (seed data compatible); a provenance column is reconsidered in piece 2, when
   free and paid data can mix.
4. **`data_dir` without a config file** resolves to `$COMMODITIES_QUANT_HOME/data` if set, else `./data` (current
   directory). Seed data is **not** shipped in the wheel/sdist; whether Yahoo-derived data may be redistributed on PyPI
   is decided at release (M5).
5. **Position labels from metadata.** `position_prefix` defaults to the root; ZS keeps `SB` (the author's
   convention and the seed file). One line in `config.toml` switches it.
6. **Expiry rules are pinned to the reference.** A test asserts `spec.expiry(y, m)` equals the stored `maturity` of
   every contract in the three seed files (bshare's ZS rule used the US federal calendar; ours uses the CME grain
   calendar). Starter instruments other than ZS/SJC/SOY ship only if their rule, months and Yahoo symbol are
   confirmed from the exchange's published specs (cited in `instruments.toml`) and one live Yahoo request; KC, ZC and
   CL are required.

## Left to the builder

Internal helper names, test organisation, exact docstrings, CLI option spelling beyond the commands above, notebook
figure choices.

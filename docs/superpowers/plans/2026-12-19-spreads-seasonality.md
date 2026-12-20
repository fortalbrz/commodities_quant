# Spreads, seasonality and statistics (M2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Multi-leg spread series in a declared unit with tradable P&L, seasonal profiles, and ADF / Engle-Granger /
half-life statistics, generic over any instrument.

**Architecture:** `units.py` parses price units; `spreads.py` loads spread tables (`spreads.toml` + `config.toml
[spreads]`) and books a package of contracts per date, driven by the first leg's roll cycle (reusing
`rolls.held_contracts` and `continuous.actual_prices`); `seasonality.py` and `stats.py` take plain Series/DataFrames.
CLI and notebook 03 wrap them.

**Tech Stack:** Python ≥ 3.10, pandas, NumPy/CuPy via `array_module`, statsmodels (new `stats` extra), typer, plotly
(notebooks).

**Spec:** `docs/superpowers/specs/2026-12-19-spreads-seasonality-design.md` (read its "Calls made after the builder
check" 1–6 and decision table 1–9).

## Global Constraints

- `make check` green after every task (ruff format → ruff check → pyrefly → pytest, coverage ≥ 90 %).
- Errors only from the hierarchy in `errors.py`; data problems logged and returned as NaN/empty, never raised.
- Products and spreads are data: no root or spread name special-cased outside tests, notebooks and TOML.
- No look-ahead: row `t` uses prices dated ≤ t only (adjusted levels excepted, documented as chart-only).
- One currency per spread (no FX); leg quantities are user data, no density tables.
- statsmodels only in the `stats` extra, imported lazily; half-life must not need it.
- Never commit to `main`; push `feat/m2-spreads-seasonality` after every commit.

## Review Focus

1. A spread whose legs trade on different calendars (SOY on B3, ZS on CBOT): rows are common dates and pnl spans a
   one-exchange holiday (Task 3, `test_rows_are_common_dates_and_pnl_spans_gaps`).
2. A config-only spread over a config-only root goes through `spread` and `seasonal` in the CLI (Task 6,
   `test_config_only_spread_through_cli`).
3. A leg that would roll before the driver, or mixed currencies, or a quantity unit not convertible to the leg's price
   unit: `ConfigError` at load, naming spread and leg (Task 2, `test_invalid_spread_tables`).
4. Perturbing every price after `t` leaves `value, pnl, rolled, contract_i, price_i` up to `t` unchanged (Task 3,
   `test_no_look_ahead_spread`).
5. `half_life` on columns with NaNs, a constant column and a random walk returns per-column NaN / inf without raising,
   identically on CPU and GPU (Task 5, `test_half_life_edge_columns`).

---

### Task 1: Units

**Files:** Create `src/commodities_quant/units.py`; Modify `src/commodities_quant/errors.py`; Test `tests/test_units.py`

**Interfaces:**
- Produces: `PriceUnit(currency: str, scale: float, quantity: str)` (frozen); `parse_price_unit(text: str) ->
  PriceUnit`; `quantity_factor(from_q: str, to_q: str) -> float` (how many `to_q` in one `from_q`);
  `price_factor(leg: PriceUnit, qty_unit: str, out: PriceUnit) -> float` (multiplier turning "price × qty in qty_unit"
  into output currency units); `UnitError(ConfigError)`; `DependencyError(CommoditiesQuantError, ImportError)`.

- [ ] **Step 1: Failing tests:** `test_every_builtin_unit_parses` (all `load_instruments()` units);
  `test_parse` (`"USc/bu"` → `("USD", 0.01, "bu")`, `"US$/st"`, `"US$/bag"`, `"R$/sc"` → `("BRL", 1, "bag")` alias);
  `test_quantity_factor` (`44 lb → 0.022 st`: `44 * quantity_factor("lb", "st") == approx(0.022)`; `bbl → gal = 42`;
  `bag → kg = 60`; `t → lb = 2204.62262`; `ozt → lb`); `test_price_factor` (ZL `USc/lb`, qty unit `lb`, out `US$/bu`
  → `0.01`; ZM `US$/st`, `lb` → `0.0005`); `test_unit_errors` (`"US$/xyz"`, `"EUR/bu"`, `quantity_factor("bu","lb")`,
  `price_factor` across currencies → `UnitError`, which is a `ConfigError`).
- [ ] **Step 2:** FAIL (import error). **Step 3:** Implement. Registry: mass in kg (`lb 0.45359237, kg 1, t 1000,
  st 907.18474, cwt 45.359237, ozt 0.0311034768, bag 60`, alias `sc`), volume in gal (`gal 1, bbl 42`), energy
  (`MMBtu 1`), `bu` alone. Currencies: `US$` (USD, 1), `USc` (USD, 0.01), `R$` (BRL, 1).
- [ ] **Step 4:** PASS. **Step 5:** Commit `feat(m2): price units and quantity conversion`.

### Task 2: Spread metadata

**Files:** Create `src/commodities_quant/spreads.py`, `src/commodities_quant/spreads.toml`; Modify
`src/commodities_quant/config.py` (`_KEYS` gains `"spreads"`, `Settings.spreads`, `Settings.spread(name)`,
`Settings.spread_path(name, depth)` → `data_dir/spreads/<name>_c<depth>.parquet`), `config.example.toml`,
`pyproject.toml` (package data includes `spreads.toml` if needed); Test `tests/test_spreads_metadata.py`

**Interfaces:**
- Consumes: `ContractSpec`, `load_instruments`, `units.parse_price_unit/price_factor`, `ROLL_CHECK_YEARS`.
- Produces: `SpreadLeg(root: str, qty: float, unit: str, months: tuple[int, ...] = (), offset: int = 0)`;
  `SpreadSpec(name: str, title: str, unit: str, legs: tuple[SpreadLeg, ...], roll_months: tuple[int, ...] = (),
  specs: Mapping[str, ContractSpec])` (frozen) with `.driver -> ContractSpec` (driver spec with `roll_months`
  applied via `dataclasses.replace`), `.coefficients -> tuple[float, ...]`, `.package(driver_code: str) ->
  tuple[str, ...]`; `load_spreads(overrides=None, instruments=None) -> Mapping[str, SpreadSpec]`;
  `get_spread(spreads, name) -> SpreadSpec` (case-insensitive, `ConfigError` if unknown).

`package(driver_code)`: leg 0 → the driver code; a leg on the driver root with `offset = k` → the k-th next cycle
contract; another root → the first contract of that root in its `months` (else its listing) whose delivery month is
on/after the driver's (same or later year).

- [ ] **Step 1: Failing tests:** `test_builtin_spreads_load` (`crush`, `fob_premium` present; `crush.coefficients ==
  approx((-0.01, 0.022, 0.11))` for ZS `USc/bu`, ZM `US$/st` × 44 lb, ZL `USc/lb` × 11 lb into `US$/bu`;
  `fob_premium.coefficients == approx((1.0, -0.367437))`); `test_crush_pairing` (`package("ZSX27") == ("ZSX27",
  "ZMZ27", "ZLZ27")`, `package("ZSF27") == ("ZSF27", "ZMF27", "ZLF27")`, `package("ZSQ27")` → Q for all);
  `test_fob_pairing` (driver cycle `HKX`; `package("SOYK27") == ("SOYK27", "ZSK27")`); `test_offset_leg`
  (`{root=ZS, qty=1}`, `{root=ZS, qty=-1, offset=1}` → `package("ZSN27") == ("ZSN27", "ZSQ27")`);
  `test_override_merges_and_config_only_spread` (config adds `[spreads.oil_share]` over a config-only root);
  `test_invalid_spread_tables` (parametrised, each → `ConfigError` with the spread name in the message: unknown root,
  one leg, `qty = 0`, mixed currencies (a BRL root), `unit = "bu"` on ZM, `months` not listed, `offset` on a non-driver
  root, a leg whose paired contract rolls before the driver's roll — e.g. driver CL with a leg on a config root whose
  roll is 20 sessions before expiry); `test_settings_spread_path`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement; built-ins in `spreads.toml`: `crush` (spec), `fob_premium` (SOY +1 `t`,
  ZS −36.7437 `bu`, unit `US$/t`, `roll_months = "HKX"`), source comments. Leg validity per call 3 over
  `ROLL_CHECK_YEARS` × driver cycle.
- [ ] **Step 4:** PASS. **Step 5:** Commit `feat(m2): spreads as metadata`.

### Task 3: Spread series

**Files:** Modify `src/commodities_quant/spreads.py`; Test `tests/test_spreads.py`

**Interfaces:**
- Consumes: Task 2; `rolls.held_contracts`, `continuous.actual_prices`.
- Produces: `SPREAD_BASE_COLUMNS = ("base_date", "value", "pnl", "rolled", "difference_adjusted")` followed by
  `contract_1, price_1, …`; `spread_contracts(spread, day, depth=1) -> tuple[str, ...]`;
  `spread_series(histories: Mapping[str, DataFrame], spread, depth=1, contracts: Sequence[str] | None = None) ->
  DataFrame`; `calendar_spread(history, spec, near=1, far=2) -> DataFrame` (`ContractError` unless 1 ≤ near < far).

- [ ] **Step 1: Failing tests** (synthetic histories via the `tests/test_continuous.py` helpers):
  `test_value_on_hand_numbers` (ZS 1000 c/bu, ZM 300 $/st, ZL 40 c/lb → value `0.022*300 + 0.11*40 − 10 = 1.0`);
  `test_package_rolls_on_driver_roll_date` (crush around ZSX27's roll: `rolled` only on that date; the row after books
  ZSF28/ZMF28/ZLF28); `test_pnl_is_booked_package_change` (across the roll: `pnl == Σ c_i ΔP_i` of the booked codes;
  `difference_adjusted.diff() == pnl`); `test_missing_leg_price_gives_nan`; `test_rows_are_common_dates_and_pnl_spans_gaps`
  (SOY/ZS frames where one date exists only in ZS: no row there, the next row's pnl = change since the previous common
  date); `test_no_look_ahead_spread` (5 cut dates, prices after the cut × 1.37); `test_fixed_package` (contracts
  `("ZSN27","ZMN27","ZLN27")`: every row books them, `rolled` all false; codes of wrong roots → `ContractError`);
  `test_calendar_spread` (`near=1, far=2` on ZS equals price_1 − price_2; bad near/far raise);
  `test_backfilled_and_missing_roots` (backfilled rows ignored; a leg root absent from `histories` → empty frame with
  the columns, logged).
- [ ] **Step 2:** FAIL. **Step 3:** Implement: common dates = intersection of each leg's `actual_prices` dates;
  driver codes via `held_contracts(spread.driver, days, depth)`; booked = previous row's package; value/pnl from the
  booked codes; leading rows before the first complete value trimmed; `difference_adjusted` as in `continuous.py`
  (anchored at last value, NaN pnl breaks the chain).
- [ ] **Step 4:** PASS. **Step 5:** Commit `feat(m2): spread series with tradable pnl`.

### Task 4: Seasonality

**Files:** Create `src/commodities_quant/seasonality.py`; Test `tests/test_seasonality.py`

**Interfaces:**
- Produces: `BUCKETS = ("month", "week", "dayofyear")`; `seasonal_profile(increments: Series, by="month") ->
  DataFrame[years, mean, median, std, q25, q75, hit_rate]` (index bucket 1..12 / 1..53 / 1..366, `hit_rate` = share of
  years with a positive sum); `seasonal_paths(level: Series, by="dayofyear") -> DataFrame` (bucket × year, rebased to
  each year's first value); `expanding_seasonal(increments: Series, by="month", min_years=3) -> Series`. `ConfigError`
  for an unknown `by` or a non-datetime index.

- [ ] **Step 1: Failing tests:** `test_profile_known_means` (synthetic daily increments: January sums 1.0 in every
  year, July −0.5 → mean/median 1.0 / −0.5, hit_rate 1.0 / 0.0, years = number of years); `test_week_and_doy_buckets`
  (ISO week; Dec 31 of a leap year → 366); `test_paths_rebased` (each year's column starts at 0);
  `test_expanding_uses_only_earlier_years` (value at a date in year Y equals the mean over years < Y; NaN while fewer
  than `min_years`; changing year-Y data leaves year-Y values unchanged); `test_bad_bucket_raises`; `test_nan_increments_skipped`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement with pandas groupby on (year, bucket); week = ISO week, year = ISO
  year for `week`. **Step 4:** PASS. **Step 5:** Commit `feat(m2): seasonal profiles`.

### Task 5: Statistics

**Files:** Create `src/commodities_quant/stats.py`; Modify `pyproject.toml` (extra `stats = ["statsmodels>=0.14"]`,
`all` includes it; `uv lock`); Test `tests/test_stats.py`

**Interfaces:**
- Produces: `half_life(x: Series | DataFrame | ndarray, device: str | None = None) -> float | Series | ndarray`;
  `AdfResult(stat, pvalue, lags, nobs, critical)`; `adf(x, regression="c", autolag="AIC") -> AdfResult`;
  `CointResult(stat, pvalue, critical, beta, alpha, residual: Series, half_life: float)`; `engle_granger(y, x,
  trend="c") -> CointResult`.

- [ ] **Step 1: Failing tests:** `test_half_life_ar1` (simulated `x_t = 0.9 x_{t−1} + ε`, 20 000 points, seeded
  `np.random.default_rng(3)`: half-life ≈ `ln 2 / −ln 0.9 = 6.58` within 5 %); `test_half_life_columns` (DataFrame of
  phis 0.5/0.9/0.97 → three values in order); `test_half_life_edge_columns` (a NaN-holed column equals the NaN-dropped
  result; a constant column → NaN; a random walk → inf or > 1000; fewer than 10 points → NaN; CPU/GPU parity
  `rtol=1e-9`, GPU part skipped without CUDA); `test_adf` (stationary AR(1) p < 0.01; random walk p > 0.1);
  `test_engle_granger_recovers_beta` (y = 2x + AR(1) noise: beta ≈ 2 within 1 %, p < 0.01, residual index = input
  index); `test_missing_statsmodels_raises_dependency_error` (monkeypatch import to fail → `DependencyError` naming
  `commodities-quant[stats]`).
- [ ] **Step 2:** FAIL. **Step 3:** Implement half-life as a column-wise masked OLS on `xp` (one pass, no Python loop
  over rows); statsmodels lazily inside `adf`/`engle_granger` (`adfuller`, `coint`, OLS via numpy).
- [ ] **Step 4:** PASS. **Step 5:** Commit `feat(m2): adf, engle-granger and half-life`.

### Task 6: Seed data and CLI

**Files:** Create `data/curves/zm_curve_history.parquet`, `data/curves/zl_curve_history.parquet` (CL/RB/HO seed: Task 7)
Task 7 adds the crack); Modify `src/commodities_quant/cli.py`; Test `tests/test_cli.py`

**Interfaces:**
- Consumes: Tasks 2–5; `Settings.spread_path`.
- Produces: commands `spread NAME [--depth 1] [--config] [--output]`, `spreads [--config]`, `seasonal TARGET [--by
  month] [--depth 1] [--config] [--input]`.

- [ ] **Step 1:** Fetch the seed once: `commodities-quant fetch ZM --start 2025-01-01` and the same for ZL (live
  Yahoo; only live contracts come back); check row counts and dates; commit the parquet files with the task.
- [ ] **Step 2: Failing tests:** `test_spread_command` (fake ZS/ZM/ZL histories → file written, summary shows unit
  `US$/bu` and the last package); `test_spreads_lists_builtins_and_config`; `test_spread_missing_leg_history_exits_1`;
  `test_spread_unknown_name_exits_2`; `test_seasonal_root_and_spread` (prints 12 month rows; `--by week`);
  `test_config_only_spread_through_cli`.
- [ ] **Step 3:** FAIL. **Step 4:** Implement (same exit-code helpers as `continuous`/`carry`). **Step 5:** PASS; run
  `spread crush` and `spread fob_premium` on the seed by hand. **Step 6:** Commit `feat(m2): spread and seasonal CLI,
  ZM/ZL seed`.

### Task 7: RBOB, ULSD and the 3:2:1 crack

Research (2026-12-19): NYMEX 191102.F / 150102.F, "No trades ... shall be made after the last business day of the month
preceding the delivery month" (NYMEX Submission #12-387, CFTC-hosted:
https://www.cftc.gov/sites/default/files/stellent/groups/public/@rulesandproducts/documents/ifdocs/rul111412nymex001.pdf);
all calendar months; 42,000 US gallons; "dollars and cents per gallon". Published dates (TradingView contract lists,
matching ICE look-alikes): F27 2026-12-31, H27 2027-02-26, M27 2027-05-28 (Memorial Day 05-31), J29 2029-03-29 (Good
Friday 03-30).

**Files:** Modify `src/commodities_quant/instruments.toml` (`[RB]`, `[HO]`: `calendar = "us"`, `months =
"FGHJKMNQUVXZ"`, `unit = "US$/gal"`, `expiry = { rule = "business_days_before_month_end", n = 0, month_offset = -1 }`,
`symbols = { yahoo = "{root}{month}{yy}.NYM" }`, `providers = ["yahoo"]`, default roll),
`src/commodities_quant/spreads.toml` (`[crack321]`: CL −1 `bbl`, RB +28 `gal`, HO +14 `gal`, unit `US$/bbl`); Test
`tests/test_instruments.py`, `tests/test_spreads_metadata.py`; seed `data/curves/{cl,rb,ho}_curve_history.parquet`.

- [ ] **Step 1: Failing tests:** `test_rb_ho_published_dates` (RBF27/HOF27 = 2026-12-31, RBH27 = 2027-02-26,
  HOM27 = 2027-05-28, RBJ29 = 2029-03-29); `test_rb_ho_listed` (months, unit, `RBF27.NYM`); `test_crack321`
  (`coefficients == approx((-1, 28, 14))`, `package("CLG27") == ("CLG27", "RBG27", "HOG27")`).
- [ ] **Step 2:** FAIL. **Step 3:** Implement; live check `pytest -m live -k "RB or HO"` (add RB, HO to the live
  parametrisation). **Step 4:** PASS; fetch the CL/RB/HO seed (`--start 2025-01-01`). **Step 5:** Commit
  `feat(m2): RBOB, ULSD and the 3:2:1 crack`.

### Task 8: Notebook 03

**Files:** Create `notebooks/_build/03_spreads_and_seasonality.py`, `notebooks/03_spreads_and_seasonality.ipynb`;
Modify `Makefile` (`nb-03`, `notebooks: nb-01 nb-02 nb-03`).

- [ ] **Step 1:** Sections (What / Why / code / Takeaway): units and conversion; spread tables; crush at depths 1–4
  and the fixed N27 package (figure); FOB premium SOY vs ZS (figure, common dates); calendar spread ZS 1–2; seasonal
  profile of ZS log returns (`min_years=1`) and of synthetic data with `expanding_seasonal`; half-life / ADF /
  Engle-Granger on the FOB premium legs; CLI; non-stop behaviour.
- [ ] **Step 2:** `make nb-03` → 0 error outputs; `uv run pytest tests/test_notebooks.py` PASS.
- [ ] **Step 3:** Commit `feat(m2): spreads and seasonality notebook`.

### Task 9: Docs and checks

**Files:** Modify `README.md`, `llms.txt`, `llms-full.txt`, `docs/architecture.md`, `docs/roadmap.md`,
`docs/development.md` (adding a spread).

- [ ] **Step 1:** Document units, spread tables, `spread_series`/`calendar_spread`, seasonality, stats, the `stats`
  extra, CLI; roadmap M2 done; decisions log (spreads as metadata, driver leg, no FX).
- [ ] **Step 2:** wheel check in a scratch venv (`spreads.toml` shipped, `commodities-quant spreads` lists `crush`);
  Python 3.10 suite in a scratch `UV_PROJECT_ENVIRONMENT`; `make check`.
- [ ] **Step 3:** Commit `docs(m2): spreads, seasonality and statistics`.

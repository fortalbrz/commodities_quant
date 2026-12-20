# Rolls, continuous series and carry (M1b part 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Metadata-driven roll schedules, tradable continuous series, roll yield, and built-in ZM/ZL/GC, for any root.

**Architecture:** The roll rule is product metadata (`roll`, `roll_months`) on `ContractSpec`, reusing the expiry-rule
kinds. Pure functions over an actual-price long history: `rolls.py` (which contract is held), `continuous.py`
(tradable returns + chart-only back-adjusted levels), `carry.py` (annualised roll yield). Thin CLI commands and an
executed notebook on top.

**Tech Stack:** Python ≥ 3.10, pandas 3, numpy, typer, pytest; uv; ruff; pyrefly.

**Spec:** `docs/superpowers/specs/2026-12-19-rolls-continuous-carry-design.md` (including "Calls made after the
builder check" 1–7, binding).

## Global Constraints

- Products are data: no root is special-cased outside tests, notebooks and `instruments.toml`.
- No look-ahead: values at `t` use only data dated `≤ t`; roll dates come from the calendar, never from prices.
- Tradable P&L: `ret` is the booked contract's own close-to-close return; back-adjusted levels are charts only.
- No fills: a missing price gives NaN (logged, counted), never a carried value.
- Errors derive from `CommoditiesQuantError`; data problems are logged and returned, configuration problems raise.
- Every feature ships unit tests and a notebook section (`notebooks/_build/02_rolls_and_carry.py`).
- CPU / pandas only for these per-series functions (architecture: short per-series work stays on the CPU).
- `make check` green, coverage ≥ 90 %; Google docstrings; lazy `%` logging.
- Roll-vs-expiry validation years: `ROLL_CHECK_YEARS = range(2020, 2036)`; default roll `before_expiry = 5`.

## Review Focus

1. A config-only root with no `roll` key gets the default `before_expiry = 5` and goes through CLI `continuous` and
   `carry` (Task 6, `test_config_only_root_continuous_and_carry`).
2. A held contract missing on one data date mid-series: NaN `ret` on that row and the next, every earlier adjusted
   level NaN, nothing filled (Task 3, `test_gap_breaks_chain_without_fill`).
3. An input with backfilled rows (`price`, `source`): backfilled rows dropped, actual rows used (Tasks 3 and 4,
   `test_backfilled_rows_are_ignored`, `test_carry_ignores_backfilled_rows`).
4. Perturbing every price after `t` leaves `contract, price, ret, rolled` and `roll_yield` up to `t` unchanged
   (Tasks 3 and 4, `test_no_look_ahead_*`).
5. A config `roll` that lands after expiry, or `roll_months` outside the listing: `ConfigError` at load (Task 1,
   `test_roll_after_expiry_rejected`, `test_roll_months_must_be_listed`).

---

### Task 1: Roll metadata

**Files:**
- Modify: `src/commodities_quant/contracts.py`, `src/commodities_quant/instruments.py`,
  `src/commodities_quant/instruments.toml`, `config.example.toml`
- Test: `tests/test_rolls_metadata.py`

**Interfaces:**
- Produces: `RollRule(rule: ExpiryRule | None = None, before_expiry: int | None = None)` (frozen; exactly one set;
  `before_expiry >= 0`); `DEFAULT_ROLL = RollRule(before_expiry=5)`; `ROLL_CHECK_YEARS`;
  `ContractSpec.roll: RollRule = DEFAULT_ROLL`, `ContractSpec.roll_months: tuple[int, ...] = ()` (empty = `months`);
  `ContractSpec.roll_cycle -> tuple[int, ...]` (property); `ContractSpec.roll_date(code) -> dt.date`.
- TOML: `roll = { rule = ..., n = ..., month_offset = ..., day = ..., n_if_holiday = ... }` or
  `roll = { before_expiry = 5 }`; `roll_months = "NX"` (parsed with `parse_months`).

- [ ] **Step 1: Failing tests** in `tests/test_rolls_metadata.py`:
  - `test_default_roll_is_five_sessions_before_expiry`: for `make_spec()` (ZS-like, no roll), `roll_date("ZSF27")`
    is the 5th US session before `2027-01-14` → `2027-01-07`.
  - `test_starter_rolls_2027` (session fixture `instruments`), hand-computed on the `us` calendar:
    ZSN27 → `2027-06-24` (fifth-last June session: 30, 29, 28, 25, **24**); KCN27 → `2027-06-16` (nine sessions before
    June 30, skipping Juneteenth observed Fri 2027-06-18); SBH27 → `2027-02-19` (five sessions before 2027-02-26);
    CLG27 → five sessions before CLG27's maturity (assert against `spec.maturity` walked back on sessions, plus the
    literal date the executor computes and ledgers).
  - `test_roll_on_or_before_expiry_for_all_starters`: every starter spec, every cycle month, years 2020–2035:
    `roll_date <= maturity` and `is_session(roll_date)`.
  - `test_roll_after_expiry_rejected`: a spec with `roll = {rule = "day_of_month", day = 28}` and expiry before day
    15 → `ConfigError` matching `"roll"`.
  - `test_roll_months_must_be_listed`: `roll_months = "G"` on ZS → `ConfigError`.
  - `test_roll_table_validation`: both `rule` and `before_expiry`, neither, negative `before_expiry`, unknown key →
    `ConfigError`.
  - `test_roll_months_subset_cycle`: `roll_months = "NX"` → `roll_cycle == (7, 11)`.
- [ ] **Step 2:** `uv run pytest tests/test_rolls_metadata.py -q --no-cov` → FAIL (`RollRule` missing).
- [ ] **Step 3:** Implement. `roll_date`: `before_expiry` → walk back `n` sessions on the spec calendar from
  `maturity(code)`; `rule` → `expiry_date(rule, calendar, year, month)`. Validation in `ContractSpec.__post_init__`
  over `ROLL_CHECK_YEARS × roll_cycle`. Starter rolls in `instruments.toml` per the spec table (ZS ZC ZW:
  `business_days_before_month_end n=4 month_offset=-1`; KC: `n=9 month_offset=-1`; others default). Document both
  keys in `config.example.toml`.
- [ ] **Step 4:** Tests PASS; `make check` green (M1a seed tests unaffected).
- [ ] **Step 5:** Commit `feat(m1b): roll rules as instrument metadata`.

### Task 2: Held contract and roll schedule

**Files:** Create `src/commodities_quant/rolls.py`; Test `tests/test_rolls.py`

**Interfaces:**
- Consumes: Task 1 (`roll_cycle`, `roll_date`, `code`).
- Produces: `held_contract(spec, day: dt.date, depth: int = 1) -> str` (first cycle contract with
  `roll_date > day`, then `depth - 1` cycle contracts further; `ValueError`-derived `ContractError` for `depth < 1`);
  `roll_schedule(spec, start, end, depth=1) -> DataFrame[contract, start, roll_date]` (rows whose holding interval
  intersects `[start, end]`).

- [ ] **Step 1: Failing tests:** `test_held_across_roll` (ZS: day before ZSN27's roll → ZSN27; roll day → ZSQ27 is
  `held_contract(roll_day)`, i.e. the new one from the roll close; day after → ZSQ27); `test_depth_two`;
  `test_roll_months_subset` (`"NX"`: between ZSN27's roll and ZSX27's roll → ZSX27); `test_year_boundary`
  (ZC: after ZCZ26's roll → ZCH27); `test_cl_previous_month_expiry` (CLG27 held until 5 sessions before its January
  expiry); `test_depth_must_be_positive`; `test_schedule_contiguous` (contracts in cycle order; each row's `start` is the
  calendar day after the previous row's `roll_date`).
- [ ] **Step 2:** FAIL. **Step 3:** Implement with a scan over cycle contracts from `day.year - 1`.
- [ ] **Step 4:** PASS; `make check`. **Step 5:** Commit `feat(m1b): held contract and roll schedule`.

### Task 3: Continuous series

**Files:** Create `src/commodities_quant/continuous.py`; Test `tests/test_continuous.py`

**Interfaces:**
- Consumes: `held_contract` (Task 2); `parse_code`; `empty_history`.
- Produces: `CONTINUOUS_COLUMNS = ("base_date", "contract", "price", "ret", "rolled", "ratio_adjusted",
  "difference_adjusted")`; `continuous_series(history: pd.DataFrame | None, spec, depth: int = 1) -> pd.DataFrame`;
  helper `actual_prices(history, spec) -> DataFrame[base_date, contract, price]` (accepts `last_price` or `price`,
  drops `source == "backfilled"` and other roots with warnings, averages duplicates) — reused by Task 4.

Algorithm (spec calls 2, 3, 5): dates = sorted unique input dates; `held[t] = held_contract(spec, t, depth)`;
`contract[t] = held[t_prev]` (first row: `held[t]`); `price[t] = P(contract[t], t)`;
`ret[t] = P(contract[t], t) / P(contract[t], t_prev) - 1`; `rolled[t] = held[t] != contract[t]`; trim leading rows
until the first non-NaN `price`; `ratio_adjusted` / `difference_adjusted` anchored at the last row's price as the spec
defines, NaN before any NaN return.

- [ ] **Step 1: Failing tests** on synthetic two-contract histories (spec via `make_spec` with a short
  `before_expiry`): `test_roll_day_books_old_contract`, `test_day_after_roll_books_new_contract`,
  `test_ratio_adjusted_returns_equal_ret`, `test_difference_adjusted_changes_equal_price_changes`,
  `test_gap_breaks_chain_without_fill` (Review Focus 2), `test_backfilled_rows_are_ignored` (Review Focus 3),
  `test_other_roots_dropped`, `test_leading_rows_trimmed`, `test_empty_input_returns_empty_columns`,
  `test_no_look_ahead_continuous` (Review Focus 4: for 5 cut dates, perturb prices after the cut ×1.37 and assert
  equality of `contract, price, ret, rolled` up to the cut), `test_seed_zs_has_no_nan_returns` (seed curves file;
  skip if absent; first row on/after 2025-04-01 and no NaN `ret` after the first row).
- [ ] **Step 2:** FAIL. **Step 3:** Implement (pivot once, vectorised lookups).
- [ ] **Step 4:** PASS; `make check`. **Step 5:** Commit `feat(m1b): tradable continuous series`.

### Task 4: Roll yield

**Files:** Create `src/commodities_quant/carry.py`; Test `tests/test_carry.py`

**Interfaces:**
- Consumes: `actual_prices` (Task 3), `held_contract` (Task 2), `spec.maturity`.
- Produces: `CARRY_COLUMNS = ("base_date", "near", "far", "near_price", "far_price", "days", "roll_yield")`;
  `roll_yield(history, spec, near: int = 1, far: int = 2) -> pd.DataFrame` (`ContractError` when `near < 1` or
  `far <= near`).

- [ ] **Step 1: Failing tests:** `test_backwardation_positive` (near 110, far 100, 91 days apart →
  `ln(1.1) * 365.25 / 91`); `test_contango_negative`; `test_missing_far_gives_nan_row`;
  `test_near_follows_roll_cycle` (between the front roll date and its expiry, `near` is the next cycle contract);
  `test_carry_ignores_backfilled_rows`; `test_no_look_ahead_carry`; `test_bad_near_far_raise`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS; `make check`.
- [ ] **Step 5:** Commit `feat(m1b): annualised roll yield`.

### Task 5: Built-in ZM, ZL, GC

**Files:** Modify `src/commodities_quant/instruments.toml`; Test `tests/test_instruments.py`

**Interfaces:** Consumes the research report (primary sources). Produces roots `ZM`, `ZL`, `GC`.

- [ ] **Step 1: Failing tests:** extend the starter-set test with `ZM ZL GC`; `test_zm_zl_gc_rule_dates`: for each,
  three expiry dates computed by hand from the quoted rule text (and any published dates the research found), plus
  `roll_date <= maturity`. Live (marker `live`): the Yahoo latest curve exists for each.
- [ ] **Step 2:** FAIL. **Step 3:** Add the tables with the rule text and source URLs in comments; symbols
  `{root}{month}{yy}.CBT` (ZM, ZL) and `.CMX` (GC); roll as the spec table; `GC roll_months = "GJMQVZ"` if the
  exchange lists every month. If a rule is not confirmed from a primary source, leave the root out and ledger it.
- [ ] **Step 4:** PASS (+ live run); `make check`. **Step 5:** Commit `feat(m1b): built-in ZM, ZL and GC`.

### Task 6: CLI `continuous` and `carry`

**Files:** Modify `src/commodities_quant/cli.py`, `src/commodities_quant/config.py`; Test `tests/test_cli.py`

**Interfaces:**
- Produces: `Settings.continuous_path(root, depth) -> data_dir/continuous/<root>_c<depth>.parquet`,
  `Settings.carry_path(root) -> data_dir/carry/<root>_carry.parquet`; commands
  `continuous ROOT [--depth 1] [--config] [--input] [--output]`, `carry ROOT [--near 1] [--far 2] [--config] [--input]
  [--output]`.
- [ ] **Step 1: Failing tests:** `test_continuous_command` (ZS fake history → file written, summary shows unit and the
  last contract); `test_carry_command`; `test_continuous_missing_input_exits_1`; `test_depth_zero_exits_2`;
  `test_carry_bad_near_far_exits_2`; `test_config_only_root_continuous_and_carry` (Review Focus 1, ZR with no `roll`).
- [ ] **Step 2:** FAIL. **Step 3:** Implement with `save_frame`. **Step 4:** PASS; run both commands on the seed ZS
  data by hand. **Step 5:** Commit `feat(m1b): continuous and carry CLI commands`.

### Task 7: Notebook 02

**Files:** Create `notebooks/_build/02_rolls_and_carry.py`, `notebooks/02_rolls_and_carry.ipynb`; Modify `Makefile`
(`nb-02`, `notebooks: nb-01 nb-02`).

- [ ] **Step 1:** Generator sections (What / Why / code / Takeaway): roll metadata and the 2027 roll calendar of the
  starters; held contract around a roll; ZS continuous series on the seed (figure: raw held price vs ratio- and
  difference-adjusted, roll dates marked); why `ret` and not adjusted levels (and the look-ahead of adjusted levels);
  roll yield of ZS over the seed (figure) and a user-defined `roll_months` example; CLI; non-stop behaviour (gap, other
  roots).
- [ ] **Step 2:** `make nb-02` → 0 error outputs; `uv run pytest tests/test_notebooks.py` PASS.
- [ ] **Step 3:** Commit `feat(m1b): rolls and carry notebook`.

### Task 8: Docs and checks

**Files:** Modify `README.md`, `llms.txt`, `llms-full.txt`, `docs/architecture.md`, `docs/roadmap.md`,
`docs/development.md`.

- [ ] **Step 1:** Document `RollRule`/`roll`/`roll_months`, `rolls`, `continuous`, `carry`, the CLI commands, the
  ZM/ZL/GC additions; roadmap M1b part 1 done, part 2 (paid providers) pending vendor choice; decisions log.
- [ ] **Step 2:** `uv build` wheel check (scratch venv, `commodities-quant instruments` lists ZM ZL GC; remove `dist/`);
  Python 3.10 suite in a scratch `UV_PROJECT_ENVIRONMENT`; `make check`.
- [ ] **Step 3:** Commit `docs(m1b): rolls, continuous series and carry`.

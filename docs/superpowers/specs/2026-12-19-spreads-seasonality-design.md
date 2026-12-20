# M2: spreads, seasonality and mean-reversion statistics

Status: design, written in the author's autonomous period (2026-12-19). Every choice below the author did not make is
marked **(default)**: it is the recommended option, taken without asking, and listed in the decision table at the end.

## Intent

The vision names three sources of value in commodity futures: the term structure (M1b), **spreads** (calendar,
inter-commodity, crush, crack) and **seasonality**. It also names the classic silent errors, among them "spreads built
from mismatched units". M2 gives one tested way to build a spread series from several legs, in a declared output unit,
with the same tradable-P&L and no-look-ahead guarantees as the M1b continuous series; seasonal profiles of any series;
and the statistics a spread trader checks before trusting mean reversion (ADF, Engle-Granger, half-life). M3 (signals
and backtests) consumes all three.

## Goals

1. **Units.** Parse the instruments' price units (`USc/bu`, `US$/st`, `US$/bag`, ...) into currency + scale +
   quantity, and convert quantities within a dimension (mass, volume, energy). Spreads in mismatched units become a
   `ConfigError`, never a silent number.
2. **Spreads as metadata.** A spread is a table (`spreads.toml` built in, `[spreads.<NAME>]` in `config.toml`): legs
   `{ root, qty, unit }` (signed quantity of the leg per one output quantity), an output `unit`, optional
   `roll_months` (the driver's cycle) and per-leg `months` (eligible delivery months). Calendar spreads need no table:
   `calendar_spread(...)` builds one on the fly.
3. **Spread series.** One row per date: the booked contract of every leg, the spread `value` in the output unit, the
   tradable `pnl` of the booked package over `(t_prev, t]`, `rolled`, and a chart-only `difference_adjusted` level.
4. **Seasonality.** Profiles by month / ISO week / day of year (mean, median, dispersion, hit rate, years), per-year
   paths for seasonal charts, and an expanding (no-look-ahead) seasonal mean for M3 signals.
5. **Statistics** (`stats` extra, statsmodels): ADF, Engle-Granger (with hedge ratio and residual), and a half-life
   that needs no extra and runs vectorised on `xp` (GPU when usable) over many series at once.
6. **Built-in spreads**: soybean board crush (`crush`), Brazil FOB premium (`fob_premium`, SOY vs ZS), and the 3:2:1
   crack (`crack321`) if RB and HO enter with primary-source rules (otherwise documented as a config example).
7. CLI `spread`, `spreads`, `seasonal`; notebook `03_spreads_and_seasonality`; seed histories for ZM and ZL (and CL,
   RB, HO if the crack ships) fetched once from Yahoo and committed like the M1a seed.

## Non-goals

- FX conversion (a spread whose legs are in different currencies is a `ConfigError`; BRL legs wait for an FX source).
- Commodity-specific density tables (bushel weights etc.): the user writes leg quantities in a unit the leg's price
  unit can convert (e.g. 36.7437 `bu` of ZS per metric ton of SOY).
- Spread fills, margins, exchange-recognised spread contracts, intra-day data.
- Signals and backtests (M3); plots inside the library (notebooks plot).

## Anti-goals

- A spread P&L computed on back-adjusted levels, or on contracts the package did not hold.
- A spread value that mixes units because a factor was assumed.
- A seasonal statistic for date t that uses data from t's year or later (in the expanding variant).
- Special-casing a root or a spread name in library code (AGENTS: products are data).

## Approaches

- **A. Spreads as metadata + a unit registry (chosen, default).** One generic engine over leg tables; units parsed from
  the strings the instruments already carry; a small registry of quantities (mass, volume, energy; `bu` on its own).
  Matches "products are data", lets users add any spread in `config.toml`, keeps the dependency list unchanged.
- **B. One function per spread** (`crush()`, `crack321()`, ...). Rejected: hard-codes roots and factors in code, which
  AGENTS forbids, and every new spread is a release.
- **C. `pint` for units.** Rejected: a dependency for about a dozen units, and it still cannot know bushel weights.

Roll alignment of the legs:

- **Driver leg (chosen, default).** The first leg drives: its held cycle (`roll_months`, else its instrument's) and
  roll dates decide the package; every other leg takes the first eligible delivery month of its root **on or after the
  driver contract's delivery month** (same year or later). The package rolls as one unit on the driver's roll date.
  This yields the standard board crush automatically (ZS X pairs with ZM/ZL Z) and the same-month crack.
- Each leg on its own cycle: rejected, legs drift to different months (ZS X against ZM V) and roll on different days.
- Explicit month maps per leg: not needed for the built-ins; left out (YAGNI).

## Design

### Units (`units.py`)

`PriceUnit(currency, scale, quantity)` from `parse_price_unit("USc/bu")`: currency prefixes `US$` (USD, 1), `USc`
(USD, 0.01), `R$` (BRL, 1). Quantities: mass `lb, kg, t, st, cwt, ozt, bag` (bag = 60 kg), volume `gal, bbl`
(42 gal), energy `MMBtu`, and `bu` alone. `quantity_factor(from_q, to_q)` = how many `to_q` in one `from_q`;
`UnitError(ConfigError)` for an unknown unit or a cross-dimension conversion. A test parses every built-in unit.

### Spread metadata

```toml
[crush]                       # spreads.toml (package data); config.toml uses [spreads.crush]
name = "Soybean board crush"
unit = "US$/bu"               # value per bushel of soybeans crushed
legs = [
  { root = "ZS", qty = -1,  unit = "bu" },   # first leg drives the roll
  { root = "ZM", qty = 44,  unit = "lb" },   # 44 lb meal per bushel
  { root = "ZL", qty = 11,  unit = "lb" },   # 11 lb oil per bushel
]
# optional: roll_months = "FHKNQUX" (driver cycle); per leg: months = "HKX" (eligible delivery months)
```

Leg coefficient `c_i = qty_i × quantity_factor(leg unit, price quantity) × price scale → output scale`. Validation at
load: known roots (after the instrument merge), at least two legs, non-zero `qty`, one currency across legs and output,
convertible units, `months` within the leg root's listing. Overrides merge key by key like instruments.

### Spread series (`spreads.py`)

- `SpreadSpec` (frozen) from TOML; `load_spreads(overrides=None, instruments=None)`, `get_spread`.
- `spread_contracts(spread, day, depth=1) -> tuple[str, ...]` (held package after `day`'s close);
  `spread_series(histories: Mapping[root, DataFrame], spread, depth=1) -> DataFrame`.
- `SPREAD_COLUMNS = (base_date, value, pnl, rolled, difference_adjusted, contract_1, price_1, ..., contract_n,
  price_n)`; row `t` books `package(t_prev)`; `value_t = Σ c_i P_i,t`, `pnl_t = Σ c_i (P_i,t − P_i,t_prev)`;
  `rolled[t] = package(t) != booked`. Missing leg price → NaN value/pnl (logged), the adjusted chain breaks before it.
  Rows: union of input dates; leading rows before the first complete package trimmed. Input frames as in M1b
  (`actual_prices`: backfilled rows and other roots dropped).
- `calendar_spread(histories or history, spec, near=1, far=2) -> DataFrame` (near minus far, quantity 1, unit = the
  instrument's): a `SpreadSpec` built on the fly with both legs on the same root at two depths.

### Seasonality (`seasonality.py`)

- `seasonal_profile(increments: Series, by="month" | "week" | "dayofyear") -> DataFrame` index bucket, columns
  `years, mean, median, std, q25, q75, hit_rate`: increments (pnl or log returns) are summed per (year, bucket) first.
- `seasonal_paths(level: Series, by="dayofyear") -> DataFrame` bucket × year, each year rebased to its first value.
- `expanding_seasonal(increments: Series, by="month", min_years=3) -> Series` on the input index: for each date, the
  mean per-year bucket sum over **strictly earlier years**; NaN until `min_years` years exist.

### Statistics (`stats.py`)

- `half_life(x, xp=None)`: Series → float; DataFrame / 2-D array → one value per column. OLS of
  `Δx_t = a + b x_{t−1}`; `half_life = −ln 2 / ln(1 + b)`; `inf` when `b >= 0`, NaN with fewer than 10 points.
  Vectorised on `xp` (CuPy when usable); NaN rows dropped per column via masks.
- `adf(x, regression="c", autolag="AIC") -> AdfResult(stat, pvalue, lags, nobs, critical)`;
  `engle_granger(y, x, trend="c") -> CointResult(stat, pvalue, critical, beta, alpha, residual, half_life)`.
  Both import statsmodels lazily; without it, `DependencyError` (new, `CommoditiesQuantError` + `ImportError`) naming
  the `stats` extra.

### CLI

`spread NAME [--depth 1] [--config] [--output]` (reads each leg root's stored history; writes
`data_dir/spreads/<name>_c<depth>.parquet`), `spreads` (lists definitions), `seasonal TARGET [--by month] [--input]`
(TARGET a root → log returns of its front continuous series; a spread name → its pnl; prints the profile). Exit codes
as before.

## Tests (beyond the M1a/M1b conventions)

Units: every built-in unit parses; conversions (`44 lb → 0.022 st`, `1 bbl → 42 gal`, `1 bag → 60 kg`); cross-dimension
and unknown units raise. Spreads: crush value on hand numbers (`0.022·ZM + 0.11·ZL − ZS/100`); leg pairing ZS X →
ZM/ZL Z; package rolls on the driver's roll date only; pnl = Σ c_i ΔP_i of the booked contracts across a roll; a
missing leg price gives NaN; no look-ahead (perturb after t); mixed currencies / bad units / unknown root →
`ConfigError`; config-only spread through the CLI. Seasonality: profile on synthetic data with known means; expanding
mean uses only earlier years. Stats: half-life of a simulated AR(1) within tolerance and its CPU/GPU parity; ADF rejects
a unit root for a stationary series and not for a random walk; Engle-Granger recovers beta on a cointegrated pair;
missing statsmodels → `DependencyError`.

## Left to the builder

File layout inside the modules, logging wording, the exact seed date range, notebook figures.

## Decision table (all **(default)**, autonomous period)

| # | Decision | Why | Cost if wrong |
|---|---|---|---|
| 1 | Approach A (metadata + unit registry) | products are data; no new dependency | a refactor if units need pint later |
| 2 | Driver-leg roll alignment, "first eligible month on/after" | standard crush and crack fall out of it | an explicit month map added later |
| 3 | No FX; one currency per spread | no FX source yet | BRL spreads wait |
| 4 | Board crush 44 lb meal + 11 lb oil per bushel | the CBOT board-crush convention | factors are data, editable in config |
| 5 | `fob_premium` = SOY (US$/t) − 36.7437 bu of ZS | 1 t / (60 lb × 0.45359237 kg/lb) bushels | none beyond rounding |
| 6 | Crack ships only with primary-source RB/HO rules | same bar as ZM/ZL/GC | config example instead |
| 7 | statsmodels in a new `stats` extra; half-life without it, on `xp` | ADF/EG p-values need tables; half-life is OLS | — |
| 8 | Seed ZM/ZL (and crack legs) fetched once from Yahoo and committed | notebooks run offline | live contracts only (about a year) |
| 9 | Increments summed per (year, bucket) before seasonal stats | additive pnl / log returns | users pass log returns |

## Calls made after the builder check (all **(default)**)

1. **History depth.** Yahoo serves live contracts only (expired ones 404) and ZM/ZL have no B3 mirror, so the front
   crush covers only the last weeks of the seed. The ZM/ZL seed is fetched for every live contract; the notebook shows
   the crush at depths 1–4 and on a **fixed package** (`spread_series(..., contracts=("ZSN27", "ZMN27", "ZLN27"))`:
   no rolls, the whole life of one package). No seed has three years, so `expanding_seasonal` is tested and shown on
   synthetic data; real-data seasonality uses ZS (two years) with `min_years=1` in the notebook.
2. **`fob_premium` driver.** SOY drives with `roll_months = "HKX"` on the **spread** (not on the instrument, which M1b
   left unpinned on purpose); its ZS leg pairs H→H, K→K, X→X. SOY rolls (5 sessions before the 16th of the month before
   delivery) fall before the paired ZS rolls, so the package is valid.
3. **Leg validity.** At load, for every driver contract of the cycle in `ROLL_CHECK_YEARS`, each other leg's paired
   contract must have `roll_date >= ` the driver's roll date (the leg is still held legitimately until the package
   rolls); otherwise `ConfigError` naming the spread, leg and contract. The package always rolls on the driver's date.
4. **Rows across calendars.** Rows are the **intersection** of the legs' input dates; `t_prev` is the previous common
   date, so pnl spans a date on which only one exchange traded and seasonal sums stay complete. A common date where a
   booked contract has no price still gives NaN (logged).
5. **Same-root legs.** A leg on the driver's root may carry `offset = k` (k cycle steps after the driver contract);
   `calendar_spread` is two legs on one root with `offset = far − near`; butterflies follow. Legs on other roots take no
   offset (pairing rule only); an offset there is a `ConfigError`.
6. **Fixed package.** `spread_series(histories, spread, contracts=(...))` books the given contracts on every row
   (`rolled` all false); the codes must belong to the legs' roots in order.

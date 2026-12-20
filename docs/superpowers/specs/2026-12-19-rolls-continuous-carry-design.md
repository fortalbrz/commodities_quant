# M1b (part 1): rolls, continuous series, carry — and ZM, ZL, GC

Status: approved by default (author away until 2026-12-21, "no questions" period; every call below marked
**(default)** was taken by the executor and is listed for the author's review). Author decisions of 2026-12-19:
next milestone M1b; add ZM, ZL, GC once each rule has a primary source; paid providers wait for the author's vendor
choice.

## Intent

A futures researcher needs one tradable price series per product and a measure of the curve's carry. Contracts expire,
so the series must **roll** from one contract to the next on dates fixed in advance, and its returns must be the returns
of the contract actually held — never of a spliced or back-adjusted level (vision: "P&L computed on non-tradable
prices" is an anti-goal; hard rule "No look-ahead", "Tradable P&L"). Everything stays generic: the roll is metadata
like the expiry, so any root from `instruments.toml` / `config.toml` gets rolls, continuous series and carry with no
code change.

## Goals

1. **Built-in ZM, ZL, GC** with expiry rules and listing months confirmed from a primary source (exchange rulebook or
   CFTC filing), each pinned by tests (published dates where found, rule-text dates otherwise), like M1a's starter set.
2. **Roll schedule**: every product has a roll rule (metadata) giving, for each contract, the session at whose close the
   position moves to the next contract of its roll cycle. Optional `roll_months` restricts the cycle (e.g. hold only
   `N` and `X`); default: every listed month.
3. **Continuous series** (depth `d`: the `d`-th contract of the cycle after the held front): per date the held
   contract, its price, the **tradable return** (held contract's own close-to-close return), a roll flag, and two
   back-adjusted levels (`ratio`, `difference`) for charts.
4. **Carry / roll yield** per date between the `near`-th and `far`-th unexpired listed contracts present that day:
   `ln(F_near / F_far) * 365.25 / (T_far - T_near).days` (annualised; positive = backwardation).
5. CLI `continuous ROOT` and `carry ROOT`; notebook `02_rolls_and_carry`; docs.

## Non-goals

- Paid providers (Bloomberg, LSEG, Databento): next part of M1b, after the author names the vendor.
- Volume- or open-interest-based rolls; first-notice-day data feeds; intraday rolls.
- Backtesting, signals, costs (M3). GPU: these are per-series pandas operations, which the architecture keeps on the
  CPU ("short per-series time-series work stays in pandas") **(default)**.

## Anti-goals

- A roll date that depends on data after it (volume crossovers, "roll when the next contract is more liquid").
- Returns computed across two different contracts (the roll-day return must be the old contract's return).
- Filling a missing price: a held contract without a price on a date gives a NaN return and a logged warning.

## Approaches

| Approach | Trade-off | Verdict |
|---|---|---|
| **A. Roll rule as metadata, reusing the expiry-rule kinds, plus `before_expiry = n`** | Point in time by construction; one table per product; configurable | **Chosen (default)** |
| B. Volume / open-interest crossover | Market-realistic but look-ahead prone; the stored schema has no volume | Rejected |
| C. Fixed `n` sessions before expiry for every product | Simplest, but rolls physically delivered grains and gold inside the delivery period | Rejected (kept as the fallback default only) |

Continuous-series representation: **tradable returns as the primary output, back-adjusted levels derived from them**
(chosen, default) rather than back-adjusted levels as the primary series (the classic P&L error).

## Design

### Metadata

`[instruments.<ROOT>]` gains two optional keys:

```toml
roll = { rule = "business_days_before_month_end", n = 4, month_offset = -1 }   # any expiry-rule kind
roll = { before_expiry = 5 }                                                     # n sessions before last trade
roll_months = "NX"                                                               # subset of months (default: all listed)
```

Default when `roll` is absent: `{ before_expiry = 5 }` **(default)**. A roll date must fall on or before the contract's
expiry (validated per contract; a rule that lands after expiry is a `ConfigError` at load for the next 3 years of
contracts). Starter defaults **(default; rationale: leave before first notice / the delivery period)**:

| Roots | Roll |
|---|---|
| ZS ZC ZW ZM ZL GC (first notice = last business day of the month before delivery) | `business_days_before_month_end`, `n = 4`, `month_offset = -1` (fifth-last session of the prior month) |
| KC (first notice ≈ seven business days before the first business day of the delivery month) | `business_days_before_month_end`, `n = 9`, `month_offset = -1` |
| SB, CL, NG, SJC, SOY (expiry before delivery, or cash-settled) | `before_expiry = 5` (default) |

### API

- `rolls.py`:
  - `roll_date(spec, code) -> date`.
  - `roll_cycle(spec) -> tuple[int, ...]` (`roll_months` or `spec.months`).
  - `held_contract(spec, day, depth=1) -> str`: first contract of the cycle whose roll date is **after** `day`, then
    `depth - 1` cycle contracts further. Holding convention: the position over `(t, t+1]` is `held_contract(spec, t)`;
    on a roll date `t_r` the old contract is held through `t_r`'s close, the new one from `t_r`'s close.
  - `roll_schedule(spec, start, end, depth=1) -> DataFrame[contract, roll_date]`.
- `continuous.py`: `continuous_series(history, spec, depth=1) -> DataFrame` with columns `base_date, contract,
  price, ret, rolled, ratio_adjusted, difference_adjusted`.
  - `ret[t] = P_c(t) / P_c(t_prev) - 1` with `c = held_contract(spec, t_prev, depth)` (the previous session's holding);
    `rolled[t]` is True when `held_contract(t) != held_contract(t_prev)`.
  - `ratio_adjusted`: last price × reversed cumulative product of `(1 + ret)`; `difference_adjusted`: last price minus
    reversed cumulative sum of the held contract's price changes. Both are **charts only** (they change when later
    data arrives) — documented in the docstring and the notebook.
  - Rows of other roots dropped with a warning; missing prices give NaN returns, logged and counted, never filled.
- `carry.py`: `roll_yield(history, spec, near=1, far=2) -> DataFrame[base_date, near, far, near_price, far_price,
  days, roll_yield]` using only prices of date `t`.
- CLI: `continuous ROOT [--depth 1] [--config] [--input] [--output]` → `<data_dir>/continuous/<root>_c<depth>.parquet`;
  `carry ROOT [--near 1] [--far 2] [--config] [--input] [--output]` → `<data_dir>/carry/<root>_carry.parquet`.
  Both print a short summary (rows, date range, last values with unit). Exit codes as M1a.

### ZM, ZL, GC

Rules, months and units from the research agent's primary sources, quoted in `instruments.toml` comments with URLs.
Symbols: `{root}{month}{yy}.CBT` (ZM, ZL), `.CMX` (GC). If a rule cannot be confirmed from a primary source, the root is
left out again and the gap goes to the author's questions — no guessing (author's decision 3).

## Tests (in addition to the M1a conventions)

- Roll dates per starter root for 2027 against hand-computed dates from the rule text; validation errors for a roll
  after expiry and for `roll_months` outside the listing.
- `held_contract` across a roll (day before, roll day, day after), depth 2, a `roll_months` subset, a December→March
  year boundary, CL's previous-month expiry.
- Continuous series on synthetic histories: roll-day return uses the old contract; first day after uses the new one;
  ratio-adjusted returns equal `ret`; difference-adjusted daily changes equal held price changes; a gap gives NaN, no
  fill; other roots dropped.
- **No look-ahead** (hard rule): perturbing every price after `t` leaves `contract`, `price`, `ret`, `rolled` and
  `roll_yield` up to `t` unchanged (property test over several `t`).
- Seed data: ZS continuous series over the seed history has a held contract every session and no NaN returns where the
  seed has prices; roll dates fall on sessions.
- CLI: `continuous` / `carry` for ZS and for a config-only root; missing input exits 1; `--depth 0` exits 2.

## Left to the builder

Internal structure, vectorisation, logging wording, the exact notebook figures. Calls the builder makes go to the
ledger as rulings.

## Calls made after the builder check (all **(default)**)

1. **Input** is an actual-price history: `HISTORY_COLUMNS` (`last_price`); a frame with `price` instead is accepted,
   and when a `source` column is present rows with `source == "backfilled"` are dropped (logged) — backfilled levels
   embed look-ahead. CLI `--input` defaults to `settings.history_path(root)` (the curves file). Output rows start at
   the first date on which the booked contract has a price (leading rows trimmed). Seed test: on the ZS seed curves
   history, from that first row on (late April 2025, when ZSN25 becomes the held contract) there is no NaN `ret`.
2. **Row semantics**: row `t` shows the contract whose return is booked at `t` — `contract[t] = held_contract(t_prev)`
   — and that contract's price at `t`; so `price` and `ret` always refer to one contract. `rolled[t]` is True when the
   position switches at `t`'s close (`held_contract(t) != contract[t]`), i.e. on the roll date; the next row shows the
   new contract, its return computed from its own price at the roll date. `roll_schedule(spec, start, end, depth)`
   returns the depth-`d` held contracts with `start` (first day held) and `roll_date` (the front cycle's roll date at
   whose close it is left).
3. **Adjusted levels and gaps**: anchored at the last row's price; `ratio_adjusted[t] = P_last / prod_{s>t}(1+ret[s])`,
   `difference_adjusted[t] = P_last - sum_{s>t} dP[s]` with `dP[s]` the booked contract's own price change. A NaN return
   makes every earlier adjusted level NaN (the chain is broken; nothing is filled).
4. **Carry** follows the held cycle: `near = held_contract(t, near)`, `far = held_contract(t, far)` (rank first, then
   require a price). A missing price gives a NaN `roll_yield` row (kept, counted in the log) — no silent shift to
   another contract. So `roll_months` and the roll rule shape carry too, and the delivery-period contract is never
   "near".
5. **Rows and `t_prev`** come from the dates in the input (union of base dates), not from the calendar; `t_prev` is the
   previous row. A held contract missing on a data date gives NaN returns on that row and the next.
6. **SOY** keeps no `roll_months` (its listing is irregular); its continuous series will show NaN returns where no
   contract trades — logged, documented; users set `roll_months` in `config.toml`. GC's cycle comes from the research
   (primary source) — if the exchange lists all months but the active cycle is G J M Q V Z, `roll_months = "GJMQVZ"`.
7. **Roll-vs-expiry validation** runs over a fixed range of years (2020–2035, a module constant), no clock.

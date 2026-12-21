# Point-in-time revisions and a survivorship-aware universe: design

Item 7 of [future_features.md](../../future_features.md). Autonomous period: choices below were taken by default.

## Intent

`exogenous.align_release` makes a value visible from its release date, but assumes the first release is final. Many
commodity fundamentals (stocks, production, WASDE and EIA estimates, ENSO) are **revised**: a backtest that reads the
final revised value on the release date of the first estimate sees the future. Likewise a universe made of the roots
that exist today leaves out the contracts that were delisted or stopped trading, so past performance is
overstated (survivorship). Both are data-handling problems of the research layer; both can be solved offline with
the caller's own files. Paid providers and the paper/live order layer stay out (they need the author's vendor and
risk decisions).

## Goals

1. `load_vintages(source, columns)`: a long table of `observed` date, `vintage` (the date this value was published),
   `value`; validation (no vintage before the observation it describes is not enforced: a leading estimate may be
   published before the period ends, but a vintage must be a date; duplicates of the same observation and vintage keep
   the last row; NaN values dropped with a log line).
2. `as_of(vintages, when)`: the series known at `when`: for each observation, the latest vintage published on or
   before `when`; observations not yet published are absent.
3. `pit_series(vintages, index, max_age_days=None)`: for each date of `index`, the latest-observed value known on that
   date (using its latest revision known then): the point-in-time input of a signal. Also `first_release(vintages)`
   and `final_values(vintages)` for the two wrong ways of doing it.
4. `revision_stats(vintages)`: per observation, first value, last value, revision and number of vintages; summary
   mean, standard deviation, share of upward revisions, and a t-statistic for a bias (are first estimates too low?).
5. `lookahead_gap(vintages, index)`: the point-in-time series against the final-values series on the same dates: the
   difference a naive backtest imports.
6. `Universe`: a table `root`, `listed`, `delisted` (empty = still listed), `reason`; `load_universe`,
   `members(universe, when)`, `membership(universe, index)` (date x root booleans), `survivors(universe, when)`.
7. `survivorship_bias(returns, universe, lag)`: equal-weight return of the point-in-time members against the same with
   only the roots still listed at the end; annualised gap per calendar year; membership is applied with a lag so a
   delisting known only afterwards is not anticipated.
8. Services `vintage_run`, `universe_run` and CLI `vintages` and `universe` on the caller's files (no API: a route
   that reads server paths is a risk for no benefit; rows can be sent later if the author wants it).
9. Notebook 16 with synthetic seeded data.

## Non-goals

Paid providers and any network fetch; paper or live trading and an order layer; seed data longer than the current
history (nothing offline can create it); automatic discovery of delistings; corporate-style adjustments; a
database of vintages (a file per series is enough).

## Decisions taken by default

- Vintage date is explicit (a column); no lag-based guess: the whole point is the real publication date.
- Delisted roots keep their history in the panel; the universe is a *mask* on positions, not a deletion of data.
- Membership: a root is tradable from `listed` plus `lag` sessions (default 1, so a listing is not anticipated) and
  stops being tradable on the day it is delisted (it cannot be traded that day).

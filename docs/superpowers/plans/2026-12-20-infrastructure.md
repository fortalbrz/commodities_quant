# Infrastructure (point-in-time revisions, survivorship) implementation plan

> **For agentic workers:** executing-plans, inline; TDD per task; ledger at `.superpowers/sdd/2026-12-20-infrastructure/progress.md`.

**Goal:** vintages of revised fundamentals read point in time, a survivorship-aware universe, service/CLI, notebook 16.
**Spec:** `docs/superpowers/specs/2026-12-20-infrastructure-design.md`.

## Global Constraints
ruff/pyrefly clean, coverage >= 90 %, `ConfigError` only for bad arguments (data problems: NaN + note + log), no
look-ahead, no new dependencies, `exogenous.py` untouched, offline.

## Review Focus
1. Several revisions of one observation published on the same day; a vintage earlier than its observation.
2. An index date before the first vintage (NaN, not an error); an empty table; all-NaN values.
3. Observations revised out of order (a later vintage describing an older observation).
4. A root listed after the index starts, delisted before it starts, never listed, delisted twice, delisted == listed.
5. Survivorship with no delistings (bias exactly 0) and with every root delisted; zero members on a day.

### Task 1: `vintages.py`: load_vintages, as_of, pit_series, first_release, final_values, revision_stats, lookahead_gap
### Task 2: `universe.py`: Universe, load_universe, members, membership, survivors, survivorship_bias
### Task 3: services `vintage_run`, `universe_run`; CLI `vintages`, `universe`
### Task 4: notebook 16, figure test, docs sync (README, llms.txt, llms-full.txt, CHANGELOG, architecture, roadmap M14, future_features section 7, Makefile nb-16)
### Task 5: gate, opus review, one fix pass, PR #23 (base feat/risk-models)

## Changes made while executing
- No API route: a route that reads server paths is a risk for no benefit (the service and commands take files).
- Paid providers, the paper/live order layer and longer seed data stay undone (they need the author's vendor, risk and data decisions).
- `members` takes a `lag` in calendar days (a date query); `membership` takes sessions of the given index.

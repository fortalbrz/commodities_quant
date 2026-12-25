# Databento provider (D8): plan

Executed inline. **Spec:** [roadmap 1.2.0, D8](../specs/2026-12-25-roadmap-1-2-0-design.md)

**Goal:** settlement curves from June 2010 for the CBOT, NYMEX and COMEX roots, paid for only after the price is known
and accepted, and kept apart from the free data.

## Decisions

- `providers/databento.py`: request plan, cost, download, parsing. `vendor_services.py`: one call that asks the cost,
  refuses or downloads, and saves. `Settings.data_source` selects the store.
- Requests are cut at 1 January. Each piece is saved as received in `data/vendor/databento/raw/`. A piece already on disk
  is never bought again, so a parsing error costs nothing and an interrupted download continues.
- Two schemas: `definition` (which instrument is an outright future, and when) and `statistics` (settlements).
- The final settlement of a day can arrive a week later (before November 2015: the next Sunday). Requests end seven days
  after the last day asked for, and an update starts seven days before the last stored day.
- A price of 1 US$ and one in cents look alike to a program. After a download the prices are compared with the free store
  on common dates, and a median ratio more than 5 % from one is reported.
- With the paid store, the API refuses `history`, `curves`, `continuous` and spread series, and leaves the prices out of
  `carry`.
- Public data (`exogenous/`) is free and is read from the usual place with either source.

## Review focus

- Nothing is downloaded with a dry run, above the limit, or when the cost is not a number.
- The key never appears in output, errors or logs.
- Free providers cannot write into the paid store, nor the paid one into the free store.
- Instrument numbers reused by another contract later; the decade of a one-digit year.
- What was checked without a key, and what was not.

## Tasks

- [x] 1. `Settings.data_source`, `with_source`, global `--source`, `COMMODITIES_QUANT_SOURCE`.
- [x] 2. Provider: plan, cost, download, parsing.
- [x] 3. `vendor_services.fetch_paid`, `fetch --provider`, API limits.
- [x] 4. Documents, key steps.

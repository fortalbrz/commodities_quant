# Public data store and COT (D3): plan

Executed inline. **Spec:** [roadmap 1.2.0, D3](../specs/2026-12-25-roadmap-1-2-0-design.md)

**Goal:** download the CFTC Commitments of Traders, keep it point in time, and use it in the stored-data backtest.

## Decisions

- `public_data.py` holds the HTTP client, the release calendars and the vintage store; `exogenous.py` stays free of I/O.
- Store columns: `series, observed, vintage, value, reconstructed`. COT series are `<cftc code>:<field>`, for example
  `005602:prod_long`.
- `vintage` is the first day a value can be used: the day after a 15:30 Eastern release.
- Release rule: 3 federal business days after the report date until 2026-12-08, 2 from 2026-12-14. Checked against the
  delayed dates the CFTC marks for 2027. `COT_LATE` lists the announced exceptions (2013, 2018-19, 2023, 2025). Where a
  notice gives only a week, the last day of that week is used.
- A value that differs from the stored one is appended with the day after the download. Signals use the first release.
- The disaggregated report was first published on 4 September 2009 (22 major markets; the others on 4 December); earlier weeks were computed later by the CFTC. The
  documents say so; the code does not hide those weeks.

## Review focus

- A download that fails halfway: nothing is written, the error is reported, exit code 1.
- The same download twice: the file does not change.
- A market with an empty or non-numeric field; a page of exactly the maximum size.
- Twice-weekly reports: the window keeps counting weeks; weekly histories give the old numbers.
- A root without a CFTC code, or no stored COT: a clear message, never a silent flat book.

## Tasks

- [x] 1. Release calendar (`cot_release_dates`) with the published dates as tests.
- [x] 2. HTTP client and `fetch_cot`.
- [x] 3. Vintage store (`merge_vintages`, `cot_table`).
- [x] 4. `cot_signal`: exact codes, `release_date`, one observation per week.
- [x] 5. `cftc` in `instruments.toml`, `services.fetch_public`, `services.cot_frame`, `fetch-data`.
- [x] 6. Signals `hedging` and `speculative`, `flip`, in service, CLI and API.
- [x] 7. Seed extract, notebook 17, documents.

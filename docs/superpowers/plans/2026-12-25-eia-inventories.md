# EIA inventories (D5): plan

Executed inline. **Spec:** [roadmap 1.2.0, D5](../specs/2026-12-25-roadmap-1-2-0-design.md)

**Goal:** weekly US stocks of crude, Cushing crude, gasoline, distillates and natural gas, point in time, with a report and a
backtest signal.

**Not verified live:** the author's EIA key did not exist yet. The tests use the format of the EIA documentation. After the
key is set, run `uv run pytest -m live tests/test_inventories.py`.

## Decisions

- The key comes only from `EIA_API_KEY`. EIA takes it only in the URL, so: no message holds a URL, exceptions are reported by
  type, and a filter hides `api_key=` in urllib3's debug log.
- One request per series through `/v2/seriesid/`, the whole history each time (at most about 2,300 weeks). The
  documentation does not say that this route takes `start` or `end`, so the dates are cut here. A response that says it
  holds fewer rows than exist is an error.
- Release: petroleum on the third federal business day from Monday (Wednesday, or Thursday after a holiday); gas on the
  third from Tuesday (Thursday, or Friday). Checked against the EIA schedules for 2025-28. When EIA publishes gas *earlier*
  because of a holiday, the rule is later than the truth, which is safe. `EIA_LATE` lists the announced delays.
- `inventory` in `instruments.toml` names the series of a product (`CL` crude, `RB` gasoline, `HO` distillate, `NG` gas).
- Signal `inventory`: minus the stocks' distance from the mean of the same week in the five years before, as a share of
  that mean. Low stocks give a long position.
- `keys` says which keys are set, never what they are.

## Review focus

- The key must not appear in output, logs (DEBUG too), exceptions or stored files.
- No key, a refused key, one failed series, a truncated answer, values as text.
- No look-ahead: a later release or revision must not change an earlier score.

## Tasks

- [x] 1. `eia_release_dates`, `fetch_eia`, the log filter.
- [x] 2. `inventory` metadata, source `eia`, `inventory_run`, signal.
- [x] 3. Commands `inventories` and `keys`.
- [x] 4. Notebook 17 section (synthetic), documents with the steps to get the key.

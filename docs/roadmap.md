# Roadmap

Status: `[ ]` todo · `[~]` in progress · `[x]` done. Each milestone links its spec/plan in `docs/superpowers/` once
written.

- [x] **M0 — Skeleton**: package, error hierarchy, CPU/GPU backend selector (`array_module`), `--version` CLI, CI loop
  green (`make check`).
- [x] **M1a — Free data layer**: metadata-driven products (`instruments.toml` + `config.toml`), parametric expiry rules
  and exchange calendars; providers Yahoo, B3, B3 mirror, CSV drop with priority fetch; Parquet storage; curve service;
  generic proxy backfill into constant positions; CLI `fetch / backfill / show / instruments`; notebook 01.
  Spec: [free-data layer](superpowers/specs/2026-12-19-free-data-layer-design.md) ·
  plan: [plan](superpowers/plans/2026-12-19-free-data-layer.md).
- [~] **M1b — Rolls and paid providers**.
  - [x] Part 1, rolls: roll rules as metadata (`roll`, `roll_months`), held contract and roll schedule, tradable
    continuous series (ratio/difference-adjusted levels for charts), roll yield; ZM, ZL, GC built in; CLI
    `continuous / carry`; notebook 02. Spec: [rolls](superpowers/specs/2026-12-19-rolls-continuous-carry-design.md) ·
    plan: [plan](superpowers/plans/2026-12-19-rolls-continuous-carry.md).
  - [ ] Part 2, paid providers: Bloomberg / LSEG / Databento behind the same protocol (each its own extra, lazy SDK
    import). Waits for the author's choice of vendor.
- [ ] **M2 — Spreads and seasonality**: calendar, inter-commodity, crack/crush spreads with unit conversion; seasonal
  profiles; ADF, Engle-Granger and half-life (`stats` extra).
- [ ] **M3 — Signals and backtesting**: carry, momentum, value and seasonality signals; vectorised backtester with a cost
  model, performance statistics, GPU-batched parameter sweeps.
- [ ] **M4 — Options and risk**: Black-76 prices, Greeks and implied vol (vectorised on `xp`); vol surfaces; historical,
  parametric and Monte Carlo VaR/ES (Monte Carlo on GPU).
- [ ] **M5 — Interfaces and release**: CLI commands and FastAPI service as thin shells; docs; PyPI build.

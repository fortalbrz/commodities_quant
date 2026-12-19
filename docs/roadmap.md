# Roadmap

Status: `[ ]` todo · `[~]` in progress · `[x]` done. Each milestone links its spec/plan in `docs/superpowers/` once
written.

- [x] **M0 — Skeleton**: package, error hierarchy, CPU/GPU backend selector (`array_module`), `--version` CLI, CI loop
  green (`make check`).
- [ ] **M1 — Data and curves**: choose the first vendor; `DataSource` protocol, first adapter, Parquet cache; `Settings`;
  contract specs and expiry calendars; roll schedules, continuous series (difference/ratio adjusted), carry and roll yield.
- [ ] **M2 — Spreads and seasonality**: calendar, inter-commodity, crack/crush spreads with unit conversion; seasonal
  profiles; ADF, Engle-Granger and half-life (`stats` extra).
- [ ] **M3 — Signals and backtesting**: carry, momentum, value and seasonality signals; vectorised backtester with a cost
  model, performance statistics, GPU-batched parameter sweeps.
- [ ] **M4 — Options and risk**: Black-76 prices, Greeks and implied vol (vectorised on `xp`); vol surfaces; historical,
  parametric and Monte Carlo VaR/ES (Monte Carlo on GPU).
- [ ] **M5 — Interfaces and release**: CLI commands and FastAPI service as thin shells; docs; PyPI build.

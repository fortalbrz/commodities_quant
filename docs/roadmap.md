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
- [x] **M2 — Spreads and seasonality**: unit registry; spreads as metadata (`spreads.toml`, `config.toml [spreads]`):
  board crush, 3:2:1 crack, Brazil FOB premium, calendar spreads, fixed packages; tradable spread pnl on the legs'
  common dates; seasonal profiles and an expanding (no look-ahead) seasonal mean; half-life on the GPU, ADF and
  Engle-Granger (`stats` extra); RB and HO built in; CLI `spread / spreads / seasonal`; notebook 03.
  Spec: [spreads](superpowers/specs/2026-12-19-spreads-seasonality-design.md) ·
  plan: [plan](superpowers/plans/2026-12-19-spreads-seasonality.md).
- [x] **M3 — Signals and backtesting**: asset panel over roots and spreads (traded mask); momentum, carry, value and
  seasonal signals (own-row windows, no look-ahead); sign, rank, risk-adjust and vol targeting; point-in-time backtest
  with per-asset and roll costs; performance statistics; GPU-batched momentum sweep (x11 on the benchmark); CLI
  `backtest / sweep`; notebook 04.
  Spec: [signals](superpowers/specs/2026-12-19-signals-backtest-design.md) ·
  plan: [plan](superpowers/plans/2026-12-19-signals-backtest.md).
- [x] **M15 — Release 1.2.0**: public data with release dates (COT, weather, ENSO, EIA stocks), Databento settlements,
  regimes and ML in the services, paper accounts, Student-t GARCH, `price-option` with Bjerksund-Stensland and SABR, every
  parameter in `config.toml`; notebooks 17 to 19. EIA and Databento are not verified with a real key.
  Spec: [roadmap to 1.2.0](superpowers/specs/2026-12-25-roadmap-1-2-0-design.md); plans of 2026-12-25 in
  `docs/superpowers/plans/`.
- [x] **M14 — Point-in-time revisions and a survivorship-aware universe** (`feat/infrastructure`, release 1.1.2): vintage
  tables (`as_of`, `pit_series`, look-ahead gap, revision bias), universe membership and survivorship bias;
  `vintage_run`, `universe_run`, commands `vintages` and `universe`; notebook 16. Paid providers, the order layer and
  longer seed data are not done. Spec: [infrastructure](superpowers/specs/2026-12-20-infrastructure-design.md) ·
  plan: [plan](superpowers/plans/2026-12-20-infrastructure.md).
- [x] **M13 — Tail-risk models** (`feat/risk-models`, release 1.1.2): GARCH and filtered simulation, EVT, Kupiec /
  Christoffersen, stress windows and shocks, risk contributions and factor attribution; `tail_risk_run`, `tail-risk`,
  `POST /v1/risk/tail`; notebook 15. Student-t shocks and a
  constant-correlation covariance came with 1.2.0 (`feat/garch-t`).
  Spec: [risk models](superpowers/specs/2026-12-20-risk-models-design.md) ·
  plan: [plan](superpowers/plans/2026-12-20-risk-models.md).
- [x] **M12 — Option models** (`feat/options-models`, release 1.1.2): Bachelier, BAW + tree, SVI with arbitrage
  checks, hedged P&L attribution, variance premium; `model` on the price route; notebook 14. SABR,
  Bjerksund-Stensland, American Greeks, `style` and the `price-option` command came with 1.2.0
  ([plan](superpowers/plans/2026-12-25-option-command.md)).
  Spec: [options models](superpowers/specs/2026-12-20-options-models-design.md) ·
  plan: [plan](superpowers/plans/2026-12-20-options-models.md).
- [x] **M11 — Execution realism** (`feat/execution-costs`, release 1.1.2): liquidity-aware cost frame with slippage,
  roll spreading and roll cost, limit-move locks, FX conversion; `backtest` accepts `roll_days`, `roll_cost`,
  `limit_pct`, `slip_sigma`; notebook 13.
  Spec: [execution](superpowers/specs/2026-12-20-execution-costs-design.md) ·
  plan: [plan](superpowers/plans/2026-12-20-execution-costs.md).
- [x] **M10 — Portfolio construction** (`feat/portfolio`, release 1.1.2): Ledoit-Wolf covariance, inverse-vol / risk
  parity / HRP weights, book-level volatility targeting, no-trade bands, gross / margin limits, square-root impact
  and capacity; `backtest` accepts `sizing`, `cov_window`, `buffer`, `max_gross`; notebook 12.
  Spec: [portfolio](superpowers/specs/2026-12-20-portfolio-design.md) ·
  plan: [plan](superpowers/plans/2026-12-20-portfolio.md).
- [x] **M9 — Commodity-specific signals** (`feat/commodity-signals`, release 1.1.2): curve factors and basis-momentum,
  skewness / idiosyncratic volatility, Carver trend ensemble, HMM and CUSUM regimes, ridge signal with purged
  walk-forward, COT / fundamentals / weather with the release-date rule; `backtest` accepts `skewness`, `idio_vol`,
  `trend`; notebook 11.
  Spec: [signals](superpowers/specs/2026-12-20-commodity-signals-design.md) ·
  plan: [plan](superpowers/plans/2026-12-20-commodity-signals.md).
- [x] **M8 — Validation of backtests** (`feat/validation`, release 1.1.2): deflated Sharpe, p-value adjusters and the
  Harvey-Liu-Zhu haircut, White Reality Check and Hansen SPA, probability of backtest overfitting (CSCV), stationary
  bootstrap intervals, purged and embargoed K-fold and walk-forward splits, `validate_trials` with a verdict;
  `sweep_returns`, service `validate_run`, CLI `validate`, API `POST /v1/validate`.
  Spec: [validation](superpowers/specs/2026-12-20-validation-design.md) ·
  plan: [plan](superpowers/plans/2026-12-20-validation.md).
- [x] **M4 — Options and risk**: Black-76 prices, Greeks and implied vol (vectorised on `xp`, in-house special
  functions); option quote files; vol surfaces with calendar and butterfly diagnostics; a book of futures and options
  on its valuation date; historical, parametric (delta-normal) and Monte Carlo VaR/ES with full revaluation (Monte
  Carlo paths identical on every device); `var_es` of a backtest; CLI `iv / risk`; notebook 05.
  Spec: [options and risk](superpowers/specs/2026-12-20-options-risk-design.md) ·
  plan: [plan](superpowers/plans/2026-12-20-options-risk.md).
- [~] **M5 — Interfaces and release**: `services.py` shared by the CLI and a FastAPI service on 127.0.0.1 (`serve`,
  `/v1` routes, request limits, `DataNotFoundError` → 404); release 0.1.0 (single-source version, changelog, sdist
  without seed data, CI and trusted-publishing release workflows); notebook 06. Publishing to PyPI waits for the
  author. Spec: [interfaces and release](superpowers/specs/2026-12-20-interfaces-release-design.md) ·
  plan: [plan](superpowers/plans/2026-12-20-interfaces-release.md).
- [x] **M6 — Relationships between series**: prewhitened cross-correlation with a Šidák p-value, a lead-lag matrix
  batched on `xp`, Hayashi-Yoshida across calendars, Granger; ADF, DF-GLS, PP, KPSS and Zivot-Andrews with a
  verdict; Johansen with wild-bootstrap p-values, DOLS / FM-OLS / CCR hedge ratios, Phillips-Ouliaris, a Kalman hedge;
  services, CLI `leadlag / coint / unitroot`, API routes; notebook 07.
  Spec: [relationships](superpowers/specs/2026-12-20-relationships-design.md) ·
  plan: [plan](superpowers/plans/2026-12-20-relationships.md).
- [x] **M7 — Deseasonalization**: harmonic regression in calendar time (batched, BIC, expanding without
  look-ahead), MSTL, unobserved components and seasonality tests for single series; for futures curves a seasonal
  premium per delivery month from every contract (Driscoll-Kraay errors, month or Fourier basis, expanding), the
  Sørensen two-factor model and constant-maturity PCA; services, CLI `deseason / curve-season`, API routes;
  notebook 08. Research: [state of the art](research/2026-12-20-deseasonalization-sota.md) ·
  Spec: [deseasonalization](superpowers/specs/2026-12-20-deseasonalization-design.md) ·
  plan: [plan](superpowers/plans/2026-12-20-deseasonalization.md).

# Architecture

`commodities-quant` is one Python library with two thin shells, a Typer CLI and a FastAPI service, that contain no
business logic. Products are metadata (`instruments.toml` merged with `config.toml`); market data enters through
providers (`curve_history(spec, start, end)`) and is stored locally as Parquet. Curves, spreads,
signals, backtests, options and risk are pure functions over pandas objects (host side) and `xp` arrays (NumPy or CuPy).
Heavy numerics run on an NVIDIA GPU whenever one is usable.

```
 CLI (typer) ──┐                                   ┌── providers/<name>.py (yahoo, b3, b3_mirror, csv; paid: M1b)
 HTTP (fastapi)┼──► core: curves · spreads ·       │
 Python API ───┘          seasonality · signals ·  ├── storage.py          (Parquet in data_dir)
                          backtest · options · risk│
                               │                   └── instruments.toml ──► contracts.py (specs, expiry rules)
                               ▼
                 backend.array_module() ──► CuPy (GPU) │ NumPy (CPU)
```

## Design rules
| Rule | Consequence |
|---|---|
| **One core, thin shells** | CLI and API parse input, call the library, format output. |
| **Point in time** | A value at `t` uses only data known at `t`; positions formed at `t` earn returns from `t+1`. Roll dates come from calendars, not from future volume. |
| **Tradable P&L** | P&L uses the held contract's prices × multiplier. Back-adjusted continuous series are for signals and charts only. |
| **GPU for heavy array work** | Numerical kernels take `xp = array_module(device)` and use the NumPy API shared with CuPy. Host-side pandas does alignment and calendars; data moves to the device once per batch (`xp.asarray`) and back once (`to_numpy`). |
| **GPU where it pays** | GPU targets wide work: Monte Carlo risk, option grids and implied-vol batches, backtest parameter sweeps, large cross sections. Short per-series time-series work stays in pandas on the CPU. cuDF is not used: RAPIDS has no native Windows support. |
| **Pure / immutable** | Value objects are frozen dataclasses; no module-level mutable state; per-worker RNG from `SeedSequence`. |
| **Two error tiers** | Fatal errors (`BackendError`, config, auth) raise before work starts; per-contract or per-symbol failures return as sentinel results. |
| **Lazy heavy imports** | `cupy` is imported only in `backend.py`; vendor SDKs only in their adapter; `typer`/`fastapi` only in the shells. |
| **Products are data** | Roots, months, expiry rules, units, symbols and provider lists live in `instruments.toml` / `config.toml`; no code special-cases a root. |
| **Paid-vendor data stays local** | Paid-vendor downloads live in `data/vendor/` (git-ignored) and are never committed; the API never returns them raw and binds `127.0.0.1` by default. Free seed data (Yahoo, B3) is committed. |

## Modules (`src/commodities_quant/`)
| Module | Responsibility | Status |
|---|---|---|
| `errors.py` | `CommoditiesQuantError` → `BackendError`, `ConfigError` (→ `UnitError`), `ContractError`, `DataNotFoundError`, `DependencyError`. | M0, M1a, M2, M5 |
| `backend.py` | `array_module(device)`, `gpu_available()`, `to_numpy()`; device precedence argument > `COMMODITIES_QUANT_DEVICE` > `auto`. | M0 |
| `cli.py` | Typer app `commodities-quant`: `fetch`, `backfill`, `show`, `instruments`, `continuous`, `carry`, `spread`, `spreads`, `seasonal`, `backtest`, `sweep`, `validate`, `iv`, `risk`, `leadlag`, `coint`, `unitroot`, `deseason`, `curve-season`, `serve`; argument parsing and printing over `services`. | M1a, M1b, M2, M3, M4, M5, M6, M7 |
| `config.py` | `Settings` (TOML + env): `data_dir`, `device`, provider options, instruments; `load_settings`. | M1a |
| `calendars.py` | Exchange holiday calendars `us`, `b3`, `weekdays`. | M1a |
| `contracts.py` | `ContractSpec`, parametric `ExpiryRule`, `RollRule`, `Mirror`, month codes, symbol templates, listing. | M1a, M1b |
| `instruments.py`, `instruments.toml` | Built-in product metadata and the override merge. | M1a |
| `models.py`, `storage.py` | History schema, sentinel results, schema-checked atomic Parquet, merge. | M1a |
| `providers/` | `Provider` / `HistorySource` protocols; Yahoo, B3, B3 mirror, CSV; registry. | M1a |
| `providers/databento.py`, `vendor_services.py` | Paid settlements: price first, limit, download, separate store. Lazy client, own extra. | 1.2.0 |
| `paper.py`, `paper_services.py` | Paper accounts: a pure engine (one day: mark, stop, fill, decide) and accounts on disk with dated ledgers. No broker. | 1.2.0 |
| `parameters.py`, `parameters.toml` | Defaults of the parameters, overridden by `[parameters.<section>]` of `config.toml`. | 1.2.0 |
| `fetch.py` | Priority fetch across a root's providers. | M1a |
| `curves.py` | `CurveService` (curve snapshots, histories). | M1a |
| `rolls.py` | `held_contract`, `held_contracts`, `roll_schedule`: which contract a rolled position holds. | M1b |
| `continuous.py` | `continuous_series`: booked contract, its price and own return, chart-only adjusted levels. | M1b |
| `carry.py` | `roll_yield`: annualised ln(F_near / F_far) along the held cycle. | M1b |
| `backfill.py` | Proxy backfill into constant positions `<prefix>01..nn`. | M1a |
| `units.py` | Price units `currency/quantity`, quantity registry (mass, volume, energy, bushel), `price_factor`; no FX. | M2 |
| `spreads.py`, `spreads.toml` | `SpreadSpec` from metadata (driver leg, coefficients, load-time checks); `spread_series`, `calendar_spread`. | M2 |
| `seasonality.py` | `seasonal_profile`, `seasonal_paths`, `expanding_seasonal` (earlier years only). | M2 |
| `stats.py` | `half_life` (masked OLS on `xp`, many columns at once), `adf`, `engle_granger` (statsmodels, `stats` extra). | M2 |
| `panel.py` | `AssetPanel` (unit pnl, rolled, traded) from continuous and spread series; carry over holidays. | M3 |
| `signals/` | `momentum`, `carry_signal`, `value`, `seasonal_signal`; `ts_sign`, `cs_rank`, `risk_adjust`, `vol_target`; window kernels on `xp`. | M3 |
| `backtest.py` | Point-in-time backtest: t+1 earnings, roll trades, per-asset costs, gap counting; `_run` kernel on `xp`. | M3 |
| `performance.py` | `PerformanceStats`, `performance`; `_stats` on `(P, T)` arrays shared with the sweep. | M3 |
| `sweep.py` | `momentum_sweep`: every (lookback, skip, vol window) at once on `xp`, chunked by memory; `sweep_returns`: their net daily returns. | M3, M8 |
| `signals/curve.py`, `signals/factors.py`, `signals/trend.py` | Curve factors and basis-momentum; skewness and idiosyncratic volatility; Carver EWMAC ensemble with expanding scalars and FDM. | M9 |
| `regime.py` | Gaussian HMM (EM, forward filter) and CUSUM. | M9 |
| `ml.py` | Pooled ridge signal with purged walk-forward evaluation. | M9 |
| `model_services.py` | Regime and ridge reports on a series or a panel: window choice, in-sample and out-of-sample rows apart. | 1.2.0 |
| `exogenous.py` | COT / fundamentals / weather from files, `align_release` (point in time). | M9 |
| `public_data.py`, `public_services.py` | Free public data: download client, release calendars and the vintage store in `data/exogenous/` (COT, weather, ENSO, EIA stocks). Signals read only the store. | 1.2.0 |
| `weather.py`, `weather.toml` | Weather groups as data; degree days and same-day-of-year anomalies. | 1.2.0 |
| `portfolio.py` | Ledoit-Wolf covariance, inverse-vol / risk-parity / HRP weights, book-level `portfolio_positions`, no-trade bands, gross / margin limits, square-root impact and capacity curve. Pure and point in time. | M10 |
| `execution.py` | Liquidity-aware cost frame (volume multiplier, slippage), limit-move locks, FX conversion of unit pnl; `backtest` takes the cost frame, `roll_days`, `roll_cost`. | M11 |
| `validation.py` | Is the best of many trials more than luck: PSR / deflated Sharpe, p-value adjusters and the HLZ haircut, stationary bootstrap (Reality Check, SPA, intervals) by count-matrix matmul on `xp`, PBO (CSCV), purged K-fold and walk-forward splits, `validate_trials`. Per-replicate `SeedSequence` streams: device, chunk and worker invariant. | M8 |
| `special.py` | `erfc`, `norm_cdf`, `norm_cdf2` (bivariate), `norm_pdf`, `norm_ppf` on `xp`; `student_t_pdf`, `student_t_sf`, `student_t_ppf` (scalars). No SciPy. | M4 |
| `option_models.py` | Bachelier; American prices (Barone-Adesi-Whaley, Bjerksund-Stensland 2002, binomial) with Greeks and implied vols; SVI and SABR fits with arbitrage checks; delta-hedged P&L attribution; variance-premium signal. `price_option` / `option_vol` choose a model for the command and the API. NumPy only. | M12, 1.2.0 |
| `options.py` | Black-76 price and Greeks, implied vol (bracketed Newton on ln price, active-set loop) on `xp`; option quote files, forwards, `implied_vols`. | M4 |
| `surface.py` | `VolSurface` (linear in k, linear in total variance across expiries), `vol_surface`, `arbitrage()`. | M4 |
| `vintages.py` | Vintage tables of revised series read point in time: `as_of`, `pit_series`, look-ahead gap, revision statistics. | M14 |
| `universe.py` | Listing spells, membership grid and mask, survivorship-bias measure. | M14 |
| `risk_models.py` | GARCH(1,1) with normal or Student-t shocks, constant-correlation covariance, filtered historical simulation, extreme value VaR / ES, Kupiec and Christoffersen tests, rolling VaR, stress windows and shocks, risk contributions, factor attribution. NumPy only. | M13 |
| `risk.py` | `Book`, `book`, `risk_returns`, `revalue`, `var_es`; historical, parametric and Monte Carlo VaR/ES. | M4 |
| `services.py` | Orchestration shared by the CLI and the API: stored data by `Settings`, panels, risk dates; `DataNotFoundError` for absent stored data. | M5 |
| `api.py` | FastAPI app on 127.0.0.1 (`api` extra): `/v1` routes over `services`, records JSON, error mapping, request limits. | M5, M6, M7 |
| `leadlag.py` | Prewhitened cross-correlation with a robust (shared-volatility) Šidák p-value, lead-lag matrix (one matrix product per lag on `xp`), Hayashi-Yoshida, Granger, `var_order`. | M6 |
| `unitroot.py` | `unit_root` (ADF, DF-GLS, PP, KPSS, Zivot-Andrews from `arch`) and `verdict`. | M6 |
| `cointegration.py` | `hedge_ratio` (DOLS, FM-OLS, CCR, OLS, Johansen), `phillips_ouliaris`, `kalman_hedge`, `johansen` with a wild bootstrap batched on `xp`. | M6 |
| `deseasonalize.py` | `harmonic_seasonal` (calendar-time Fourier on differences, BIC, batched on `xp`), `expanding_harmonic`, `mstl`, `unobserved_seasonal`, `seasonality_tests`, `season_verdict`. | M7 |
| `curve_seasonality.py` | `seasonal_premium` by delivery month (per-date level and slope projected out, Driscoll-Kraay se), `expanding_premium`, `deseasonalize_curve`, `sorensen` (state space), `constant_maturity`, `seasonal_pca`. | M7 |

## Decisions log
- 2026-12-20 — Deseasonalization (M7): a curve's seasonal is a premium per **delivery month** shared by every
  contract, estimated after projecting each date's level and slope out of the log prices (Borovkova-Geman with a
  slope), not a calendar seasonal per contract: nearby series roll through delivery months and give seasonals that
  disagree. Month dummies enter as orthonormal sum-to-zero contrasts (a pseudo-inverse of the full dummies inverted
  rounding noise); months never observed are NaN. Driscoll-Kraay errors use a tenth of the dates as bandwidth
  (fixed-b): the rule-of-thumb bandwidth covered 62 % in simulations with persistent contract deviations. Single
  series default to a harmonic regression in calendar time on differences (levels on a random walk fit spurious
  seasonals); MSTL and unobserved components (statsmodels) for seasonals that drift. The Sørensen model is a
  statsmodels `MLEModel`; its arrays keep the parameters' dtype so complex-step standard errors are right.
- 2026-12-20 — Relationships (M6): statsmodels and `arch` (one new dependency of the `stats` extra) for the tests
  whose p-values need published response surfaces; in-house NumPy/CuPy where neither does it well (prewhitened CCF
  with a Šidák p-value, the lead-lag matrix, Hayashi-Yoshida, Johansen and its wild bootstrap, the Kalman hedge).
  Johansen's statistics equal statsmodels' for one or more lagged differences; the level regressor is always the
  previous row (statsmodels uses the current row when there are none). Stored series reach the interfaces only with
  an intercept, so appended data, which shifts earlier levels by a constant, does not move an estimate. DOLS searches
  at most n^(1/3) leads and lags: `arch`'s default overfits short samples.
- 2026-12-20 — Interfaces (M5): one orchestration layer, `services.py`, under both shells; the CLI and the FastAPI
  app only translate arguments and results, so a number is the same from the library, the CLI and the API.
  `DataNotFoundError` (404 / exit 1) means only that stored data the call names is absent; a computation that has
  data but no result answers 200 with empty rows or NaN with a note. The server binds 127.0.0.1 with no option to
  change it; request rows travel in the body and a root never becomes part of a path unless it is a configured
  identifier. A generic RPC route and a separate API package were rejected. Release 0.1.0: hatch reads the version
  from `__init__.py`; the sdist leaves out the seed data and notebooks; PyPI publishing uses trusted publishing on a
  `v*` tag.
- 2026-12-20 — Options and risk (M4): European Black-76 on futures only (American exercise, other models and
  stochastic volatility out of scope). The normal functions are in-house (`special.py`: CPython's former erfc
  series + continued fraction, Acklam + Halley for the quantile) so one code path runs on NumPy and CuPy without
  SciPy. Implied vol returns NaN rather than a wrong number when the price cannot determine it (`IV_RESOLUTION`).
  Risk: one factor per root (front continuous log returns), every forward of a root moves together, options are
  revalued in full with sticky-strike vols, one currency per book (no FX). Monte Carlo draws each block of 65,536
  paths from its own `SeedSequence` stream on the host, so results do not depend on the memory budget or the
  device; the GPU only revalues. GPU defaults (`OPTIONS_GPU_PAYS`, `MC_GPU_PAYS`) follow the M3 keep rule: a
  recorded benchmark (`scripts/bench_options.py`) must win end to end. It did (2026-12-20, idle RTX 5060 Ti):
  10^6 implied vols x17, Monte Carlo 100 000 paths x26, so both are True; `OPTIONS_GPU_MIN_SIZE` rose to 131,072
  because `implied_vol` is slower on the GPU at 65,536 quotes.
- 2026-12-19 — Backtests run in unit-pnl space (M3): roots earn their continuous return per unit of notional, spreads
  their pnl per package, so one engine covers both and positions are units held. A `traded` mask separates a market
  holiday (position carried, nothing earned) from a data gap (earns 0, counted in `n_missing`, logged). A position
  decided at the close of `t` earns `t+1`; on a roll row the asset trades `|old| + |new|`. Volatility targeting is per
  asset and split by the number of assets with a position that day (carried over holidays). An event-driven engine and external backtest libraries were rejected.
- 2026-12-19 — GPU keep rule (M3): a GPU path is the default only when a recorded end-to-end benchmark wins.
  `momentum_sweep` (N=20, T=5000, P=256): CPU 1.41 s, GPU 0.12 s, equal within 1e-9 — `SWEEP_GPU_PAYS = True`. A
  single backtest stays on pandas/NumPy. CuPy lacks `maximum.accumulate`, so the running peak is a log-step scan.
- 2026-12-19 — CuPy (`gpu` extra, `cupy-cuda13x[ctk]`) is the GPU layer, with NumPy fallback through `array_module` —
  one code path for both devices; RAPIDS/cuDF is not available on native Windows; driver 610 supports CUDA 13.
- 2026-12-19 — Dependencies only when imported: core is numpy; `cli` (typer) and `gpu` (CuPy) are extras. Each later
  library is added in the change that first uses it.
- 2026-12-19 — Free data first (M1a): Yahoo and B3 behind a `Provider` protocol; paid vendors (M1b) plug into the same
  protocol from `config.toml`, each in its own extra.
- 2026-12-19 — Products are metadata, not code: `instruments.toml` + `config.toml [instruments]` give root, listing
  months, calendar, expiry rule, unit, symbols and provider priority; soybeans were only the first worked example.
- 2026-12-19 — Rolls are metadata (M1b): a `roll` rule (expiry-style, or `before_expiry = n`; default 5 sessions) and
  optional `roll_months` per instrument. Volume/open-interest rolls were rejected: they need data the free sources lack
  and make the schedule depend on prices. Tradable returns are the booked contract's own returns; back-adjusted
  levels are for charts only and break at a missing price instead of being filled.
- 2026-12-19 — Spreads are metadata (M2): legs (root, signed quantity, unit) in `spreads.toml` / `config.toml
  [spreads]`, converted by a unit registry into the spread's unit; no FX (a currency mismatch is a `UnitError`). The
  first leg drives the roll cycle and dates; each other leg holds its first listed month on or after the driver's
  delivery month, and a leg that would roll before the driver is a `ConfigError`. Rows are the legs' common dates; the
  pnl of a row is the change of the package booked since the previous row. pint and per-spread functions were rejected.
- 2026-12-19 — Expiry rules are parametric (`business_days_before`, `business_days_before_month_end`, `day_of_month`)
  and pinned by tests to published exchange dates and to the maturities stored in the seed data.

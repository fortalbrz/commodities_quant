# Architecture

`commodities-quant` is one Python library with two thin shells, a Typer CLI and a FastAPI service, that contain no
business logic. Vendor data enters through a `DataSource` protocol and is cached locally as Parquet. Curves, spreads,
signals, backtests, options and risk are pure functions over pandas objects (host side) and `xp` arrays (NumPy or CuPy).
Heavy numerics run on an NVIDIA GPU whenever one is usable.

```
 CLI (typer) ──┐                                   ┌── data/<vendor>.py  (vendor SDK, lazy import)
 HTTP (fastapi)┼──► core: curves · spreads ·       │
 Python API ───┘          seasonality · signals ·  ├── data/cache.py     (Parquet in data_dir, outside the repo)
                          backtest · options · risk│
                               │                   └── contracts.py      (specs, expiry calendars)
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
| **Licensed data stays local** | Raw vendor data lives in `data_dir` and is never committed. The API never returns raw vendor data and binds `127.0.0.1` by default. |

## Modules (`src/commodities_quant/`)
| Module | Responsibility | Status |
|---|---|---|
| `errors.py` | `CommoditiesQuantError` → `BackendError`. | M0 |
| `backend.py` | `array_module(device)`, `gpu_available()`, `to_numpy()`; device precedence argument > `COMMODITIES_QUANT_DEVICE` > `auto`. | M0 |
| `cli.py` | Typer app `commodities-quant` (`--version` today). | M0 |
| `config.py` | `Settings` (TOML + env): `data_dir`, `device`; precedence argument > env > file > default. | M1 |
| `contracts.py` | `ContractSpec` (root, exchange, unit, currency, multiplier, tick), month codes, expiry, first-notice and last-trade calendars. | M1 |
| `data/base.py` | `DataSource` protocol: `fetch(contracts, start, end)` → long-format frame. | M1 |
| `data/cache.py` | Parquet cache keyed by vendor/contract/date range (`parquet` extra). | M1 |
| `data/<vendor>.py` | First vendor adapter (Bloomberg, LSEG or Databento; to be decided), lazy SDK import, own extra. | M1 |
| `curves.py` | Term-structure snapshots, roll schedules, continuous series, carry and roll yield. | M1 |
| `spreads.py`, `seasonality.py`, `stats.py` | Spreads with unit conversion; seasonal profiles; ADF, Engle-Granger, half-life (`stats` extra). | M2 |
| `signals/` | Carry, momentum, value, seasonality → score/position panels. | M3 |
| `backtest.py`, `performance.py` | Vectorised backtest, costs, statistics; parameter sweeps batched on `xp`. | M3 |
| `options.py` | Black-76 price, Greeks, implied vol on `xp`; vol surfaces. | M4 |
| `risk.py` | Historical, parametric and Monte Carlo VaR/ES (Monte Carlo on GPU). | M4 |
| `api.py` | FastAPI app (`api` extra). | M5 |

## Decisions log
- 2026-12-19 — CuPy (`gpu` extra, `cupy-cuda13x[ctk]`) is the GPU layer, with NumPy fallback through `array_module` —
  one code path for both devices; RAPIDS/cuDF is not available on native Windows; driver 610 supports CUDA 13.
- 2026-12-19 — Dependencies only when imported: core is numpy; `cli` (typer) and `gpu` (CuPy) are extras. Each later
  library is added in the change that first uses it.
- 2026-12-19 — Data comes from a paid vendor behind `DataSource`; which vendor comes first is decided at the start of M1.

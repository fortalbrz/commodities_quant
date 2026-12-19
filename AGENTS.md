# AGENTS.md

Guidelines for any agent (human or AI) contributing to **commodities-quant**.
Overview for LLMs: [`llms.txt`](llms.txt) · full reference: [`llms-full.txt`](llms-full.txt) · users: [`README.md`](README.md).

## Read first (in this order)

1. [`docs/vision.md`](docs/vision.md) — what and why; goals and non-goals.
2. [`docs/architecture.md`](docs/architecture.md) — modules, design rules, data flow.
3. [`docs/roadmap.md`](docs/roadmap.md) — milestones; the current one is marked.
4. [`docs/superpowers/specs/`](docs/superpowers/specs) and [`docs/superpowers/plans/`](docs/superpowers/plans) — approved designs and
   implementation plans for in-flight work.

## Workflow

**Always use the superpowers skills.** Non-trivial change = **brainstorm → spec → plan → implement → verify**. Specs go to
`docs/superpowers/specs/YYYY-MM-DD-<topic>-design.md`, plans to `docs/superpowers/plans/`. Commit them with the code they
describe; update `docs/architecture.md` / `docs/roadmap.md` when a decision changes them. Do not restate in prose what a
config already enforces.

## Hard rules

- **Errors**: everything raised derives from `CommoditiesQuantError` (`errors.py`).
- **No look-ahead**: a value at `t` uses only data known at `t` (roll dates included); positions formed at `t` earn returns
  from `t+1`. Every signal/backtest has a test that perturbing data after `t` leaves outputs up to `t` unchanged.
- **Tradable P&L**: P&L and returns come from the held contract's prices × multiplier, never from back-adjusted levels.
- **GPU for heavy array work**: Monte Carlo, option grids, parameter sweeps and large cross sections run on
  `xp = array_module(device)` (CuPy on GPU, NumPy fallback) using only the API both share; `cupy` is imported only in `backend.py`. Every GPU path has a CPU parity test with an explicit
  tolerance, and is kept only if a recorded benchmark shows it faster end to end.
- **Determinism**: pure functions, immutable value objects, no module-level mutable state, per-worker RNG from
  `SeedSequence`; results are `n_jobs`-invariant. Deterministic kernels match CPU vs GPU within a stated tolerance;
  seeded random streams differ by device, so Monte Carlo results agree statistically, not bitwise.
- **Non-stop batch**: a failing contract/symbol is logged and returned as a sentinel result; the run continues.
- **Vendor isolation**: vendor SDKs live only in `data/<vendor>.py`, imported lazily, each in its own extra; offline
  tests never need a vendor or the network (real services: `live` marker).
- **Licensed data stays local**: raw vendor data lives in `data_dir`, is never committed, never returned raw by the API;
  servers bind `127.0.0.1` by default.
- **Secrets** only in the environment (`.env`, git-ignored); never logged, never in exception text.
- **Docs in sync**: public API / env var / config key changes update `README.md`, `llms.txt`, `llms-full.txt`,
  `.env.example`, `config.example.toml` (`tests/test_docs.py` fails on drift).

## Layout

```
src/commodities_quant/   the package (absolute imports only)
tests/                  offline tests; live tests use the `live` marker (opt-in)
docs/                   vision, architecture, roadmap, development, superpowers/{specs,plans}
```

## Quality gates (CI fix order)

`make check` = `uv run ruff format .` → `uv run ruff check . --fix` → `uv run pyrefly check` → `uv run pytest -x`
(coverage ≥ 90 %). Dependencies: only what the code imports; add one (`uv add`) in the change that first uses it.
Package management: **`uv` only** (`uv add`, `uv sync --all-extras`); commit `uv.lock`; never bare `pip`.
GPU parity tests run when a CUDA device is usable and skip otherwise; the CPU fallback is always tested with fakes.
Simulate a machine without a GPU with `CUDA_VISIBLE_DEVICES=-1`.
Style is enforced by [`ruff.toml`](ruff.toml) and [`pyproject.toml`](pyproject.toml) — do not restate it here.

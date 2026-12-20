# Development guide

```bash
uv sync --all-extras         # core + dev group + extras
cp .env.example .env         # secrets; .env is git-ignored
make check                   # format → lint → typecheck → test (CI order)
make help                    # every task
```

`uv` only (never bare `pip`); commit `uv.lock`. Python ≥ 3.10.

## Conventions
- Absolute imports, Google docstrings, lazy `%` logging, no `print` outside the CLI — enforced by `ruff.toml`.
- One `logger = logging.getLogger(__name__)` per module.
- Tests: offline by default (fakes, `tmp_path`); real services behind `@pytest.mark.live`.
- Every new env var / config key goes into `.env.example` / `config.example.toml` and `llms-full.txt`.

## Adding a feature
1. Brainstorm → `docs/superpowers/specs/…-design.md` → plan in `docs/superpowers/plans/`.
2. Tests first, then code; run `make check`.
3. Update `docs/architecture.md`, `docs/roadmap.md`, `README.md`, `llms.txt`, `llms-full.txt`.

## Notebooks
Every feature ships a notebook section. Notebooks are generated, never edited by hand:
`notebooks/_build/<NN>_<topic>.py` lists cells with `md()` / `code()` (first code cell: `SETUP_CELL`) and calls
`build()`, which executes it headless in the repo root and saves the outputs. `make nb-02` rebuilds one,
`make notebooks` all; `tests/test_notebooks.py` checks validity, execution, errors, size and local paths. Notebooks
run offline (fixtures, scratch dir); network cells sit behind `NOTEBOOK_LIVE=1`.

## Adding an instrument
Products are data. For a product the package does not ship, add a table to `config.toml`:

```toml
[instruments.ZR]
name = "Rough rice"
exchange = "CBOT"
calendar = "us"                     # us | b3 | weekdays
months = "FHKNUX"                   # listed delivery months (month codes)
unit = "US$/cwt"
expiry = { rule = "business_days_before", day = 15, n = 1 }
symbols = { yahoo = "{root}{month}{yy}.CBT" }
providers = ["yahoo"]               # priority order
roll = { rule = "business_days_before_month_end", n = 4, month_offset = -1 }   # optional; default 5 sessions before expiry
roll_months = "NX"                  # optional: months a rolled position holds (default: all listed)
```

Expiry rules: `business_days_before` (`day`, `n`, `month_offset`, `n_if_holiday`), `business_days_before_month_end`
(`n`, `month_offset`), `day_of_month` (`day`, `month_offset`). Symbol fields: `{root} {month} {yy} {yyyy} {code}`.
`roll` takes the same rule kinds or `{ before_expiry = n }`; a roll that would fall after its expiry is a `ConfigError`.
To ship it built in, add it to `src/commodities_quant/instruments.toml` with the exchange source in a comment and a
test pinning published expiry dates (`tests/test_instruments.py`).

## Adding a spread
Spreads are data. Add a table to `config.toml` (or to `src/commodities_quant/spreads.toml` with a test, to ship it):

```toml
[spreads.zs_nx]
name = "Soybeans July/November"
unit = "USc/bu"                     # the spread's price unit: currency/quantity
roll_months = "NX"                  # optional: restrict the driver's cycle
legs = [
  { root = "ZS", qty = 1, unit = "bu" },               # first leg = driver (roll cycle and dates)
  { root = "ZS", qty = -1, unit = "bu", offset = 1 },  # same root: `offset` steps along the cycle
]
```

Leg keys: `root`, `qty` (signed), `unit` (quantity), optional `months` (restrict the leg's listing; not on the driver root: use `roll_months`) and `offset` (same
root as the driver only). Units: currencies `US$`, `USc`, `R$`; mass `lb kg t st cwt ozt bag` (`sc` = `bag`), volume
`gal bbl`, `MMBtu`, `bu`. Every rule is checked at load time (`ConfigError` / `UnitError`), including that no leg rolls
before the driver over 2020-2035. `commodities-quant spreads` lists what loaded.

## GPU
- `uv sync --all-extras` installs CuPy (`gpu` extra, CUDA 13). Check: `uv run python -c "import commodities_quant as cq; print(cq.gpu_available())"`.
- Tests: GPU parity tests run when a device is usable and skip otherwise; the CPU fallback is always tested with fakes.
- Write kernels against `xp = array_module(device)`; benchmark GPU paths with `cupyx.profiler.benchmark` (it synchronises)
  on representative sizes and record the result in the spec before keeping a GPU path.

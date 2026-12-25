# Development guide

```bash
uv sync --all-extras         # core + dev and notebooks groups + extras
cp .env.example .env         # secrets; .env is git-ignored
make check                   # format → lint → typecheck → test (CI order)
make help                    # every task
```

`uv` only (never bare `pip`); commit `uv.lock`. Python ≥ 3.12; `.python-version` pins the development
environment to 3.12.

## Conventions
- Absolute imports, Google docstrings, lazy `%` logging, no `print` outside the CLI — enforced by `ruff.toml`.
- One `logger = logging.getLogger(__name__)` per module.
- Tests: offline by default (fakes, `tmp_path`); real services behind `@pytest.mark.live`.
- Every new env var / config key goes into `.env.example` / `config.example.toml` and `llms-full.txt`; a config key also goes
  into `configuration.md` (`tests/test_configuration_doc.py` fails on drift).
- A new default goes into a section of `src/commodities_quant/parameters.toml` and, commented, into `config.example.toml`; the
  service is decorated with `@configured("<section>")`. `tests/test_parameters.py` compares both files with the signatures.

## Adding a feature
1. Brainstorm → `docs/superpowers/specs/…-design.md` → plan in `docs/superpowers/plans/`.
2. Tests first, then code; run `make check`.
3. Update `docs/architecture.md`, `docs/roadmap.md`, `README.md`, `llms.txt`, `llms-full.txt`.

## Notebooks
Every feature ships a notebook section. Notebooks are generated, never edited by hand:
`notebooks/_build/<NN>_<topic>.py` lists cells with `md()` / `code()` (first code cell: `SETUP_CELL`) and calls
`build()`, which executes it headless in the repo root and saves the outputs. `make nb-02` rebuilds one (`make nb-09` the chart gallery, whose figures are stored as plotly JSON so
`tests/test_gallery_notebook.py` can check titles, axis titles and the seed/synthetic tag of each),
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
cftc = "039601"                     # optional: CFTC contract market code, for the COT signals
contract_size = 1000                # optional: size of one contract in the quantity of `unit`; paper accounts need it
inventory = "crude"                 # optional: EIA stock series (crude, cushing, gasoline, distillate, gas)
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

## Adding a signal
A signal is a pure function `f(panel, ...) -> DataFrame` (dates x assets, the panel's index and columns) in
`src/commodities_quant/signals/`, exported from `signals/__init__.py`:

- compute on each asset's own rows with `per_asset(values, panel.traded, fn)` and the window kernels of
  `signals/_windows.py` (`rolling_sum`, `rolling_mean`, `rolling_std`, `shift`; they need 80 % finite values);
- the score at `t` uses data up to `t` only: add the signal to `SIGNALS` in `tests/test_signals.py`, whose
  look-ahead test replaces every value after a cut with noise and requires identical scores before it;
- bad parameters raise `ConfigError` before any work; missing data gives NaN (flat), never an exception.

Positions are `vol_target(ts_sign(score), panel)` or `vol_target(cs_rank(risk_adjust(score, panel), panel), panel)`;
`backtest` and `performance` take them as they are. The CLI's `backtest` command lists its signals in `SIGNALS`.

## Option quotes and portfolios
- Quotes (`commodities-quant iv FILE`, `load_option_quotes`): CSV or Parquet with `base_date, underlying, contract,
  expiry, strike, kind, price` and optional `forward`, `rate`. `kind` is `C` or `P`; `price` is the market premium in
  the strike's unit; a missing forward is taken from the stored history (`last_price` of the contract on that date).
  Bad rows are dropped and counted; a missing column is a `ConfigError`.
- Portfolios (`commodities-quant risk FILE`, `load_portfolio`): `underlying, kind, strike, expiry, quantity, forward`
  and optional `vol`, `rate`. `kind` is `F`, `C` or `P`; `quantity` is signed, in the price unit's quantity (bushels,
  barrels...); `forward` is today's price of the position's contract; options need `strike`, `expiry` and (on the
  command line) `vol`. Any bad row is a `ConfigError`: a portfolio is configuration.

## Relationships between series
- Lead-lag runs on returns (roots `log1p(ret)`, spreads `pnl`); unit roots and cointegration on levels (roots
  `log(ratio_adjusted)`, spreads `difference_adjusted`, never logged). `services.relationship_series` builds both.
- A positive lag k means x leads y by k rows. Lags count rows of the common dates: with gaps in the data a row is not
  a session. Hayashi-Yoshida keeps each series' own dates.
- Stored levels are anchored at their last row, so appended data shifts every earlier level by a constant. Keep an
  intercept (`trend` c / ct, `det_order` 0 / 1): the services, CLI and API offer nothing else, and
  `tests/test_services.py::test_levels_invariant_to_appended_data` pins it across a roll.
- Related commodities share their volatility clustering. Lead-lag p-values therefore use a robust per-lag statistic
  (`Σ a b / √Σ a² b²`) and Granger an HC1 covariance; `r √n` and the plain F test reject a no-lead-lag null several
  times too often in that case (`tests/test_leadlag.py::test_pvalues_robust_to_shared_volatility`).
- Report the Johansen rank from the bootstrap. The asymptotic critical values over-reject a true rank even in long
  samples (no drift in the levels with `det_order` 0; much more with `det_order` 1), so `bootstrap=0` logs a warning.
- Too few rows (also for the lags), a constant or a collinear input give NaN and one warning; only a request that
  cannot be interpreted raises `ConfigError`. `LEADLAG_GPU_PAYS` (x1.2, a tie) and `JOHANSEN_GPU_PAYS` (GPU x0.2, slower) stay False after the 2026-12-20 benchmark (`scripts/bench_stats.py`).

## Deseasonalization
- Single series: `harmonic_seasonal` works in calendar time (`u = (date - 2000-01-01) / 365.25`), so gaps and
  holidays do not move the phase; MSTL and the unobserved-components model count rows (252 a year). Fit on
  differences (the default): on a random walk a level fit finds a larger, spurious seasonal. Two years at least.
- Curves: the seasonal is a premium per delivery month, read from the contract code (CLF27 delivers in January),
  never per calendar date or per nearby position. `seasonal_premium` needs three contracts and two delivery months on
  a date; other dates are skipped and counted. A listed month never observed is NaN, not zero.
- Signals use `expanding_harmonic` / `expanding_premium` (estimates from earlier dates only); the full-sample fits look
  ahead. `tests/test_curve_seasonality.py::test_expanding_premium_no_lookahead` pins it.
- Driscoll-Kraay standard errors assume the dependence across dates dies out within the bandwidth (a tenth of the
  dates). Contract deviations that last a contract's whole life still make them somewhat optimistic.
- `seasonal_pca` interpolates linearly in τ within a date and never across dates; its default grid stops at 1.5
  years so that curves listed about two years out bracket every point.
- 2026-12-20 benchmark (`scripts/bench_stats.py`, idle RTX 5060 Ti): `DESEASON_GPU_PAYS` is True (`expanding_harmonic` x5.1,
  `harmonic_seasonal` x1.5); `CURVE_SEASON_GPU_PAYS` stays False (`seasonal_premium` x1.1, `expanding_premium` x1.2, ties).

## GPU
- `uv sync --all-extras` installs CuPy (`gpu` extra, CUDA 13). Check: `uv run python -c "import commodities_quant as cq; print(cq.gpu_available())"`.
- Tests: GPU parity tests run when a device is usable and skip otherwise; the CPU fallback is always tested with fakes.
- Write kernels against `xp = array_module(device)`; benchmark GPU paths with `cupyx.profiler.benchmark` (it synchronises)
  on representative sizes and record the result in the spec before keeping a GPU path.
- Recorded: `uv run python scripts/bench_sweep.py` (momentum sweep, N=20 assets, T=5000 rows, P=256 combinations,
  end to end, RTX 5060 Ti): CPU 1.41 s, GPU 0.12 s, equal within 1e-9; hence `SWEEP_GPU_PAYS = True`.
- Recorded: `uv run python scripts/bench_options.py` (idle RTX 5060 Ti, host in / host out, best of 3): `implied_vol` on
  10^6 quotes CPU 28.04 s, GPU 1.65 s (x17, equal within 1e-10); `monte_carlo_var` 100 000 paths x 210 positions
  CPU 50.97 s, GPU 1.97 s (x26, equal within 1e-9); hence `OPTIONS_GPU_PAYS = MC_GPU_PAYS = True`. `implied_vol`
  crosses over near 10^5 quotes (65 536: CPU 0.53 s, GPU 0.83 s), so `OPTIONS_GPU_MIN_SIZE = 131_072`.
- Recorded 2026-12-24: `uv run python scripts/bench_validation.py` (RTX 5060 Ti, T=5000 rows, K=100 trials, B=2000
  replicates, warm, equal within 1e-8): `bootstrap_ci` CPU 0.77 s, GPU 0.22 s (x3.1 to x3.9 over four runs); `pbo` 0.06 s,
  0.03 s (x2.5); `reality_check` 0.21 s, 0.22 s (a tie). The first GPU call of a process costs 0.5 to 0.8 s more: in a new
  process `bootstrap_ci` ties at 10^7 rows x replicates (0.84 s each) and wins above (2 x 10^7: 2.26 s, 1.35 s); hence
  `VALIDATION_GPU_PAYS = True` with `VALIDATION_GPU_MIN_CELLS = 10_000_000`, for `bootstrap_ci` only. Other jobs
  shared the machine during the later runs, so times are noisy; three shapes of that size tied or slightly favoured the GPU.

## Releasing
- The version lives only in `src/commodities_quant/__init__.py` (`__version__`); hatch reads it. Add the release's
  section to `CHANGELOG.md`.
- `make dist-check` builds the sdist and wheel, runs `twine check`, installs the wheel with `[cli,api]` in a scratch
  environment and runs `commodities-quant --version` and `serve --help`. The sdist carries `src`, `tests` and the
  top-level docs only; tests that need the seed data or the docs skip without them.
- Publishing uses PyPI trusted publishing: register this repository and `.github/workflows/release.yml` (environment
  `pypi`) as a trusted publisher of `commodities-quant` once, then push a tag `vX.Y.Z` equal to `__version__`. No
  token is stored anywhere.
- New endpoints go in `api.py` and call a `services` function; the CLI command for the same thing calls the same
  function. Never return a path, a traceback or a secret in a response.

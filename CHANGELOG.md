# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **American option quotes**: `iv --model baw | bjs | tree` (and `--steps`), the same arguments in `implied_vols`,
  `quotes_with_vols` and `surface_from_quotes`, the fields `model` and `steps` of POST `/v1/options/iv` and
  `/v1/options/surface`, and the keys `model` and `steps` in `[parameters.iv]`. The default stays Black-76, so no result changes. The API
  counts 15 prices a quote against its limits for American models.

### Fixed

- `factor_attribution` with a constant factor split the intercept between the two: `alpha` was wrong. The constant factor now
  has beta NaN and share 0, with a warning.
- `survivorship_bias().mean_bias` counted a partial first or last year as a full one. It is now the bias per session times 252;
  **the number changes** when the returns do not cover whole years. The table by year is the same.

## [1.2.0] — 2026-12-25

### Added

- **Databento, a paid provider** (extra `databento`, `fetch ROOT --provider databento`, `services.fetch_paid`): settlements
  of the CBOT, NYMEX and COMEX roots from June 2010. The price is asked first and nothing is bought above `max_usd`
  (US$ 5 by default); `--dry-run` only asks. Files received are kept and never bought twice. Paid prices live in
  `data/vendor/databento/`, chosen with `--source`, `COMMODITIES_QUANT_SOURCE` or `data_source`; the API does not serve
  them. Choosing the paid store never buys: `fetch` needs `--provider databento` for that. Not verified with a real key yet.
- **Paper accounts** (`commodities-quant paper init | run | status | orders | resume`, `services.paper_init`, `paper_run`,
  `paper_status`, `paper_account`, `paper_resume`, engine `commodities_quant.paper`): follow a backtest signal day by day with
  whole contracts, next-day fills, costs, a limit per product and for the book, and a drawdown stop. Limits and capital in
  `[parameters.paper]`. State in `data/paper/<account>/`, ignored by git. No broker and no real order. Without frictions, and
  when all roots trade on the same days, the daily returns equal `backtest` within 1e-9. Notebook `19_paper.ipynb` (`make nb-19`).
- **`contract_size`** in `instruments.toml`, from the exchanges' product pages; `services.signal_positions` gives a signal's
  target positions before limits and costs.
- **Every parameter in `config.toml`**: tables `[parameters.<section>]` override the package's `parameters.toml` for the SDK,
  the commands and the API alike (cost limit of paid downloads, signal windows, targets, costs, training windows, risk
  settings, verdict thresholds, server port). An argument or option still wins. `commodities-quant parameters` shows the
  values in force and their origin; `config.example.toml` lists them all.
- **CFTC positioning, point in time** (`commodities_quant.public_data`, `fetch-data cot`, `services.fetch_public`,
  `services.cot_frame`): the free Commitments of Traders report for every product with a `cftc` code, kept in
  `data/exogenous/cot.parquet` with the first day each value could be used. The release calendar knows the holidays, the
  two reports a week that started in December 2026, and the delays of 2013, 2018-19, 2023 and 2025. A revised value is
  added, never overwritten.
- **Weather and ENSO, point in time** (`fetch-data weather`, `fetch-data enso`, `commodities-quant weather GROUP`,
  `services.weather_run`, `services.enso_frame`): daily temperature and rain from NASA POWER for groups of places in the
  US and Brazil (`weather.toml`, `[weather.<group>]`), with degree days and the anomaly against earlier years; NOAA's
  Oceanic Nino Index with its regime from the day it was confirmed. Free, no key.
- **EIA inventories, point in time** (`fetch-data eia`, `commodities-quant inventories`, `services.inventory_run`): weekly US
  stocks of crude, Cushing crude, gasoline, distillates and natural gas against the same week in the five years before,
  and the backtest signal `inventory` for `CL RB HO NG`. Needs a free key in `EIA_API_KEY`; the key never reaches a
  message, a log or a file. Built from the EIA documentation and not yet run with a real key.
- **`commodities-quant keys`** lists which API keys are set, never their values; `sdk_quick_start.md` chapter 16 has the steps to
  get and store them.
- **Regimes and machine learning on stored data**: `services.regime_run` and `services.ml_run`, the commands `regime` and `ml`,
  the routes `POST /v1/regime` and `POST /v1/ml`, and the backtest signal `ml`. The reports separate the rows a model was
  fitted on from the rows that test it. `ridge_signal` takes other features (`extra`) and can predict up to the newest row
  (`tail`). Notebook `18_regimes_and_ml.ipynb` (`make nb-18`).
- **Backtest signals `hedging` and `speculative`**, and `flip` / `--flip` to trade any signal with the opposite sign (service,
  command and API). Notebook `17_public_data.ipynb` (`make nb-17`).
- **Student-t GARCH** (`commodities_quant.risk_models`): `garch_fit(dist="t")` fits fat-tailed shocks and their degrees of
  freedom (`GarchFit.dist`, `GarchFit.nu`). `fhs_var` and `rolling_var` accept `dist`. `garch_t_var` is the parametric VaR
  and ES of that model (closed form for one day, simulated beyond), and `rolling_var(method="garch_t")` backtests it.
  `ccc_covariance` gives the next day's covariance of many assets: a GARCH volatility for each and a constant correlation.
  `tail_risk_run`, `tail-risk --dist t` and `POST /v1/risk/tail` take `dist`; with `t`, `all` also gives `garch_t`.
  Notebook 15 has a new section with two figures. On 1,000 returns with a 250-day window and a refit every 21 days,
  `rolling_var("fhs")` takes about 1 s with `dist="t"`, about twice the time of `dist="normal"`.
- `special.student_t_pdf`, `student_t_sf` and `student_t_ppf` (no SciPy needed).
- **Configuration guide** (`configuration.md`): every table and key of `config.toml`, with its default, valid values,
  meaning, recipes and error messages. A test compares it with the package.
- **`price-option` command**: price and Greeks of one option on a future, or its implied vol when `--price` is given instead
  of `--vol`. Models: `black76`, `bachelier` (European), `baw`, `bjs`, `tree` (American); `--style american` alone picks
  `baw`. Defaults in `[parameters.price_option]`. In Python: `price_option`, `option_vol`, `resolve_model`.
- **Bjerksund-Stensland 2002** (`bjs_price`): a lower bound of the American price, so it may underprice. Against a tree the
  shortfall within 20 % of the money is at most 0.16 % of the strike up to half a year, 0.21 % up to one year and 0.73 %
  up to three; deep in the money, before the exercise trigger, it reaches about 3.2 % of the price (5.1 % of the strike)
  at a vol of 60 % and three years. `baw` errs less on average up to about two years, `bjs` is usually closer at three.
- **Greeks and implied vol of the American models** (`american_greeks`, `american_implied_vol`), by central differences and
  a bracketed root search.
- **SABR smiles** (Hagan 2002): `sabr_vol` (lognormal), `sabr_normal_vol` (beta 0, prices at or below zero), `sabr_fit`
  with `beta` chosen by the caller, `sabr_density`. A fit that allows a butterfly arbitrage, inside or beyond the quoted
  strikes, says so and lists the strikes; so does a search that stops before it settles.
- `norm_cdf2`, the bivariate normal distribution function, in `commodities_quant.special` (absolute error below 1e-11;
  small probabilities keep their relative accuracy).
- Notebook 14 has a section on the two American formulas and the SABR smile (three figures).

### Changed

- `exogenous.cot_signal` counts weeks, not reports: with two reports a week the window keeps its length. Weekly histories
  give the same numbers as before. A `release_date` column now decides when a report counts.
- **`garch_fit` searches `alpha` up to 0.95 and `beta` down to 0, and some existing results change.** The search used to
  start on `alpha` 0.005 to 0.35 and `beta` 0.40 to 0.995 and could not pass `alpha` 0.41 or `beta` 0.30.
  - A fit whose `alpha` was below 0.35 and `beta` above 0.40 is identical.
  - Any other fit is replaced when the wider search finds a higher likelihood. These are very reactive series, series
    with almost no volatility clusters, and now and then an ordinary clustered series on which the old search got stuck
    at `beta` 0.30 (for example 0.30 / 0.30 becomes 0.11 / 0.84).
  - `fhs_var`, `rolling_var("fhs")` and `tail-risk` follow, and the change can be large: up to about 27 % of the VaR in
    either direction on simulated series. In 10,000 rolling VaR days of 8 persistent series (250-day window), 6 % of the
    days changed and 0.4 % moved by more than 5 %.
- **`POST /v1/options/price`** takes the models `bjs` and `tree` (`steps`), and `style` = `european` or `american`. A model
  that does not price the style is refused (422). `baw` now returns Greeks when asked (it used to refuse them). The answer
  also names the `model` and `style` used. With Greeks the American formulas take at most 12,500 elements a request
  (100,000 without). Requests without the new fields give the same prices.

### Fixed

- **`coint` and `risk` with a negative `seed`** ended with a Python error; they now say what is wrong.
- **`backtest` with both `limit_pct` and `max_gross`**: the gross limit was applied before the limit lock, so an asset that
  could not be sold pushed the book over the limit. The open assets now make room for it
  (`execution.executable_positions`). Results change only when both options are given.
- **Slippage (`slip_sigma`) in the first rows**: nothing was charged until the 60-row volatility existed. It now uses the
  rows seen so far, from the 20th on, and the last estimate after a data gap. Costs rise a little on those rows.

## [1.1.2]

### Added

- **SDK quick start** (`sdk_quick_start.md`): every service with its context, the math (LaTeX), runnable code on the seed
  data and 23 figures from the notebooks in `docs/img/` (`scripts/export_doc_figures.py` renders them with a headless
  Chrome or Edge). `tests/test_sdk_quick_start.py` runs its code blocks in order and checks its images and the README
  links. README: a "What's new" section, every notebook linked in order, the install lines' quotes fixed; `llms.txt`,
  `llms-full.txt`, `AGENTS.md` and `docs/README.md` brought up to date.
- **Point-in-time revisions and a survivorship-aware universe** (`commodities_quant.vintages`, `commodities_quant.universe`):
  a vintage table read as it was known on each day (`as_of`, `pit_series`, `lookahead_gap`, `revision_stats`); a universe
  of listing spells with a membership grid, a position mask and a survivorship-bias measure. `services.vintage_run`,
  `services.universe_run`, the `vintages` and `universe` commands. Notebook `16_infrastructure.ipynb` (`make nb-16`),
  six figures. Paid providers and the paper/live order layer stay out.
- **Tail-risk models** (`commodities_quant.risk_models`): Gaussian GARCH(1,1) and filtered historical simulation;
  peaks-over-threshold extreme value VaR and ES; Kupiec and Christoffersen VaR backtests with a point-in-time rolling
  VaR (historical, normal, EWMA, filtered); stress by hypothetical shock or historical window of the caller's own
  returns; Euler risk contributions and factor attribution. `services.tail_risk_run`, the `tail-risk` command and
  `POST /v1/risk/tail`. Notebook `15_risk_models.ipynb` (`make nb-15`), six figures.
- **Option models** (`commodities_quant.option_models`): Bachelier price, Greeks and implied vol (negative prices
  allowed); American options on futures (`baw_price`, `american_tree`); SVI slice fits with butterfly and calendar
  arbitrage checks and a skew measure; delta-hedged P&L attribution (gamma, theta, vega, residual); a point-in-time
  `iv_minus_rv` signal and the forward `variance_risk_premium` yardstick. `POST /v1/options/price` takes
  `model` (`black76`, `bachelier`, `baw`). Notebook `14_option_models.ipynb` (`make nb-14`), six figures.
- **Execution realism** (`commodities_quant.execution`): a cost per unit traded that follows volume (square-root
  multiplier, bounded) with slippage against the settlement, limit-move locks (`limit_locked`, `lock_positions`) and
  currency conversion (`fx_adjust`). `backtest` takes a date x asset cost frame, `roll_days` (roll trades spread over
  several rows, causal) and `roll_cost`. `backtest_run`, the `backtest` command and `POST /v1/backtest` accept
  `roll_days`, `roll_cost`, `limit_pct` and `slip_sigma`; defaults leave results bit-identical. Notebook
  `13_execution.ipynb` (`make nb-13`), six figures.
- **GPU default of the validation bootstrap**: with `device=None`, `bootstrap_ci` uses the GPU from 10 million resampled
  values (rows x replicates) up, where the 2026-12-24 benchmark shows that it repays its start-up; `reality_check` and
  `pbo` stay on the CPU. The devices agree to rounding (1e-8).
- **Portfolio construction** (`commodities_quant.portfolio`): Ledoit-Wolf covariance and a point-in-time rolling
  covariance, inverse-volatility, risk-parity (equal risk contribution) and hierarchical-risk-parity weights,
  `portfolio_positions` (sizes the whole book to a volatility target from the shrunk covariance, so correlated books
  no longer over- or undershoot), no-trade bands, position / gross / margin limits, and square-root market-impact
  drag with a capacity curve. `backtest_run`, the `backtest` command and `POST /v1/backtest` accept `sizing`,
  `cov_window`, `buffer` and `max_gross`; the defaults leave existing results unchanged. Notebook
  `12_portfolio.ipynb` (`make nb-12`), seven figures.
- **Commodity-specific signals**: curve factors (slope, curvature, whole-curve carry) and basis-momentum, skewness and
  idiosyncratic-volatility factors, a Carver-style trend ensemble (EWMAC speeds, expanding forecast scalars, forecast
  diversification multiplier), a Gaussian HMM (EM in NumPy, forward-filtered) and a CUSUM detector (`regime`), a ridge
  signal with purged walk-forward (`ml`), and COT / fundamentals / weather loaders and signals aligned as of their
  release date (`exogenous`; nothing is downloaded). `backtest_run`, the `backtest` command and `POST /v1/backtest`
  accept `skewness`, `idio_vol` and `trend`. Notebook `11_commodity_signals.ipynb` (`make nb-11`), eleven figures.
- **Validation of backtests** (`commodities_quant.validation`): probabilistic and deflated Sharpe ratio, minimum track
  record, Bonferroni / Holm / BH / BHY adjusted p-values and the Harvey-Liu-Zhu haircut and hurdle, White's Reality
  Check and Hansen's SPA on a stationary bootstrap, bootstrap intervals of Sharpe and max drawdown, the probability of
  backtest overfitting (CSCV), purged / embargoed K-fold and walk-forward splits, and `validate_trials` with a
  `robust` / `overfit` / `inconclusive` verdict. Also `sweep.sweep_returns` (the net returns of every sweep
  combination), `services.validate_run`, the `validate` command and `POST /v1/validate`. The bootstrap is identical on
  every device, chunk size and worker.
- **Validation notebook**: `notebooks/10_validation.ipynb` (`make nb-10`), eleven plotly figures: the same momentum
  grid on a random walk and on a trending market, deflated Sharpe against the number of trials, adjusted p-values and
  the haircut, SPA, PBO, bootstrap intervals, purged K-fold and walk-forward timelines, and the shipped seed data.
- **Notebook gallery**: `notebooks/09_gallery.ipynb`, fourteen finished plotly figures (term structures, soybean roll
  yield, seasonal paths, momentum equity / drawdown / sweep, lead-lag matrix, a Kalman hedge, volatility surface, VaR
  and a bootstrap fan, deseasonalization, curve PCA), each a small analysis on seed or seeded synthetic data.

### Changed

- Version 1.1.2.
- **Python 3.12 is the minimum** (it was 3.10). CI runs 3.12 and 3.13, `.python-version` pins the development environment
  to 3.12, and the `tomli` backport is gone. The lock file keeps one version of each library, so CI no longer covers
  pandas 2.x or NumPy below 2.5, which the dependency ranges still allow.
- A plain `uv sync` installs the `notebooks` group too: the tests run a notebook's cells.

### Fixed

- Universe and vintage tables: with pandas 2, a date beyond 2262 (a `9999-12-31` "still listed" sentinel) dropped its row;
  it is now clipped, as with pandas 3.
- `COMMODITIES_QUANT_DEVICE` (`cpu` or `gpu`) now decides in every routine called without `device`. Sweeps, option
  pricing, Monte Carlo and deseasonalization used the GPU even with `cpu` set.
- `device` in `config.toml` now decides in the services, the CLI and the HTTP API when a call names no device; it was only
  shown by `/v1/health`. `Settings.device_for` applies the rule.
- The `cli` extra needs typer 0.15.4 or later: the commands failed with typer 0.12, and `--help` with 0.13.0 and 0.15.0.
  CI now also runs the tests on the lowest dependency versions `pyproject.toml` allows.

## [0.1.0]

First public release.

### Added

- **Data layer**: instrument metadata (`instruments.toml` plus `config.toml`), free providers (Yahoo; B3 for the
  Brazilian contracts), stored curve histories in Parquet, constant-position backfill.
- **Curves and rolls**: continuous series with roll-adjusted returns at any roll-cycle depth, annualised roll yield.
- **Spreads and seasonality**: configurable multi-leg spreads (crush, calendar, location) with unit conversion, and
  across-year seasonal profiles.
- **Signals and backtests**: momentum, carry, value and seasonal signals, volatility targeting, a cost-aware backtest,
  performance statistics and a momentum parameter sweep (batched on the GPU when it pays).
- **Options and risk**: Black-76 prices and Greeks, vectorised implied volatility, a volatility surface with
  calendar and butterfly checks, and historical, parametric and Monte Carlo VaR / ES of futures-and-options books.
- **Relationships between series**: lead-lag (prewhitened cross-correlation with a Šidák p-value that holds under
  shared volatility clustering, a lead-lag matrix, Hayashi-Yoshida across calendars, heteroskedasticity-robust Granger), unit-root tests with a confirmatory verdict, and cointegration
  (Johansen with wild-bootstrap p-values, DOLS / FM-OLS / CCR hedge ratios, Phillips-Ouliaris, a Kalman hedge);
  `commodities-quant leadlag / coint / unitroot` and the matching API routes. The `stats` extra adds `arch`.
- **Deseasonalization**: seasonal adjustment of single series (harmonic regression in calendar time with BIC and an
  expanding version without look-ahead, MSTL, unobserved components, seasonality tests with a verdict) and of whole
  futures curves (a seasonal premium per delivery month from every contract with Driscoll-Kraay standard errors, an
  expanding version, the Sørensen two-factor model, constant-maturity PCA); `commodities-quant deseason /
  curve-season`, `POST /v1/deseasonalize` and `POST /v1/curve-seasonality`.
- **Interfaces**: the `commodities-quant` command line (extra `cli`), a local HTTP API on `127.0.0.1` (extra `api`,
  `commodities-quant serve`), and `commodities_quant.services`, the orchestration both share.
- GPU execution through CuPy (extra `gpu`) wherever a benchmark shows it pays; results do not depend on the device.

[1.2.0]: https://github.com/fortalbrz/commodities_quant/releases/tag/v1.2.0
[1.1.2]: https://github.com/fortalbrz/commodities_quant/releases/tag/v1.1.2
[0.1.0]: https://github.com/fortalbrz/commodities_quant/releases/tag/v0.1.0

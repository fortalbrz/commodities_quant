# commodities-quant

![logo](docs/img/logo.jpeg)

**Commodity futures research toolkit: curves and rolls, spreads, seasonality, signals, backtests, options and risk.**

> Machine-readable docs for LLMs and agents: [`llms.txt`](llms.txt), [`llms-full.txt`](llms-full.txt),
> [`AGENTS.md`](AGENTS.md).

**New here? Read the [SDK quick start](sdk_quick_start.md)**: every service with its context, the math behind it,
runnable code and figures. Every setting is in the [configuration guide](configuration.md). What changed lately is in
[What's new](#whats-new).

*Status*: **alpha, 1.2.0**  ([changelog](CHANGELOG.md), [roadmap](docs/roadmap.md)). 

- Futures curves for any listed product from free sources (Yahoo, B3), 
- A generic constant-position backfill, roll schedules, tradable continuous
series, roll yield, spreads with unit conversion (crush, crack, FOB premium, calendar), 
- Seasonal profiles, mean-reversion statistics, 
- Carry / momentum / value / seasonal signals, 
- Point-in-time backtest with roll costs, 
- Performance statistics, 
- GPU-batched parameter sweeps, 
- Black-76 options with implied vols and surfaces, 
- VaR / ES of futures-and-options books, 
- Lead-lag, unit-root and cointegration statistics (Johansen with bootstrap p-values, efficient hedge ratios), 
- Seasonalization of series and of whole futures curves (a premium per delivery month),
- Strategy validation (deflated Sharpe, Reality Check / SPA, PBO, bootstrap intervals, purged splits),
- Commodity signals (curve factors, basis-momentum, Carver trend, HMM / CUSUM regimes, ridge, COT / fundamentals / weather),
- Portfolio construction (Ledoit-Wolf, risk parity, HRP, a book-level volatility target, no-trade bands, limits, capacity),
- Execution realism (liquidity-aware costs, roll spreading, limit-locked days, BRL / USD),
- Option models (Bachelier, American options, SVI and SABR smiles, delta-hedged P&L, variance risk premium),
- Tail risk (normal and Student-t GARCH, filtered simulation, generalised Pareto tails, VaR backtests, stress, risk contributions),
- Data infrastructure (point-in-time vintages of revised data, a survivorship-aware universe),
- CLI and a local HTTP API. 

![SB futures curve at several base dates](docs/img/zs-futures-curve-at-several-base-dates.png)

<div align="center">

![SB futures term structure](docs/img/zs-term-structure-surface-stored-history.png)

</div>

![walkthrough](docs/img/walkthrough_diagram.jpeg)

Walkthroughs (all run offline on the shipped seed data; `make nb-NN` rebuilds one, `make notebooks` all):
 - [01 - data layer](notebooks/01_data_layer.ipynb): instruments as metadata, free providers, Parquet storage, curves and the constant-position backfill
 - [02 - rolls and carry](notebooks/02_rolls_and_carry.ipynb): when to roll, the held contract, tradable continuous series and the roll yield
 - [03 - spreads_and_seasonality](notebooks/03_spreads_and_seasonality.ipynb): units, spreads as metadata (crush, crack, FOB premium, calendar), seasonality without look-ahead and mean-reversion tests
 - [04 - signals_and_backtest](notebooks/04_signals_and_backtest.ipynb): carry / momentum / value / seasonal signals, positions, the point-in-time backtest with roll costs and GPU-batched sweeps
 - [05 - options_and_risk](notebooks/05_options_and_risk.ipynb): Black-76 prices, Greeks and implied vols, vol surfaces with arbitrage checks, VaR / ES of a futures-and-options book
 - [06 - http_api](notebooks/06_http_api.ipynb): the local HTTP API (`serve`, `create_app`): every route calls the same service as the command line
 - [07 - relationships](notebooks/07_relationships.ipynb): lead-lag and Granger, unit roots, cointegration (Johansen, hedge ratios)
 - [08 - deseasonalization](notebooks/08_deseasonalization.ipynb): a seasonal of a series in calendar time and a premium per delivery month across the whole curve
 - [09 - gallery](notebooks/09_gallery.ipynb): sample charts (curves, carry, seasonality, backtests, lead-lag, volatility surfaces, VaR, deseasonalization)
 - [10 - validation](notebooks/10_validation.ipynb): is the best backtest more than luck? deflated Sharpe, multiple-testing, Reality Check / SPA, PBO, bootstrap intervals, purged splits (`make nb-10`)
 - [11 - commodity signals](notebooks/11_commodity_signals.ipynb): curve factors and basis-momentum, skewness / idiosyncratic volatility, a Carver trend ensemble, HMM and CUSUM regimes, a ridge signal with purged walk-forward, COT / fundamentals / weather with the release-date rule (`make nb-11`)
 - [12 - portfolio](notebooks/12_portfolio.ipynb): Ledoit-Wolf covariance, equal / inverse-vol / risk-parity / HRP weights, a book that holds its volatility target, no-trade bands, gross and margin limits, capacity under square-root impact (`make nb-12`)
 - [13 - execution](notebooks/13_execution.ipynb): costs that follow liquidity, flat against liquidity-aware by signal speed, spreading the roll, limit-locked days, BRL against USD (`make nb-13`)
 - [14 - option models](notebooks/14_option_models.ipynb): Bachelier for negative prices, American puts (Barone-Adesi-Whaley against a tree), SVI smiles with butterfly and calendar checks, delta-hedged P&L attribution, the variance risk premium, a second American formula (Bjerksund-Stensland) with its shortfall below a tree, and a SABR smile with its failing wings (`make nb-14`)
 - [15 - risk models](notebooks/15_risk_models.ipynb): a VaR that follows the volatility (GARCH filtered simulation), Kupiec and Christoffersen backtests, the generalised Pareto tail, stress windows and shocks, risk contributions and factor attribution, Student-t shocks and a next-day covariance (`make nb-15`)
 - [16 - data infrastructure](notebooks/16_infrastructure.ipynb): revised fundamentals read point in time (vintages, look-ahead gap, revision bias) and a survivorship-aware universe (who was tradable when, what survivors-only hides) (`make nb-16`)
 - [17 - public data](notebooks/17_public_data.ipynb): CFTC positioning with its real release dates, what a government shutdown does to the signal, both signs in the backtest, rain in the Brazilian soybean belt, El Nino when it was known, oil and gas stocks against the season (`make nb-17`)
 - [18 - regimes and machine learning](notebooks/18_regimes_and_ml.ipynb): the hidden Markov model, the CUSUM and the walk-forward ridge through the services, in and out of sample (`make nb-18`)
 - [19 - paper account](notebooks/19_paper.ipynb): the account next to its backtest, what the fills and costs take, the limits and what the drawdown stop does not do (`make nb-19`)

 
## What's new

### In 1.2.0

- **Free public data, point in time**: CFTC positioning, weather and El Nino, EIA stocks (free key), each used only from
  the day it was known ([notebook 17](notebooks/17_public_data.ipynb)).
- **Paid settlements from Databento**, with the price asked first and a limit per download. Not yet run with a real key;
  the same holds for EIA.
- **Regimes and machine learning** on stored data, in and out of sample
  ([notebook 18](notebooks/18_regimes_and_ml.ipynb)).
- **Paper accounts** that follow a backtest signal with whole contracts, costs and limits
  ([notebook 19](notebooks/19_paper.ipynb)).
- **Student-t GARCH**, Bjerksund-Stensland, SABR and the `price-option` command.
- **Every parameter in `config.toml`**, explained in the [configuration guide](configuration.md).

Some GARCH results change, and so do backtests that use `limit_pct` with `max_gross`, or `slip_sigma`: see the
[changelog](CHANGELOG.md).

### Since the first release

Seven feature sets were added after the first release. Each is a library module (arrays in, arrays out, no I/O), a
notebook with figures, and, where it fits, a service shared by the CLI and the HTTP API. The
[SDK quick start](sdk_quick_start.md) has a section with the theory and runnable code for each.

### Validation: is the best backtest more than luck? ([notebook 10](notebooks/10_validation.ipynb))

`commodities_quant.validation`, `services.validate_run`, `commodities-quant validate`, `POST /v1/validate`. The best of
a grid of backtests is mostly selection luck. The module computes the probabilistic and **deflated Sharpe ratio**
(the Sharpe the best of N tries reaches on noise), White's **Reality Check** and Hansen's **SPA**, the **probability of
backtest overfitting** (PBO), stationary **bootstrap** intervals and **purged k-fold / walk-forward** splits, and returns
a verdict (`robust`, `overfit`, `inconclusive`). The best of 58 momentum combinations on pure noise reaches Sharpe 0.57.

![The best of 58 combinations on noise and with a real trend](docs/img/validation_noise_vs_trend.png)

### Commodity signals, regimes, ML and exogenous data ([notebook 11](notebooks/11_commodity_signals.ipynb))

`signals` (curve slope / curvature / whole-curve carry, basis-momentum, skewness, idiosyncratic volatility, a Carver
EWMAC **trend ensemble**), `regime` (a forward-filtered Gaussian **HMM** and **CUSUM**, no look-ahead), `ml` (a purged
walk-forward **ridge** signal scored by its out-of-sample information coefficient) and `exogenous` (CFTC **COT**
positioning, stocks-to-use, report surprises, degree days, ENSO; every number is usable from its **release date**, not
the date it describes). `skewness`, `idio_vol` and `trend` are also `backtest` signals. The COT is downloaded for you:
`fetch-data cot`, then `backtest hedging` or `backtest speculative` ([notebook 17](notebooks/17_public_data.ipynb)).

![Three curve factors per root](docs/img/signals_curve_factors.png)

### Portfolio construction ([notebook 12](notebooks/12_portfolio.ipynb))

`portfolio`: **Ledoit-Wolf** shrinkage, inverse-vol, **risk parity** and **hierarchical risk parity** weights, a
**book-level volatility target** that follows the correlations, **no-trade bands**, gross and margin limits, and
**capacity** under square-root market impact. `backtest_run(sizing="risk_parity" | "hrp", buffer=, max_gross=)`, with the same options on the `backtest` command and
route.

![Risk parity and HRP](docs/img/portfolio_risk_parity_hrp.png)

### Execution realism ([notebook 13](notebooks/13_execution.ipynb))

`execution`: a **cost that follows liquidity** (volume-scaled, plus slippage in volatility units), **roll spreading**
over several days, **limit-locked** days (no fill at the limit), and **BRL / USD** conversion for the B3 contracts.
`backtest_run(roll_days=, limit_pct=, slip_sigma=)`. With no extra input nothing changes.

![Spreading the roll](docs/img/execution_roll_spreading.png)

### Option models ([notebook 14](notebooks/14_option_models.ipynb))

`option_models`: **Bachelier** (prices below zero), **American** options (Barone-Adesi-Whaley, Bjerksund-Stensland 2002 and
a tree) with Greeks and implied vols, arbitrage-aware **SVI** and **SABR** smiles, **delta-hedged P&L** attribution and the
**variance risk premium**. `commodities-quant price-option` and `POST /v1/options/price` take `model` = `black76`,
`bachelier`, `baw`, `bjs` or `tree`, or just `style` = `european` or `american`. Bjerksund-Stensland is a lower bound: it may
underprice, never overprice.

![SVI smiles](docs/img/options_svi_smiles.png)

### Tail risk ([notebook 15](notebooks/15_risk_models.ipynb))

`risk_models`, `services.tail_risk_run`, `commodities-quant tail-risk`, `POST /v1/risk/tail`: **GARCH(1,1)** with
**filtered historical simulation**, **peaks-over-threshold EVT** (generalised Pareto), rolling **VaR backtests** (Kupiec,
Christoffersen), **stress** by window and by shock, and Euler **risk contributions**. `--dist t` fits **Student-t shocks**
and adds their parametric VaR (`garch_t_var`); `ccc_covariance` gives the next day's covariance of several markets. `risk_run` (historical, normal and
Monte Carlo VaR of futures and options books) stays as it was.

![A VaR that follows the volatility](docs/img/risk_filtered_var.png)

### Data infrastructure ([notebook 16](notebooks/16_infrastructure.ipynb))

`vintages`, `universe`, `services.vintage_run` / `universe_run`, `commodities-quant vintages` / `universe`. A figure
that is revised after release is read **point in time** (what was known on each day, the look-ahead gap, the revision
bias); a **survivorship-aware universe** says which roots were tradable when and what a survivors-only backtest hides.
Both read files you bring: nothing is downloaded.

![Survivorship bias](docs/img/infra_survivorship_bias.png)

Not in the package by design: real orders and a broker connection. See
[future features](docs/future_features.md) for what is still open.

## Gallery




Four of the fourteen figures of [gallery](notebooks/09_gallery.ipynb). Each is a small analysis built from
public SDK calls; the notebook runs offline (`make nb-09`) and every figure says in its title whether it uses the
shipped seed data or a seeded synthetic series with a planted answer, so the result can be checked against the truth.

**Seasonality of a spread.** A soybean-crush-like margin year by year (`seasonal_paths`): each grey line is one year
rebased to 1 January, the band is the middle half of the years, the blue line the median path and the orange line the
latest year. The median climbs from a January low to a peak in mid-August and gives most of it back by December, and
the latest year follows that shape but wanders from it: a seasonal is a tendency, not a promise.

![Crush margin by day of year: 14 earlier years, their median path and the latest year](docs/img/crush_margin.png)

**Who moves first.** `lead_lag_matrix` reads "row leads column by k sessions" and keeps only pairs whose Šidák p-value
is below 1 %. The planted links all appear with the right sign and lag (crude leads heating oil and gasoline by 1
session and soybean oil by 3, soybeans lead meal and oil by 2) and the two independent series (sugar, natural gas)
stay blank.

![Lead-lag matrix of eight synthetic commodity return series](docs/img/lags.png)

**A seasonal inside a random walk.** `harmonic_seasonal` works in calendar time, so holidays, random gaps and a
missing March do not move the phase. Top: the observed log price. Middle: the fitted seasonal on the planted one.
Bottom: the series with the seasonal removed.

![A seasonal hidden in a random walk, found in calendar time despite holes](docs/img/seanonal.png)

**Volatility and risk.** Top: an implied-volatility surface recovered from Black-76 prices (`implied_vols`,
`vol_surface`) with a planted skewed smile, and the smile of each expiry. Bottom: the one-day P&L of a book short
options, with the 99 % VaR of the historical, parametric and Monte Carlo methods and the historical expected
shortfall (the worst day lost 31,516 USD), and a 20-day bootstrap fan of cumulative
P&L.

![Implied-volatility surface and smiles, and the VaR and bootstrap fan of a short-option book](docs/img/vold_and_risk.png)

## Contents

1. [What's new](#whats-new)
2. [Why](#why)
3. [Install](#install)
4. [Quick start](#quick-start) and the [SDK quick start](sdk_quick_start.md)
5. [HTTP API](#http-api)

## Why

* **Futures mechanics you can trust.** Explicit roll schedules, contract units and multipliers, and no-look-ahead tests
  stop the silent errors that inflate commodity backtests.
* **One library from curve to risk.** Term structure, spreads, seasonality, signals, backtests, options and VaR share
  one data model, so results compose without glue code.
* **Uses your GPU when you have one.** Heavy array work runs on CuPy on an NVIDIA GPU and fall back to NumPy without code
  changes; both paths are tested against each other.

## Install

```bash
pip install "commodities-quant[all]"   # core + CLI + stats + HTTP API
pip install "commodities-quant[gpu]"   # + CuPy (CUDA 13, driver >= 580)
```


```bash
uv add "commodities-quant[all]"   # core + CLI + stats + HTTP API
uv add "commodities-quant[gpu]"   # + CuPy (CUDA 13, driver >= 580)
```

## Quick start

The samples below are the short version. The [SDK quick start](sdk_quick_start.md) walks through every service with
context, theory, runnable code and figures.

Products are metadata: corn, wheat, soybeans, soybean meal and oil, coffee, sugar, WTI, RBOB gasoline, NY Harbor
ULSD, natural gas and gold ship built in, and any other root is a table in `config.toml` (see [development guide](docs/development.md#adding-an-instrument)).

```bash
commodities-quant instruments                 # the configured products
commodities-quant fetch KC                    # fetch coffee curves (Yahoo) into data/curves/kc_curve_history.parquet
commodities-quant show KC                     # the latest curve, with its unit
commodities-quant backfill ZS --n-positions 18  # constant positions SB01..SB18 into data/backfill/
commodities-quant continuous ZS               # front continuous series (held contract, its return) into data/continuous/
commodities-quant carry ZS                    # annualised roll yield front vs second into data/carry/
commodities-quant spreads                     # crush, crack321, fob_premium and any config.toml spread
commodities-quant spread crush --depth 2      # package, value (US$/bu), tradable pnl into data/spreads/
commodities-quant seasonal crush --by month   # seasonal profile of a spread's pnl (or of a root's log returns)
commodities-quant backtest momentum ZS ZC crush --lookback 252 --skip 21   # vol-targeted book into data/backtests/
commodities-quant sweep momentum ZS ZC CL --lookbacks 63,126,252 --skips 0,21   # every combination, GPU-batched
commodities-quant validate momentum ZS ZC CL --lookbacks 63,126,252 --skips 0,21   # is the best cell more than luck? DSR, PBO, SPA
commodities-quant backtest trend ZS ZM CL --sizing risk_parity --buffer 0.2 --max-gross 3   # book-level sizing, no-trade band, gross cap
commodities-quant backtest trend ZS ZM CL     # also: skewness, idio_vol (Carver EWMAC ensemble for trend)
commodities-quant fetch-data cot              # CFTC positioning since 2006, kept point in time (free, no key)
commodities-quant fetch-data weather          # daily temperature and rain of the crop and heating regions (NASA POWER; also: enso)
commodities-quant weather br_soy              # rain, degree days and their anomaly against the ten years before
commodities-quant paper init beans momentum ZS --lookback 126 --start 2025-01-02  # a paper account: whole contracts, limits, costs
commodities-quant paper run beans             # add the new stored days; then `paper orders beans`, `paper status beans`
commodities-quant parameters backtest         # parameters in force; change them in config.toml, [parameters.backtest]
commodities-quant keys                        # which API keys are set, and where to get them
commodities-quant fetch ZS --provider databento --start 2010-06-07 --dry-run  # price of the PAID settlement history
commodities-quant --source databento backtest carry ZS  # the same commands on the paid store
commodities-quant fetch-data eia              # weekly US oil and gas stocks (free key in EIA_API_KEY)
commodities-quant inventories                 # stocks against the same week in the five years before
commodities-quant regime ZS                   # calm and stressed states (HMM) and mean shifts (CUSUM)
commodities-quant ml ZS ZC --feature hedging  # walk-forward ridge prediction, scored out of sample; also `backtest ml`
commodities-quant backtest hedging ZS ZC CL   # also: speculative, inventory (CL RB HO NG); --flip trades the opposite sign
commodities-quant iv chain.csv --model baw    # implied vols of American quotes; without --model: European (Black-76)
commodities-quant price-option --forward 1400 --strike 1450 --years 0.5 --rate 0.04 --vol 0.2 --put --model bjs  # price, Greeks
commodities-quant price-option --forward 1400 --strike 1450 --years 0.5 --rate 0.04 --price 105 --put --style american  # implied vol
commodities-quant risk book.csv --level 0.99  # VaR and ES of futures and options: historical, parametric, Monte Carlo
commodities-quant vintages stocks.csv --as-of 2020-03-20  # a revised series as it was known that day; revision bias
commodities-quant universe universe.csv --roots ZS --roots ZM  # who was tradable when; survivorship bias on stored roots
commodities-quant tail-risk ZS ZM --weights ZS=0.6,ZM=0.4  # historical, normal, filtered simulation, extreme value; backtest
commodities-quant tail-risk ZS --dist t                    # GARCH with Student-t shocks, plus its parametric VaR
commodities-quant leadlag ZS ZM               # who leads: prewhitened cross-correlation, Hayashi-Yoshida, Granger
commodities-quant coint ZS ZM ZL              # Johansen (bootstrap p-values), hedge ratio, spread half-life
commodities-quant unitroot ZS --on returns    # ADF, DF-GLS, PP, KPSS, Zivot-Andrews and a verdict
commodities-quant deseason ZS --method harmonic   # seasonal by calendar month and seasonality tests
commodities-quant curve-season ZS             # seasonal premium by delivery month from every contract of the curve
```

On a terminal the command line prints coloured messages and boxed tables, groups `--help` into panels and shows a
spinner on long work. Piped or redirected, the output is plain text (Markdown tables, no colour, nothing wrapped or
cut), with the same messages and exit codes; `NO_COLOR` turns colour off on a terminal too.

```python
import datetime as dt

from commodities_quant.backfill import backfill_history, to_wide
from commodities_quant.config import load_settings
from commodities_quant.fetch import fetch_history
from commodities_quant.storage import load_history

settings = load_settings()  # ./config.toml if present, else defaults (see configuration.md)
zs = settings.spec("ZS")
history = load_history(settings.history_path("ZS"))
wide = to_wide(backfill_history(history, zs, n_positions=18))  # base_date x SB01..SB18

result = fetch_history(settings.spec("CL"), dt.date(2026, 12, 1), dt.date(2026, 12, 7), settings)
print(result.history.tail(), result.errors)
```

Rolls, continuous series and carry work on any root:

```python
from commodities_quant.carry import roll_yield
from commodities_quant.continuous import continuous_series
from commodities_quant.rolls import held_contract

print(held_contract(zs, dt.date(2027, 6, 24)))  # ZSQ27: ZSN27 is left at that close (before first notice)
front = continuous_series(history, zs)  # contract, price, ret (tradable), rolled, adjusted levels (charts)
carry = roll_yield(history, zs)  # ln(F1/F2) * 365.25 / days, positive in backwardation
```

Spreads are metadata too (`spreads.toml`, `config.toml [spreads]`): legs with signed quantities and units, converted
into the spread's unit; the first leg drives the rolls.

```python
from commodities_quant.seasonality import seasonal_profile
from commodities_quant.spreads import load_spreads, spread_series
from commodities_quant.stats import half_life

crush = load_spreads()["crush"]  # -1 bu ZS + 44 lb ZM + 11 lb ZL, in US$/bu
series = spread_series({"ZS": zs_hist, "ZM": zm_hist, "ZL": zl_hist}, crush)  # value, pnl, booked package
profile = seasonal_profile(series.set_index("base_date")["pnl"], by="month")  # per-year sums across years
print(half_life(series["value"]))  # rows; vectorised over columns, on the GPU when usable
```

Signals become positions and a point-in-time backtest: a position decided at the close of `t` earns `t+1`, and a roll
trades the whole position twice.

```python
from commodities_quant.backtest import backtest
from commodities_quant.panel import asset_panel
from commodities_quant.performance import performance
from commodities_quant.signals import momentum, ts_sign, vol_target
from commodities_quant.sweep import momentum_sweep

panel = asset_panel({"ZS": front_zs, "ZC": front_zc, "crush": series})  # continuous series and spreads
pos = vol_target(ts_sign(momentum(panel, 252, 21)), panel, target=0.10)  # 10 % a year per asset, split by count
result = backtest(pos, panel, costs={"ZS": 2e-4, "ZC": 2e-4, "crush": 0.005})  # cost per unit traded
print(performance(result))  # Sharpe, drawdown, turnover, cost drag, from the first held day
table = momentum_sweep(panel, lookbacks=(63, 126, 252), skips=(0, 21), vol_windows=(20, 60))  # GPU when it pays

# is the best cell of the grid more than selection luck? (deflated Sharpe, PBO, Hansen SPA, adjusted p-values, bootstrap CI)
from commodities_quant.sweep import sweep_returns
from commodities_quant.validation import validate_trials

report = validate_trials(sweep_returns(panel, lookbacks=(63, 126, 252), skips=(0, 21), vol_windows=(20, 60)))
print(report.verdict, report.dsr.dsr, report.pbo.pbo, report.spa.p_consistent)  # robust | overfit | inconclusive

# commodity factors, regimes, an ML signal and exogenous data, all point in time
from commodities_quant.signals import basis_momentum, curve_factors, trend_ensemble
from commodities_quant.regime import hmm_filter
from commodities_quant.ml import ridge_signal

forecast = trend_ensemble(panel).forecast  # four EWMAC speeds, capped at +-20, scaled by the diversification multiplier
prob = hmm_filter(panel.pnl["ZS"], fit_rows=756).prob  # P(calm / stressed) from data up to each row
print(ridge_signal(panel).ic)  # out-of-sample information coefficient of a purged walk-forward ridge
```

Options are European Black-76 on futures, vectorised on the GPU for large batches; risk revalues them in full.

```python
from commodities_quant.options import black76_greeks, black76_price, implied_vol, implied_vols, load_option_quotes
from commodities_quant.risk import book, historical_var, monte_carlo_var, parametric_var, risk_returns, var_es
from commodities_quant.surface import vol_surface

print(black76_price(19.0, 19.0, 0.75, 0.28, 0.10))  # 1.7011 (Haug's example)
greeks = black76_greeks(f, k, t, sigma, r, is_call=False)  # delta, gamma, vega, theta, rho; arrays broadcast
vols = implied_vols(load_option_quotes("chain.csv"))  # + T, k = ln(K/F), iv (NaN where the price cannot give one), otm
surface = vol_surface(vols)  # one date and root; surface.vol(k, t), surface.arbitrage()

returns = risk_returns({"ZS": front_zs, "CL": front_cl}, as_of="2026-12-07")  # common-date log returns
positions = book(portfolio, "2026-12-07", units={"ZS": "USc/bu", "CL": "US$/bbl"})  # futures and options, one currency
for method in (historical_var, parametric_var, monte_carlo_var):
    print(method(positions, returns, level=0.99, horizon=1))  # RiskResult: var, es (losses > 0), n_scenarios, note
print(var_es(result, 0.99))  # VaR and ES of a backtest's daily net pnl
```

GPU backend:

```python
import commodities_quant as cq

xp = cq.array_module()  # CuPy if a CUDA GPU is usable, else NumPy
settle = xp.asarray([78.4, 79.1, 80.3, 79.6])
log_returns = xp.diff(xp.log(settle))
print(cq.gpu_available(), cq.to_numpy(log_returns))
```

Force a device with `array_module("cpu")` / `array_module("gpu")` or the `COMMODITIES_QUANT_DEVICE` environment
variable. Command line (extra `cli`): `commodities-quant --help`.

## HTTP API

`commodities-quant serve [--port 8765]` (extra `api`) serves the library on `http://127.0.0.1:8765` only, with
interactive docs at `/docs`. Routes call the same `commodities_quant.services` functions as the command line, so the
numbers are the library's:

```bash
curl http://127.0.0.1:8765/v1/continuous/ZS?start=2026-11-01           # stored data: GET
curl -X POST http://127.0.0.1:8765/v1/options/price \
     -H "content-type: application/json" -d '{"f": 19, "k": 19, "t": 0.75, "sigma": 0.28, "r": 0.1}'   # {"model": "black76", "style": "european", "price": 1.7011...}
```

GET `/v1/health`, `instruments`, `spreads`, `history/{root}`, `curves/{root}`, `continuous/{root}`, `carry/{root}`,
`spreads/{name}/series`, `seasonal/{target}`; POST `/v1/backtest`, `regime`, `ml`, `sweep`, `validate`, `options/price`, `options/iv`,
`options/surface`, `risk`, `risk/tail`, `leadlag`, `cointegration`, `unitroot`, `deseasonalize`, `curve-seasonality`. Frames come back as records with ISO dates and `null` for NaN; errors are
`{"error", "detail"}` with 400 / 404 (stored data absent) / 422 / 501 / 500. In Python, `create_app(settings)` returns
the ASGI app (see [`06_http_api`](notebooks/06_http_api.ipynb)).

## Author


**[Jorge Albuquerque](mailto:quantamentalguy@gmail.com)**, Ph.D. [ [LinkedIn](https://www.linkedin.com/in/jorgealbuquerque) ] [ [X](https://x.com/quantamentalguy) ]

  - GitHub: [fortalbrz/commodities_quant](https://github.com/fortalbrz/commodities_quant)

## License

[`MIT`](LICENSE)

# The configuration file

`config.toml` holds every choice you can make without writing code: where the data lives, which prices are read, the
products, the spreads, the weather regions, and the default of every calculation, cost limits included. This page
describes every table and every key.

**Contents**

1. [In one minute](#1-in-one-minute)
2. [Where the file is and who wins](#2-where-the-file-is-and-who-wins)
3. [TOML in five rules](#3-toml-in-five-rules)
4. [Top-level keys](#4-top-level-keys)
5. [`[providers]`: how free prices are downloaded](#5-providers-how-free-prices-are-downloaded)
6. [`[instruments]`: the products](#6-instruments-the-products)
7. [`[spreads]`: the spreads](#7-spreads-the-spreads)
8. [`[weather]`: the regions](#8-weather-the-regions)
9. [`[parameters]`: every default](#9-parameters-every-default)
10. [Recipes](#10-recipes)
11. [When something is wrong](#11-when-something-is-wrong)
12. [What is not in the file](#12-what-is-not-in-the-file)

## 1. In one minute

The file is optional. Without it the package uses its own values. To change something:

```bash
cp config.example.toml config.toml            # every parameter and examples of the other tables, commented
commodities-quant parameters                  # every parameter in force and where it comes from
commodities-quant parameters backtest         # one section
```

Then uncomment the table line **and** the keys you want:

```toml
[parameters.databento]
max_usd = 2.0              # never spend more than US$ 2 in one download

[parameters.backtest]
target = 0.15              # 15 % annual volatility per asset
```

Keys you leave out keep the package's value. `config.toml` is ignored by git; **never put an API key in it** (see
[section 12](#12-what-is-not-in-the-file)).

## 2. Where the file is and who wins

The first of these that is given is read. Files are not merged with each other. A file named in place 1 or 2 that does not
exist is an error: the next place is not tried.

| Order | Place |
|---|---|
| 1 | `--config FILE` on the command line, or `load_settings("FILE")` in Python |
| 2 | the environment variable `COMMODITIES_QUANT_CONFIG` |
| 3 | `config.toml` in the current directory |
| 4 | nothing: the package's values |

For one value, the more specific place wins:

| Value | From strongest to weakest |
|---|---|
| a parameter | argument of the call or option of the command, `[parameters.<section>]`, the package |
| `data_source` | `--source`, `COMMODITIES_QUANT_SOURCE`, the file, `free` |
| `device` | `--device` or the argument, `COMMODITIES_QUANT_DEVICE`, the file, `auto` |
| `data_dir` | the file, `$COMMODITIES_QUANT_HOME/data`, `./data` |

The same file serves the Python functions, the commands and the HTTP API. The API reads it when it starts: restart
`serve` after a change. A **paper account** copies its parameters and the facts of its
products when it is opened, so later changes do not reach it.

```python
from commodities_quant.config import load_settings

settings = load_settings()  # or load_settings("my_config.toml")
print(settings.source)  # the file that was read, None without one
print(settings.parameters["databento"]["max_usd"])  # the value in force
```

## 3. TOML in five rules

- `# ...` is a comment. A key inside a comment does nothing.
- `[a.b]` opens a table; the keys below belong to it until the next `[...]`. Write each table once.
- Text needs quotes (`"next"`). Numbers do not: `0.10`, `1000`, `1_000_000.0`. Truth values are `true` and `false`.
- Lists: `[21, 63, 126]`. A one-line table: `{ rule = "business_days_before", day = 15, n = 1 }`.
- TOML has no "empty" value. A parameter that can be left unset takes the text `"none"`.

Top-level keys (section 4) must come **before** the first `[table]`.

## 4. Top-level keys

| Key | Default | Values | Meaning |
|---|---|---|---|
| `data_dir` | `"data"` | a folder | Where the data is read and written. A relative path written here starts at the folder of `config.toml`. Without the key the folder is `$COMMODITIES_QUANT_HOME/data`, or `data` in the current folder. |
| `data_source` | `"free"` | `free`, `databento` | Which price store every command uses. It never buys by itself: with `databento`, `fetch ROOT` stops unless you add `--provider databento`. The paid store is `<data_dir>/vendor/databento` and is never mixed with the free one. |
| `device` | `"auto"` | `auto`, `cpu`, `gpu` | Where batched calculations run. `auto` uses the GPU where it was measured to be faster; `gpu` stops with an error when there is none. |

```toml
data_dir = "D:/market-data"      # forward slashes also on Windows
data_source = "free"
device = "auto"
```

What the folder holds:

| Folder | Content |
|---|---|
| `curves/` | daily prices, one file per product: settlements from B3; from Yahoo, closing prices of the 12 nearest contracts |
| `backfill/`, `continuous/`, `carry/`, `backtests/`, `options/` | results written by the commands |
| `exogenous/` | public data: positioning, weather, El Nino, inventories |
| `paper/` | paper accounts |
| `vendor/` | paid prices, and the results and paper accounts made with them; private to you, never committed |

## 5. `[providers]`: how free prices are downloaded

One table per provider, with the options of its class in `commodities_quant.providers`. Most people never change these.

| Table | Key | Default | Meaning |
|---|---|---|---|
| `[providers.yahoo]` | `timeout` | `20.0` | seconds to wait for an answer |
| | `retries` | `3` | attempts per contract |
| | `backoff` | `1.0` | seconds before the second attempt; doubles each time |
| `[providers.b3]` | `timeout` | `60.0` | seconds to wait for an answer |
| | `retries` | `3` | attempts per request; each day needs two requests |
| | `backoff` | `2.0` | seconds before the second attempt; doubles each time |
| | `pause` | `0.3` | seconds between requests, to be polite to B3 |
| `[providers.b3_mirror]` | the keys of `b3` | | soybeans of Chicago rebuilt from their listing at B3 |
| `[providers.csv]` | `path` | required | a CSV with `base_date,contract,maturity,last_price` |

A relative `path` starts at the folder of `config.toml`. A provider is used by the products that name it in
`providers` ([section 6](#6-instruments-the-products)), or by any product with `fetch ROOT --provider NAME`. The paid provider has no table here: its limits are in
[`[parameters.databento]`](#data).

## 6. `[instruments]`: the products

One table per product root. For a product the package ships (`ZS SJC SOY ZC ZW KC SB CL NG ZM ZL GC RB HO`) write only the
keys you want to change. For a new product, the first five are required.

| Key | Required | Meaning |
|---|---|---|
| `exchange` | yes | listing exchange (for information) |
| `calendar` | yes | `us`, `b3` or `weekdays`: which days are sessions |
| `months` | yes | listed delivery months as letters: `F` January, `G`, `H`, `J`, `K`, `M`, `N`, `Q`, `U`, `V`, `X`, `Z` December |
| `expiry` | yes | rule of the last trading day, see below |
| `unit` | yes | price unit `<currency>/<quantity>`: `US$`, `USc` (cents) or `R$`, over `lb kg t st cwt ozt bag gal bbl MMBtu bu` |
| `name` | | title |
| `currency` | | price currency, default `"USD"` |
| `symbols` | | provider to symbol template, with `{root} {month} {yy} {yyyy} {code}` |
| `providers` | | order in which providers are asked; the first wins when two disagree |
| `contract_size` | | size of one contract in the quantity of `unit`; paper accounts need it |
| `roll` | | when positions leave a contract: an expiry rule, or `{ before_expiry = n }` sessions before the last trading day (default 5) |
| `roll_months` | | months held by continuous series and carry, e.g. `"NX"` (default: every listed month) |
| `cftc` | | contract market code of the CFTC positioning report |
| `inventory` | | EIA stocks: `crude`, `cushing`, `gasoline`, `distillate` or `gas` |
| `backfill` | | whether `backfill` applies (default `true`) |
| `position_prefix` | | label of constant positions, e.g. `SB` gives `SB01` (default: the root) |
| `mirror` | | `{ root, factor, tick }`: a listing elsewhere that is converted into this product |

Expiry and roll rules count sessions of `calendar`:

| Rule | Last trading day |
|---|---|
| `{ rule = "business_days_before", day = 15, n = 1 }` | the `n`-th session before day `day` of the month |
| `{ rule = "business_days_before_month_end", n = 0 }` | the last session of the month, then `n` sessions back |
| `{ rule = "day_of_month", day = 16 }` | that day, moved forward to a session |

Each accepts `month_offset`: `-1` counts in the month before delivery. `business_days_before` also accepts `n_if_holiday`,
used when `day` is closed. A new `expiry` replaces the whole rule.

```toml
[instruments.ZS]                 # change one thing of a shipped product
roll_months = "NX"               # hold only July and November

[instruments.ZR]                 # a new product, no code needed
name = "Rough rice"
exchange = "CBOT"
calendar = "us"
months = "FHKNUX"
unit = "US$/cwt"
contract_size = 2000
expiry = { rule = "business_days_before", day = 15, n = 1 }
symbols = { yahoo = "{root}{month}{yy}.CBT" }
providers = ["yahoo"]
roll = { rule = "business_days_before_month_end", n = 4, month_offset = -1 }
cftc = "039601"
```

Check with `commodities-quant instruments`, then `commodities-quant fetch ZR`.

## 7. `[spreads]`: the spreads

One table per spread. Shipped spreads: `commodities-quant spreads`.

| Key | Required | Meaning |
|---|---|---|
| `unit` | yes | unit of the result, e.g. `"US$/bu"`; one currency per spread |
| `legs` | yes | list of legs; the first one decides when the spread rolls |
| `name` | | title |
| `roll_months` | | months of the first leg that are held |

| Key of a leg | Required | Meaning |
|---|---|---|
| `root` | yes | the product |
| `qty` | yes | signed quantity per unit of the result (negative = sold) |
| `unit` | yes | quantity unit of `qty`; must convert to the unit of the leg's price |
| `months` | | delivery months this leg may use; not for the product of the first leg, which uses `roll_months` and `offset` |
| `offset` | | for a second leg on the same product: how many contracts later |

```toml
[spreads.zs_nx]                  # July against November soybeans
unit = "USc/bu"
roll_months = "NX"
legs = [{ root = "ZS", qty = 1, unit = "bu" }, { root = "ZS", qty = -1, unit = "bu", offset = 1 }]
```

## 8. `[weather]`: the regions

A region is a list of places whose days are averaged with equal weights. Shipped: `us_grains`, `us_heating`, `br_soy`,
`br_coffee`. A table with one of these names replaces the region; another name adds one.

| Key | Required | Meaning |
|---|---|---|
| `points` | yes | list of `{ name, lat, lon }`, in decimal degrees; south and west are negative |
| `title` | | description |

```toml
[weather.ar_soy]
title = "Pampas soybeans"
points = [{ name = "Rosario", lat = -32.95, lon = -60.65 }, { name = "Pergamino", lat = -33.89, lon = -60.57 }]
```

Then `commodities-quant fetch-data weather` and `commodities-quant weather ar_soy`.

## 9. `[parameters]`: every default

One table per service: `[parameters.backtest]`, `[parameters.risk]`, and so on. The value must have the type of the
default: a whole number stays whole, and a key whose default is `"none"` takes a number or `"none"`. "Rows" are trading
days of the series.

### Data

**`[parameters.databento]`**: `fetch ROOT --provider databento`, `services.fetch_paid`. Limits of **paid** downloads. The price is asked first, which is free; above `max_usd` nothing is bought.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `max_usd` | `5.0` | >= 0 | largest price of one download, US$. `0` never pays: a request works only when all of it is already on disk. It is a limit per download, not per month: set the monthly limit in your Databento account |
| `days` | `400` | > 0 | days fetched when nothing is stored and no `--start` is given |
| `settle_days` | `7` | >= 0 | days after a session in which its final settlement can still arrive; the piece is then asked again later |
| `unit_tolerance` | `0.05` | > 0 | largest distance from 1 of the median ratio between paid and free prices; beyond it the command warns that the price unit may differ |

**`[parameters.fetch]`**: `fetch`. Free prices.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `days` | `30` | > 0 | days fetched when nothing is stored and no `--start` is given |

**`[parameters.backfill]`**: `backfill`. Older history of the constant positions: before the first price of a contract, the moves on the same dates of the contract of the same month one year earlier (`ZSN27` from `ZSN26`).

| Key | Default | Values | Meaning |
|---|---|---|---|
| `n_positions` | `18` | > 0 | positions kept, from 01 to n |
| `tolerance_bdays` | `5` | >= 0 | the two contracts are joined on the first day the newer one has a price. If the older one has none that day, its last price is used when it is at most this many business days older; otherwise nothing is filled |

**`[parameters.public_data]`**: the signals `hedging`, `speculative` and `inventory`, and the same features of `ml`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `max_age_days` | `21` | > 0 | days a figure is used before it counts as stale and the signal goes flat |

**`[parameters.weather]`**: `weather GROUP`, `services.weather_run`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `window` | `30` | > 0 | days summed in each anomaly |
| `years` | `10` | > 0 | earlier years compared |
| `rows` | `10` | > 0 | latest rows the command prints |

**`[parameters.inventories]`**: `inventories`, `services.inventory_run`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `years` | `5` | > 0 | earlier years compared with the same week |

**`[parameters.universe]`**: `universe`, `services.universe_run`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `lag` | `1` | >= 0 | sessions between a listing and the first day it may be traded |

### Curves and spreads

**`[parameters.continuous]`**: `continuous`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `depth` | `1` | 1 to 36 | which contract of the roll cycle: 1 is the front, 2 the next |

**`[parameters.carry]`**: `carry`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `near` | `1` | 1, 2, ... | nearer contract of the roll yield |
| `far` | `2` | > near | farther contract |

**`[parameters.spread]`**: `spread`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `depth` | `1` | 1 to 36 | which contract of the roll cycle: 1 is the front, 2 the next |

**`[parameters.seasonal]`**: `seasonal`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `by` | `"month"` | `month`, `week`, `dayofyear` | calendar bucket of the profile |
| `depth` | `1` | 1 to 36 | which contract of the roll cycle: 1 is the front, 2 the next |

### Signals and backtests

**`[parameters.backtest]`**: `backtest`, `services.backtest_run`, `POST /v1/backtest`; the signal keys also feed new paper accounts.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `skip` | `21` | >= 0 | momentum: most recent rows left out |
| `target` | `0.1` | > 0 | annual volatility; 0.10 is 10 %. With `per_asset` each asset gets the target divided by the number of assets with a position; with any other `sizing` it is the target of the whole book |
| `vol_window` | `60` | > 1 | rows of the volatility estimate |
| `cost_bps` | `2.0` | >= 0 | cost per unit of notional traded, basis points; spreads cost 0 |
| `by` | `"month"` | `month`, `week`, `dayofyear` | bucket of the `seasonal` signal |
| `min_years` | `3` | > 0 | earlier years the `seasonal` signal needs |
| `depth` | `1` | 1 to 36 | which contract of the roll cycle: 1 is the front, 2 the next |
| `sizing` | `"per_asset"` | `per_asset`, `equal`, `inverse_vol`, `risk_parity`, `hrp` | each asset sized by its own volatility to an equal share of the target, or a book sized with the covariance matrix |
| `cov_window` | `252` | > 2 | rows of the covariance matrix, for the book sizings |
| `buffer` | `0.0` | 0 to below 1 | no trade while the position is within this fraction of its target; 0 trades every change |
| `max_gross` | `"none"` | `"none"` or > 0 | largest sum of absolute positions, multiple of capital |
| `roll_days` | `1` | 1, 2, ... | rows over which the cost of a roll is spread; positions and gross profit do not change |
| `roll_cost` | `1.0` | >= 0 | factor on the cost of a roll; below 1 when it is traded as a spread |
| `limit_pct` | `"none"` | `"none"` or > 0 | daily price limit as a return (0.07 = 7 %); on such a day the position cannot change |
| `slip_sigma` | `0.0` | >= 0 | slippage per unit traded, as a share of the daily volatility |
| `flip` | `false` | `true`, `false` | trade the opposite sign |

**`[parameters.lookback]`**: the window of each `backtest` signal when none is given. In rows, except where noted.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `momentum` | `252` | > skip | return over this window |
| `value` | `1260` | > 63 | about five years: cheap against its own past |
| `carry` | `1` | > 0 | rows averaged |
| `seasonal` | `0` |  | not used: the signal has `by` and `min_years` |
| `skewness` | `252` | > 2 | rows of the skewness |
| `idio_vol` | `252` | > 2 | rows of the residual volatility |
| `trend` | `0` |  | not used: see `[parameters.trend]` |
| `hedging` | `156` | >= 4 | **weeks** of positioning compared |
| `speculative` | `156` | >= 4 | **weeks** of positioning compared |
| `inventory` | `5` | > 0 | **years** compared |
| `ml` | `0` | `0` or >= 100 | training rows; `0` = automatic, see `[parameters.model_window]`. The other settings of this signal are in `[parameters.ml]` |

**`[parameters.trend]`**: the signal `trend`. An average of pairs of exponential moving averages. `fast[i]` goes with `slow[i]`: both lists need the same length, each fast span must be below its slow span, and no pair may be repeated.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `fast` | `[8, 16, 32, 64]` | list of integers | spans of the fast averages |
| `slow` | `[32, 64, 128, 256]` | list of integers | spans of the slow averages |
| `vol_window` | `60` | > 1 | rows of the volatility that scales the forecast |
| `cap` | `20.0` | > 0 | largest absolute forecast; 10 is an average one |

**`[parameters.sweep]`**: `sweep`, `services.sweep_run`. Every combination is run, except those whose skip is not below the lookback: they are left out with a warning.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `lookbacks` | `[63, 126, 252]` | list of integers | windows tried (rows) |
| `skips` | `[21]` | list of integers | skips tried (rows) |
| `vol_windows` | `[60]` | list of integers | volatility windows tried (rows) |
| `target` | `0.1` | > 0 | annual volatility, shared equally by the assets with a position |
| `cost_bps` | `2.0` | >= 0 | cost per unit of notional traded, basis points |
| `depth` | `1` | 1 to 36 | which contract of the roll cycle: 1 is the front, 2 the next |

**`[parameters.validate]`**: `validate`, `services.validate_run`. The last three keys are the verdict: a result passes when all of them hold.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `lookbacks` | `[63, 126, 252]` | list of integers | windows tried (rows) |
| `skips` | `[21]` | list of integers | skips tried (rows) |
| `vol_windows` | `[60]` | list of integers | volatility windows tried (rows) |
| `target` | `0.1` | > 0 | annual volatility, shared equally by the assets with a position |
| `cost_bps` | `2.0` | >= 0 | cost per unit of notional traded, basis points |
| `depth` | `1` | 1 to 36 | which contract of the roll cycle: 1 is the front, 2 the next |
| `n_boot` | `1000` | >= 2 | bootstrap replicates |
| `mean_block` | `"none"` | `"none"` or >= 1 | mean length of a bootstrap block; `"none"` takes it from the sample size |
| `n_blocks` | `16` | even, 4 to 20 | blocks of the cross-validation behind the probability of overfitting |
| `seed` | `0` | >= 0 | seed of the random numbers; the same seed gives the same result |
| `dsr_min` | `0.95` | 0 to 1 | least deflated Sharpe probability |
| `pbo_max` | `0.5` | 0 to 1 | the probability of overfitting must be below this |
| `spa_max` | `0.05` | 0 to 1 | the p-value of the SPA test must be below this |

### Models

**`[parameters.regime]`**: `regime`, `services.regime_run`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `n_states` | `2` | 2 to 4 | volatility states of the hidden Markov model |
| `fit_rows` | `"none"` | `"none"` or >= 50 | rows used to fit; `"none"` = automatic, see `[parameters.model_window]` |
| `k` | `0.5` | >= 0 | CUSUM: drift that is ignored, in standard deviations |
| `h` | `5.0` | > 0 | CUSUM: sum that raises an alarm, in standard deviations |
| `depth` | `1` | 1 to 36 | which contract of the roll cycle: 1 is the front, 2 the next |

**`[parameters.ml]`**: `ml`, `services.ml_run`, the signal `ml` of `backtest`. The signal takes its training rows from `ml` in `[parameters.lookback]` and its `depth` from `[parameters.backtest]`, not from here.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `features` | `[]` | list of `carry`, `hedging`, `speculative`, `inventory` | added to the past returns |
| `horizon` | `5` | > 0 | rows predicted ahead |
| `train_rows` | `"none"` | `"none"` or >= 100 | rows of each training window; `"none"` = automatic |
| `step` | `63` | > 0 | rows between two fits |
| `alpha` | `10.0` | >= 0 | ridge penalty per training row; larger is more cautious |
| `depth` | `1` | 1 to 36 | which contract of the roll cycle: 1 is the front, 2 the next |

**`[parameters.model_window]`**: the automatic window of `regime`, of `ml` and of the signal `ml`. The two lists are used by `ml` with any window: `lookbacks` when it has at least `full` rows, `short_lookbacks` when it has fewer.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `full` | `756` | `minimum` to `full_history` | rows of a full window |
| `full_history` | `1008` | >= full | history needed for the full window; with less, half the history is used, but not fewer than `minimum` rows |
| `minimum` | `250` | 1 to `full` | shortest window; with less history there is no model. Keep it at 100 or more: `ml` refuses shorter windows, and `regime` those below 50 |
| `lookbacks` | `[21, 63, 126, 252]` | list of integers | past returns used with a full window |
| `short_lookbacks` | `[5, 21, 63]` | list of integers | the same with a shorter window |

### Statistics

**`[parameters.leadlag]`**: `leadlag`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `max_lag` | `10` | 1 to 60 | largest lead or lag tested, rows |
| `depth` | `1` | 1 to 36 | which contract of the roll cycle: 1 is the front, 2 the next |

**`[parameters.coint]`**: `coint`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `det_order` | `0` | `0`, `1` | 0 a constant, 1 a linear trend |
| `k_ar_diff` | `"none"` | `"none"` or 0 to 24 | lagged differences; `"none"` = chosen by BIC |
| `bootstrap` | `399` | 0 to 9999 | bootstrap replicates of the p-values; 0 = none |
| `seed` | `0` | >= 0 | seed of the random numbers; the same seed gives the same result |
| `hedge` | `"dols"` | `dols`, `fmols`, `ccr`, `ols`, `johansen` | estimator of the hedge ratio |
| `depth` | `1` | 1 to 36 | which contract of the roll cycle: 1 is the front, 2 the next |

**`[parameters.unitroot]`**: `unitroot`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `on` | `"levels"` | `levels`, `returns` | series tested |
| `trend` | `"c"` | `c`, `ct` | constant, or constant and trend |
| `depth` | `1` | 1 to 36 | which contract of the roll cycle: 1 is the front, 2 the next |

**`[parameters.deseason]`**: `deseason`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `method` | `"harmonic"` | `harmonic`, `mstl`, `uc` | sine waves, repeated smoothing, or an unobserved components model |
| `harmonics` | `"none"` | `"none"` or 1 to 12 | sine waves of `harmonic`, of `uc` and of the seasonality tests; `"none"` = chosen by the data for `harmonic`, 2 for the others |
| `depth` | `1` | 1 to 36 | which contract of the roll cycle: 1 is the front, 2 the next |

**`[parameters.curve_season]`**: `curve-season`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `basis` | `"months"` | `months`, `fourier` | one premium per month, or sine waves; `sorensen` always uses sine waves |
| `harmonics` | `2` | 1 to 6 | sine waves, with `fourier` or `sorensen`; with `sorensen`, twice this number must be below the number of listed months |
| `model` | `"premium"` | `premium`, `sorensen` | seasonal premium by delivery month, or the two-factor model of Sorensen |
| `max_tau` | `2.0` | > 0 | longest time to maturity used, years |

### Options and risk

**`[parameters.price_option]`**: `price-option`, `POST /v1/options/price`. A model or style you name always wins; these keys decide what you leave out. The Python functions `price_option` and `option_vol` take no settings and do not read them.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `rate` | `0.0` | number | interest rate, continuously compounded; 0.05 is 5 % a year |
| `default_style` | `"european"` | `european`, `american` | exercise style when neither the model nor the style is given |
| `european_model` | `"black76"` | `black76`, `bachelier` | model when only the European style is known |
| `american_model` | `"baw"` | `baw`, `bjs`, `tree` | model when only the American style is known |
| `steps` | `500` | > 0; at most 2000 in the API | steps of the `tree` model |

**`[parameters.iv]`**: `iv`, `services.quotes_with_vols`, `services.surface_from_quotes`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `rate` | `0.0` | number | interest rate of the quotes that carry none; 0.05 is 5 % a year |
| `model` | `"black76"` | `black76`, `baw`, `bjs`, `tree` | `black76` reads the quotes as European; the other three as American, which CBOT grain options are |
| `steps` | `500` | > 0; at most 2000 in the API | steps of the `tree` model |

**`[parameters.risk]`**: `risk`, `services.risk_run`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `methods` | `"all"` | `all`, `historical`, `parametric`, `mc` | how the loss is estimated |
| `level` | `0.99` | above 0, below 1 | confidence level |
| `horizon` | `1` | > 0 | days |
| `window` | `500` | >= 2 | days of returns used. With too few there is no result: `parametric` and `mc` need 30, `historical` 1 / (1 - `level`), which is 100 at 0.99 |
| `paths` | `100000` | > 0 | Monte Carlo paths |
| `seed` | `0` | >= 0 | seed of the random numbers; the same seed gives the same result |

**`[parameters.tail_risk]`**: `tail-risk`, `services.tail_risk_run`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `methods` | `"all"` | `all`, `historical`, `normal`, `fhs`, `evt`, `garch_t` | how the loss is estimated; `all` includes `garch_t` only when `dist` is `"t"` |
| `level` | `0.99` | above 0, below 1 | confidence level |
| `horizon` | `1` | > 0 | days |
| `window` | `1000` | >= 2 | days of returns used. With too few there is no result: `normal` needs 30, `fhs` and `garch_t` 100, `evt` about 400 at level 0.99 |
| `sims` | `10000` | > 0 | simulated paths; `sims` x `horizon` at most 10,000,000 |
| `seed` | `0` | >= 0 | seed of the random numbers; the same seed gives the same result |
| `backtest` | `true` | `true`, `false` | also test the VaR on the past |
| `dist` | `"normal"` | `normal`, `t` | shocks of the GARCH model; `t` has fat tails |
| `backtest_window` | `250` | >= 10 | returns behind each VaR of that test |
| `refit` | `63` | > 0 | returns between two fits in that test |

### Paper accounts

**`[parameters.paper]`**: `paper init`, `services.paper_init`. Copied into the account when it is opened.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `capital` | `1000000.0` | > 0 | starting equity, US$ |
| `max_gross` | `2.0` | > 0 | largest sum of absolute notionals, multiple of equity |
| `max_product` | `0.4` | > 0 | largest absolute notional of one product, fraction of equity |
| `max_drawdown` | `0.2` | above 0, up to 1 | fall from the highest equity after which orders only reduce positions, until `paper resume`; 1 = never |
| `fill` | `"next"` | `next`, `close` | an order is filled at the settlement of the next session, or of the day that decided it |
| `cost_bps` | `2.0` | >= 0 | cost of a trade, basis points of its notional |
| `slip_bps` | `1.0` | >= 0 | slippage of a trade, basis points of its notional |
| `fractional` | `false` | `true`, `false` | allow fractions of a contract |
| `limit_pct` | `"none"` | `"none"` or > 0 | daily price limit as a return; on such a day orders wait |

### Server

**`[parameters.serve]`**: `serve`. The API only listens on this computer (127.0.0.1).

| Key | Default | Values | Meaning |
|---|---|---|---|
| `port` | `8765` | 1 to 65535 | port of the HTTP API |

## 10. Recipes

**A tighter spending limit.** `0` never buys.

```toml
[parameters.databento]
max_usd = 1.0
```

**Realistic backtests by default.** Slower rolls, cheaper roll leg, slippage, a cap on the book and price limits:

```toml
[parameters.backtest]
cost_bps = 3.0
roll_days = 3
roll_cost = 0.5
slip_sigma = 0.02
max_gross = 3.0
limit_pct = 0.07
```

**A careful paper account.** Applies to accounts opened from now on.

```toml
[parameters.paper]
capital = 250_000.0
max_gross = 1.0
max_product = 0.25
max_drawdown = 0.10
```

**One file per project.** Keep `grains.toml` and `energy.toml` and choose one:

```bash
commodities-quant backtest carry ZS ZC --config grains.toml
```

**Paid prices by default.** After the first paid download. New days still need
`fetch ROOT --provider databento`: choosing the store never buys. Products of B3 and ICE have no paid prices, the HTTP API gives results but no paid prices, and paper accounts opened on
free prices are not seen.

```toml
data_source = "databento"
```

## 11. When something is wrong

Wrong TOML, unknown keys and values of the wrong type stop the command before any work, with one line and exit code 2.

Some mistakes are found later or not at all. A value out of range is reported when a calculation uses it. Provider names
and provider options are checked only by `fetch`, and a misspelt table such as `[providers.yaho]` is not reported.

| Message | Cause |
|---|---|
| `invalid TOML` | quotes or brackets missing, a table written twice, a decimal comma |
| `unknown key(s)` | a misspelt top-level key |
| `unknown section [parameters.x]` | the message lists the sections that exist |
| `unknown key parameters.x.y` | a misspelt key (the message lists those of the section), or a top-level key such as `data_dir` written below a `[parameters.x]` table |
| `must be a number`, `must be of type int` | text in quotes, or `10.0` where a whole number is needed |
| `config file not found` | the path of `--config` |
| `COMMODITIES_QUANT_CONFIG points to a missing file` | the path in that environment variable |

If a change seems to do nothing, run `commodities-quant parameters <section>`: the column `origin` says `config.toml` when
the value in force differs from the package's. The usual causes are a key still commented, a table line still commented, or another file read
first ([section 2](#2-where-the-file-is-and-who-wins)).

## 12. What is not in the file

- **API keys.** `EIA_API_KEY` and `DATABENTO_API_KEY` are environment variables. The steps to get and store them are in
  [chapter 16 of the quick start](sdk_quick_start.md#16-keys-and-accounts); `commodities-quant keys` says which are set.
- **What you ask for**: products, dates, input and output files, portfolio weights. They are arguments.
- **Facts about the sources**: release times of a report, addresses, series codes. They are in the code, with their origin.
  The codes of a product are in its `[instruments]` table.
- **Numerical tolerances** of the solvers and size limits of the HTTP API.

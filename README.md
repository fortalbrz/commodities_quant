# commodities-quant

**Commodity futures research toolkit: curves and rolls, spreads, seasonality, signals, backtests, options and risk.**

> Machine-readable docs for LLMs and agents: [`llms.txt`](llms.txt), [`llms-full.txt`](llms-full.txt),
> [`AGENTS.md`](AGENTS.md).

Status: **alpha, M3 (signals and backtesting)**. Futures curves for any listed product from free sources (Yahoo,
B3), a generic constant-position backfill, roll schedules, tradable continuous series, roll yield, spreads with unit
conversion (crush, crack, FOB premium, calendar), seasonal profiles, mean-reversion statistics, carry / momentum / value / seasonal signals, a point-in-time backtest with
roll costs, performance statistics, GPU-batched parameter sweeps and a CLI; the research
features arrive milestone by milestone ([roadmap](docs/roadmap.md)). Walkthroughs:
[`01_data_layer`](notebooks/01_data_layer.ipynb), [`02_rolls_and_carry`](notebooks/02_rolls_and_carry.ipynb),
[`03_spreads_and_seasonality`](notebooks/03_spreads_and_seasonality.ipynb),
[`04_signals_and_backtest`](notebooks/04_signals_and_backtest.ipynb).

## Contents

1. [Why](#why)
2. [Install](#install)
3. [Quick start](#quick-start)

## Why

* **Futures mechanics you can trust.** Explicit roll schedules, contract units and multipliers, and no-look-ahead tests
  stop the silent errors that inflate commodity backtests.
* **One library from curve to risk.** Term structure, spreads, seasonality, signals, backtests, options and VaR share
  one data model, so results compose without glue code.
* **Uses your GPU when you have one.** Heavy array work runs on CuPy on an NVIDIA GPU and fall back to NumPy without code
  changes; both paths are tested against each other.

## Install

```bash
# Not on PyPI yet (published when the roadmap is complete): install from GitHub.
uv add "commodities-quant[all] @ git+https://github.com/fortalbrz/commodities_quant"   # core (numpy) + CLI
uv add "commodities-quant[gpu] @ git+https://github.com/fortalbrz/commodities_quant"   # + CuPy (CUDA 13, driver >= 580)
# extras: cli (typer), stats (statsmodels: ADF, Engle-Granger), all (cli + stats), gpu
```

## Quick start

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
commodities-quant iv chain.csv                # Black-76 implied vols of an option quote file into data/options/
commodities-quant risk book.csv --level 0.99  # VaR and ES of futures and options: historical, parametric, Monte Carlo
```

```python
import datetime as dt

from commodities_quant.backfill import backfill_history, to_wide
from commodities_quant.config import load_settings
from commodities_quant.fetch import fetch_history
from commodities_quant.storage import load_history

settings = load_settings()  # ./config.toml if present, else defaults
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

## Author

- **Jorge Albuquerque** — GitHub: [fortalbrz/commodities_quant](https://github.com/fortalbrz/commodities_quant)

## License

[`MIT`](LICENSE)

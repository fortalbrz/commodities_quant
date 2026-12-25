# SDK quick start

A tour of every service and feature module of `commodities-quant`, in the order a research project meets them: data,
curves, signals, validation, portfolio, execution, options, risk, relationships and data infrastructure. Each section
gives the **context** (what question it answers), the **theory** (the formulas the code implements), an **example**
(runnable code on the data shipped in `data/`) and a **figure** from the notebooks (all offline, all reproducible with
`make notebooks`).

How to read it:

- The **services** (`commodities_quant.services`) are what the command line and the HTTP API call. They take a
  `Settings`, load the stored data and return plain objects. The **library** modules (`options`, `risk_models`,
  `portfolio`, ...) take arrays and frames and have no I/O. Everything here works offline.
- The shipped seed data (`ZS ZM ZL CL HO RB`, about one to two years) is enough to show the plumbing, not to prove a
  result. Figures marked *synthetic, seeded* come from generated series with a planted answer, so the output can be
  checked against the truth; figures marked *seed data* use the shipped curves.
- The code blocks of this page are executed by `tests/test_sdk_quick_start.py`, in order, in one namespace.
- For the full signature of every symbol see [`llms-full.txt`](llms-full.txt); for the notebooks see the
  [README](README.md#walkthroughs).

**Contents**

1. [Setup](#1-setup)
2. [Products, histories and curves](#2-products-histories-and-curves)
3. [Rolls, continuous series and carry](#3-rolls-continuous-series-and-carry)
4. [Spreads and seasonality](#4-spreads-and-seasonality)
5. [Signals and the point-in-time backtest](#5-signals-and-the-point-in-time-backtest)
6. [Is it more than luck? Validation](#6-is-it-more-than-luck-validation)
7. [Commodity factors, regimes, machine learning and exogenous data](#7-commodity-factors-regimes-machine-learning-and-exogenous-data)
8. [Portfolio construction](#8-portfolio-construction)
9. [Execution realism and paper accounts](#9-execution-realism-and-paper-accounts)
10. [Options: Black-76, surfaces and beyond](#10-options-black-76-surfaces-and-beyond)
11. [Risk: VaR, ES and the tails](#11-risk-var-es-and-the-tails)
12. [Relationships: lead-lag, unit roots, cointegration](#12-relationships-lead-lag-unit-roots-cointegration)
13. [Seasonality of series and of curves](#13-seasonality-of-series-and-of-curves)
14. [Data infrastructure: revisions and survivorship](#14-data-infrastructure-revisions-and-survivorship)
15. [Command line and HTTP API map](#15-command-line-and-http-api-map)
16. [Keys and accounts](#16-keys-and-accounts)

## 1. Setup

**Context.** Products are metadata (a table per root in `instruments.toml`, overridable in `config.toml`), so every
function takes a root name and looks up units, calendars and roll rules. `Settings` also says where the data lives
(`data_dir`, default `./data`).

```python
import numpy as np
import pandas as pd

import commodities_quant as cq
from commodities_quant import services
from commodities_quant.config import load_settings

settings = load_settings()  # ./config.toml if present, else the defaults
print(cq.__version__, "GPU usable:", cq.gpu_available())
```

Heavy array work (sweeps, bootstraps, Monte Carlo, option batches) runs on CuPy when a CUDA GPU is usable and on NumPy
otherwise; results agree between the two, and `device="cpu"` forces one. Errors that come from your inputs raise
`ConfigError`; problems in the data (a missing price, a short history) give `NaN`, a note and a log line, never an
exception.

**Parameters.** Every default used below (windows, targets, costs, seeds, the cost limit of paid downloads) can be changed in
`config.toml`, for the SDK, the commands and the API at once. An argument still wins:

```toml
[parameters.backtest]
target = 0.15
max_gross = 2.0

[parameters.lookback]
momentum = 126
```

```python
print(settings.parameters["backtest"]["target"])  # the value in force
```

`commodities-quant parameters` lists them with their origin; `config.example.toml` has them all, commented, and the
[configuration guide](configuration.md) explains each one.

## 2. Products, histories and curves

**Context.** A *curve history* is one row per (base date, contract): its maturity and last price. Everything else is
derived from it. `services.curve` returns the curve of one date with its unit.

```python
print(services.instruments_table(settings).head(4))
history = services.stored_history(settings, "ZS")  # base_date, contract, maturity, last_price
view = services.curve(settings, "ZS")  # the latest base date
print(view.root, view.base_date.date(), view.unit)
print(view.rows.head(3))
```

![The ZS futures curve at several base dates](docs/img/zs-futures-curve-at-several-base-dates.png)

*The curve of soybeans at several base dates (seed data). A downward slope is backwardation, an upward one contango.*

## 3. Rolls, continuous series and carry

**Context.** A futures contract expires, so a long price series has to splice contracts. The splice is the **roll**:
the held contract changes, and the position pays the price gap between the two contracts. `continuous` gives the
*tradable* return of the contract the roll rule holds (the roll gap is not booked as a return of the old contract)
and adjusted levels for charts; `carry` gives the roll yield.

**Theory.** With $F_1$, $F_2$ the prices of the first two contracts and $\Delta d$ the days between their maturities,
the annualised roll yield is

$$ y = \frac{365.25}{\Delta d}\,\ln\frac{F_1}{F_2}, $$

positive in backwardation (holding the near contract earns the convergence) and negative in contango. A roll on day
$t$ closes the old contract and opens the new one, so the trade is $|w_{t-1}| + |w_t|$ units, not $|w_t - w_{t-1}|$.

```python
front = services.continuous(settings, "ZS")  # contract, price, ret, rolled, adjusted levels
carry = services.carry(settings, "ZS")  # roll yield front vs second, annualised
print(front[["base_date", "contract", "ret", "rolled"]].tail(3))
print(f"mean roll yield {carry['roll_yield'].mean():+.1%} a year; {int(front['rolled'].sum())} rolls")
```

![The ZS term structure over time](docs/img/zs-term-structure-surface-stored-history.png)

*The stored term structure of soybeans over time (seed data): each column is a base date, each row a contract position.*

## 4. Spreads and seasonality

**Context.** A spread is a package of legs with signed quantities and units converted into one (the soybean *crush*
is $-1$ bushel of beans $+\,44$ lb of meal $+\,11$ lb of oil, in US$/bu). Spreads are metadata too, so a new one is a
table in `config.toml`. Many spreads are seasonal: a profile of their P&L by calendar month or day of year is a tendency
to test, not a promise.

**Theory.** The seasonal profile of a series $x$ by bucket $b$ (month, week) averages the per-year sums,

$$ s_b = \frac{1}{Y}\sum_{y=1}^{Y} \sum_{t \in b,\, \text{year}(t) = y} x_t , $$

and a seasonal *signal* at $t$ uses only the years strictly before $t$ (no look-ahead).

```python
print(services.spreads_table(settings)[["name", "unit"]].head(3))
crush = services.spread(settings, "crush")  # value, pnl, booked package
seas = services.seasonal(settings, "crush", by="month")
print(seas.label, seas.unit)
print(seas.profile.head(3))
```

![Crush margin by day of year](docs/img/crush_margin.png)

*A crush-like margin year by year: grey lines are earlier years rebased to 1 January, blue the median path, orange the
latest year (synthetic, seeded; notebook 09).*

## 5. Signals and the point-in-time backtest

**Context.** A signal is a score per asset and date that uses data up to $t$ only. It becomes a position, the position
earns the *next* day's return, and a roll trades the whole position twice. `backtest_run` wires the chain for roots and
spreads together: signal, volatility targeting, costs, statistics.

**Theory.** Time-series momentum scores an asset by its past unit P&L,

$$ m_t = \sum_{i=t-L+1}^{t-k} r_i , $$

with lookback $L$ and skip $k$ (skipping the latest days avoids short-term reversal). The position is
volatility-targeted: $p_t = \operatorname{sign}(m_t)\,\dfrac{\sigma^*}{\hat\sigma_t \sqrt{252}\; n_t}$ with target
$\sigma^*$, trailing daily volatility $\hat\sigma_t$ and $n_t$ active assets. A position decided at the close of $t$
earns $r_{t+1}$; the cost is the traded size times a cost per unit.

```python
run = services.backtest_run(settings, "momentum", ["ZS", "ZM", "CL"], lookback=126, skip=21, cost_bps=2.0)
print(run.stats)  # n_days, ann_return, ann_vol, sharpe, sortino, max_drawdown, turnover, cost_drag
print(run.result.frame[["base_date", "gross", "cost", "net"]].tail(3))
```

The `signal` argument is one of `momentum`, `carry`, `value`, `seasonal` and the factor signals of section 7
(`skewness`, `idio_vol`, `trend`). On the command line: `commodities-quant backtest momentum ZS ZM CL`.

## 6. Is it more than luck? Validation

**Context.** `sweep_run` backtests every (lookback, skip, volatility window) combination at once, on the GPU when it
pays. The best cell of a grid is mostly selection luck: with 58 tries on pure noise the best Sharpe is still about
0.6. `validate_run` says how much of the best result survives the number of tries.

**Theory.** The *probabilistic Sharpe ratio* is the probability that the true Sharpe exceeds a benchmark $SR_0$,
accounting for skewness $\gamma_3$ and kurtosis $\gamma_4$ and the sample length $T$:

$$ \mathrm{PSR}(SR_0) = \Phi\!\left(\frac{(\widehat{SR} - SR_0)\sqrt{T-1}}{\sqrt{1 - \gamma_3 \widehat{SR} + \tfrac{\gamma_4 - 1}{4}\widehat{SR}^2}}\right). $$

The *deflated* Sharpe ratio uses as $SR_0$ the best Sharpe expected from $N$ trials of pure noise with Sharpe variance
$V$:

$$ SR_0 = \sqrt{V}\left[(1-\gamma)\,\Phi^{-1}\!\Big(1 - \tfrac1N\Big) + \gamma\,\Phi^{-1}\!\Big(1 - \tfrac{1}{Ne}\Big)\right], \qquad \mathrm{DSR} = \mathrm{PSR}(SR_0), $$

with $\gamma$ the Euler-Mascheroni constant. The *probability of backtest overfitting* (PBO) splits the history into
blocks, and for every train/test split asks where the in-sample winner ranks out of sample; with $\omega$ the relative
rank, $\mathrm{PBO} = P(\operatorname{logit}\omega \le 0)$. Hansen's SPA test and the Harvey-Liu-Zhu hurdle
($t \approx 3.5$ for 100 tries) complete the picture.

```python
grid = dict(lookbacks=[63, 126], skips=[0, 21], vol_windows=[20, 60])
sweep = services.sweep_run(settings, ["ZS", "ZM", "CL"], **grid)
print(sweep.table.sort_values("sharpe", ascending=False).head(3)[["lookback", "skip", "vol_window", "sharpe"]])

checked = services.validate_run(settings, ["ZS", "ZM", "CL"], **grid, n_boot=200)
if checked.report is not None:
    print(checked.report.verdict, f"DSR {checked.report.dsr.dsr:.2f}, PBO {checked.report.pbo.pbo:.2f}")
```

The verdict is `robust` only if $\mathrm{DSR} \ge 0.95$, $\mathrm{PBO} < 0.5$ and the SPA p-value is below 5 %;
otherwise `overfit` or `inconclusive`. A year of seed data is too short for a verdict; the notebook uses generated
histories whose answer is known.

![The best of 58 combinations on noise and with a real trend](docs/img/validation_noise_vs_trend.png)

*The best of 58 momentum combinations reaches Sharpe 0.57 on pure noise and 1.46 with a real trend (synthetic, seeded;
notebook 10).*

![PBO on noise and with a trend](docs/img/validation_pbo.png)

*The in-sample winner lands below the out-of-sample median 86 % of the time on noise and 27 % with a trend.*

## 7. Commodity factors, regimes, machine learning and exogenous data

**Context.** Price-only momentum is the baseline; the commodity literature adds the shape of the curve, higher
moments, regime information, a learned combination and non-price data (positioning, inventories, weather). All of it is
point in time: a score at $t$ uses data up to $t$, and an exogenous number is usable from its **release** date, not
the date it describes.

**Theory.**

- *Curve factors*: slope $=y(F_1,F_2)$, curvature $=y(F_1,F_2)-y(F_2,F_3)$, whole-curve carry = mean consecutive roll
  yield. *Basis-momentum* (Boons and Prado) is the momentum of the front contract minus the momentum of the second:
  $\mathrm{BM}_t = m_t^{(1)} - m_t^{(2)}$.
- *Carver trend ensemble*: EWMAC rules $\dfrac{\mathrm{EWMA}_{f}(p) - \mathrm{EWMA}_{s}(p)}{\hat\sigma}$ at four speeds, each
  scaled to a mean absolute forecast of 10, capped at $\pm 20$, averaged and multiplied by the diversification
  multiplier $\mathrm{FDM} = 1/\sqrt{w^\top H w}$ ($H$ the correlation of the rules).
- *Gaussian HMM*: two volatility states, fitted by EM on the first rows, then **forward-filtered** so row $t$ uses
  only data up to $t$: $P(s_t = j \mid r_{1:t})$. *CUSUM* accumulates standardised deviations,
  $S_t^{+} = \max(0, S_{t-1}^{+} + z_t - k)$, and alarms at $S_t^{+} > h$.
- *Ridge signal*: pooled ridge of the next-$h$ return on trailing returns, walk-forward with the last $h$ training rows
  purged, scored by the out-of-sample information coefficient.

```python
from commodities_quant.panel import asset_panel
from commodities_quant.regime import cusum, hmm_filter
from commodities_quant.signals import basis_momentum, curve_factors, skewness, trend_ensemble
from commodities_quant.continuous import continuous_series

roots = ["ZS", "ZM", "CL"]
hist = {r: services.stored_history(settings, r) for r in roots}
front = {r: continuous_series(hist[r], settings.spec(r), depth=1) for r in roots}
second = {r: continuous_series(hist[r], settings.spec(r), depth=2) for r in roots}
panel, panel2 = asset_panel(front), asset_panel(second)

factors = curve_factors(hist["ZS"], settings.spec("ZS"), n=4)  # base_date, slope, curvature, carry_curve
bm = basis_momentum(panel, panel2, lookback=63, skip=0)  # front momentum minus second-contract momentum
skew = skewness(panel, window=126)  # negated: crash-prone assets score high
print(factors.set_index("base_date").tail(2).round(4))
print("basis-momentum rows with a score:", int(bm.notna().any(axis=1).sum()))
```

The shipped histories are about a year long, too short for the slow trend rules (a year of pooled rows) and for an HMM
fitted on 756 rows, so those two run on a generated panel: four assets in two correlated groups, with a stressed
spell planted in rows 600-700.

```python
rng = np.random.default_rng(7)
days = pd.bdate_range("2019-01-02", periods=1500)
f1, f2 = rng.normal(0, 0.006, (2, 1500))  # an energy-like and a grain-like factor
ret = pd.DataFrame({"E1": f1, "E2": 0.9 * f1, "G1": f2, "G2": 0.8 * f2}) + rng.normal(0.0003, 0.006, (1500, 4))
ret.iloc[600:700] *= 3.0  # a stressed spell
sim = asset_panel({n: pd.DataFrame({"base_date": days, "ret": ret[n].to_numpy()}) for n in ret.columns})

forecast = trend_ensemble(sim).forecast  # four EWMAC speeds, capped, times the diversification multiplier
prob = hmm_filter(sim.pnl["E1"], n_states=2, fit_rows=756).prob  # P(calm / stressed), no look-ahead
alarms = cusum(sim.pnl["E1"].dropna(), k=0.5, h=5.0)["signal"]  # +1 / -1 on the alarm row
print("trend forecast, last row:", forecast.iloc[-1].round(1).to_dict())
print(
    "share of rows the HMM calls stressed:",
    round(float((prob.iloc[:, 1] > 0.5).mean()), 2),
    "| CUSUM alarms:",
    int((alarms != 0).sum()),
)
```

Exogenous data enter as files or frames with a documented schema. `align_release` makes a value visible from its release
date (explicit, or the observation date plus a lag), `cot_signal` turns CFTC positioning into a hedging- or
speculative-pressure percentile, and small helpers build stocks-to-use, report surprises, degree days and an ENSO
regime:

```python
from commodities_quant.exogenous import align_release, enso_regime, stocks_to_use, surprise_z

weekly = pd.DataFrame({"d": pd.date_range("2019-01-04", periods=20, freq="W-FRI"), "v": np.arange(20.0)})
visible = align_release(weekly, sim.pnl.index, "v", "d", lag_days=4)  # usable from the Tuesday after the Friday
print(visible.dropna().head(2))
print(stocks_to_use(pd.Series([300.0, 330.0]), pd.Series([100.0, 110.0])).tolist())  # stocks over use
```

**Positioning, downloaded.** `commodities-quant fetch-data cot` stores the CFTC report of every product with a `cftc` code
(free, no key) in `data/exogenous/`. Each value keeps the first day it could be used: the day after its release, which
is normally the Friday after the Tuesday it describes, and weeks later around a government shutdown. Two backtest signals
read the store. The literature disagrees on their sign, so `flip=True` (`--flip`) trades the opposite one:

```python
cot = services.cot_frame(settings)  # the shipped extract: six products since 2006
print(cot[["report_date", "code", "prod_long", "prod_short", "release_date"]].tail(2))
run = services.backtest_run(settings, "hedging", ["ZS"])
opposite = services.backtest_run(settings, "hedging", ["ZS"], flip=True)
print(round(run.stats.sharpe, 2), round(opposite.stats.sharpe, 2))  # two years: not enough to choose a sign
```

![The COT signal during the 2025 shutdown](docs/img/public_cot_shutdown.png)

*With the real release dates the signal goes silent during the shutdown; a fixed lag trades on reports nobody had (seed
data; notebook 17).*

**Weather, downloaded.** `fetch-data weather` stores the daily temperature and rain of groups of places (NASA POWER, no key)
and `fetch-data enso` NOAA's Oceanic Nino Index. For a window of $w$ days and $Y$ earlier years the anomaly is
$a_t = S_t - \frac{1}{Y}\sum_{k=1}^{Y} S_{t-k\,\text{years}}$ with $S_t = \sum_{i<w} x_{t-i}$. Degree days are taken per place
before averaging. The groups are `us_grains`, `us_heating`, `br_soy` and `br_coffee`; `[weather.<group>]` in `config.toml`
replaces or adds one:

```python
soy = services.weather_run(settings, "br_soy", window=30, years=10)  # the shipped extract: since 1981
print(soy.frame[["rain", "rain_anomaly", "available"]].tail(3).round(1))
print(services.enso_frame(settings).tail(3))  # regime: +1 El Nino, -1 La Nina, once confirmed
```

![Rain in the Brazilian soybean belt](docs/img/public_br_soy_rain.png)

*Thirty-day rain against the ten years before (seed data; notebook 17).*

**Stocks, downloaded.** `fetch-data eia` stores the weekly US stocks of crude, gasoline, distillates and natural gas. It needs a
free key ([chapter 16](#16-keys-and-accounts)). `services.inventory_run(settings)` and `commodities-quant inventories` compare each
week with the same week in the five years before; the backtest signal `inventory` is
$-(x_t-\bar x_t)/\bar x_t$ with $\bar x_t$ that mean, so low stocks give a long position in `CL`, `RB`, `HO` and `NG`.

**Regimes and predictions, on stored data.** `services.regime_run` fits the hidden Markov model and the CUSUM to a stored
root or spread; `services.ml_run` fits the walk-forward ridge to several together, optionally with stored features
(`carry`, `hedging`, `speculative`, `inventory`). The window is 756 rows, or half of a short history, and the note says so.
Only out-of-sample rows are scored. The backtest signal `ml` trades those predictions and stays flat before the first
one:

```python
reg = services.regime_run(settings, "ZS")
print(reg.note)
print(reg.states.round(2))  # per state: mean and volatility a year, expected days, share in and out of sample
ml = services.ml_run(settings, ["ZS"], features=["hedging"])
print(ml.first_prediction, round(ml.result.ic, 3), ml.latest.round(2).to_dict())
```

![Regimes in and out of sample](docs/img/models_regime_out_of_sample.png)

*The filter follows planted spells, also on rows it was not fitted on (synthetic, seeded; notebook 18).*

On the command line the same factors are backtest signals: `commodities-quant backtest trend ZS ZM CL`.

![Three curve factors per root](docs/img/signals_curve_factors.png)

*Slope, curvature and whole-curve carry of the shipped roots (seed data; notebook 11).*

![A Carver trend ensemble](docs/img/signals_trend_ensemble.png)

*A trending asset: four rules, their capped average and the diversification multiplier (synthetic, seeded).*

![HMM regime filter](docs/img/signals_hmm_regime.png)

*A filtered two-state HMM finds the stressed spells without looking ahead (synthetic, seeded).*

## 8. Portfolio construction

**Context.** A per-asset volatility target ignores correlation: ten correlated energy contracts are one bet. Portfolio
construction sizes the book, not each asset, trades only when the target moves enough to matter, and respects gross and
margin limits.

**Theory.** The Ledoit-Wolf estimator shrinks the sample covariance $S$ towards a scaled identity,
$\hat\Sigma = (1-\delta)\,S + \delta\,\mu I$, with the shrinkage $\delta\in[0,1]$ chosen to minimise the expected
squared error. *Risk parity* finds weights with equal risk contributions,
$w_i\,(\Sigma w)_i = w_j\,(\Sigma w)_j$; *hierarchical risk parity* clusters the assets on the distance
$d_{ij}=\sqrt{(1-\rho_{ij})/2}$ and splits the weight by inverse cluster variance. A *no-trade band* of half-width
$b$ holds the position while the target stays within $\pm b$ of it. Under the square-root impact law a trade of size
$q$ costs $y\,\sigma\sqrt{|q|\,C/\mathrm{ADV}}$ per unit, so capacity is the capital $C$ at which the Sharpe falls to
half.

```python
from commodities_quant.portfolio import buffer, covariance_at, hrp, ledoit_wolf, portfolio_positions, risk_parity
from commodities_quant.signals import momentum, ts_sign

x = sim.pnl.dropna().to_numpy()
cov, delta = ledoit_wolf(x)  # covariance and its shrinkage
print(f"Ledoit-Wolf shrinkage {delta:.2f}")
cov_t = covariance_at(sim, row=len(sim.pnl) - 1, window=252)  # frame, correlation shrunk, point in time
print(pd.DataFrame({"risk_parity": risk_parity(cov_t), "hrp": hrp(cov_t)}).round(3))

signal = ts_sign(momentum(sim, 126, 21))
book = portfolio_positions(signal, sim, method="risk_parity", target=0.10, window=252, step=21)  # book-level target
banded = buffer(book, band=0.20)  # hold inside +-20 % of the target
print(
    "trading days:",
    int((book.diff().abs().sum(axis=1) > 0).sum()),
    "->",
    int((banded.diff().abs().sum(axis=1) > 0).sum()),
)

run = services.backtest_run(
    settings, "momentum", roots, lookback=126, skip=21, sizing="risk_parity", buffer=0.2, max_gross=3.0
)
print(f"book-level sizing: Sharpe {run.stats.sharpe:.2f}, turnover {run.stats.turnover:.1f} a year")
```

![Shrinking the covariance](docs/img/portfolio_shrinkage.png)

*Shrinkage cuts the covariance error and keeps a minimum-variance book near the optimum (synthetic, seeded; notebook 12).*

![Risk parity and HRP](docs/img/portfolio_risk_parity_hrp.png)

*Risk parity equalises assets, HRP balances clusters: the five-name sector still carries most risk, but less.*

![A book that holds its target](docs/img/portfolio_vol_target.png)

*The per-asset rule undershoots the target and drifts with correlation; the book sizing holds 10 %.*

![No-trade bands](docs/img/portfolio_no_trade_band.png)

*A band costs a little signal and saves a lot of trading: the net Sharpe rises.*

## 9. Execution realism and paper accounts

**Context.** A flat 2 bp cost flatters fast signals and illiquid contracts. Execution realism lets the cost follow
liquidity, spreads a roll over several days, treats limit-locked days as untradable and converts a contract quoted in
another currency (the B3 contracts) into the reporting currency. With no inputs given, nothing changes.

**Theory.** The cost per unit traded is the base cost scaled by a liquidity multiplier plus slippage proportional to
volatility,

$$ c_t = c_0 \cdot \operatorname{clip}\!\left[\left(\frac{V^{\mathrm{ref}}_t}{V_t}\right)^{\alpha},\, 0.25,\, 4\right] + \kappa\,\hat\sigma_t , $$

with the reference volume $V^{\mathrm{ref}}$ an expanding median (so a thin day costs more, a thick day less, never more
than 4 times). A return in a foreign currency becomes $(1 + r)\,\dfrac{X_t}{X_{t-1}} - 1$ with $X$ the price of one
unit of that currency in the base currency.

```python
from commodities_quant.execution import (
    executable_positions,
    execution_costs,
    fx_adjust,
    limit_locked,
    lock_positions,
)

rng = np.random.default_rng(0)
volume = pd.DataFrame(rng.lognormal(10, 0.5, sim.pnl.shape), index=sim.pnl.index, columns=sim.pnl.columns)
base = {a: 2e-4 for a in sim.pnl.columns}
flat = execution_costs(sim, base)  # no volume: the base cost
liquid = execution_costs(sim, base, volume=volume, slip_sigma=0.02)  # follows volume, plus slippage
print(f"cost per unit traded: flat {flat.stack().mean():.2e}, liquidity-aware {liquid.stack().mean():.2e}")

locked = limit_locked(sim, 0.03)  # rows where the move reached a 3 % limit: no order fills there
safe = lock_positions(book, locked, traded=sim.traded)  # keep the last tradable position on those rows
print("limit-locked rows:", int(locked.to_numpy().sum()))
capped = executable_positions(book, sim, locked, max_gross=1.5)  # the same, and the open assets stay inside a 1.5x book
print(f"largest gross exposure: {capped.abs().sum(axis=1).max():.2f}")

fx = pd.Series(0.26 * np.cumprod(1 + rng.normal(0, 0.007, len(sim.pnl))), index=sim.pnl.index)  # USD per BRL
usd = fx_adjust(sim, {"BRL": fx}, {"E1": "BRL"})  # E1 is quoted in reais
print(
    "cumulative return of E1: local",
    round(float(sim.pnl["E1"].sum()), 3),
    "| in USD",
    round(float(usd.pnl["E1"].sum()), 3),
)

slow = services.backtest_run(settings, "momentum", roots, lookback=126, skip=21, roll_days=3, slip_sigma=0.02)
print(f"through the service (roll spread over 3 days, slippage 0.02 sigma): net Sharpe {slow.stats.sharpe:.2f}")
```

![Cost as a function of liquidity](docs/img/execution_liquidity_cost.png)

*The base cost is multiplied on thin days, bounded at 4x (synthetic, seeded; notebook 13).*

![Spreading the roll](docs/img/execution_roll_spreading.png)

*The roll is dear on the thinnest day: spreading it, and trading it as a spread, cuts the cost.*

### A paper account

**Context.** A backtest says whether an idea was good. A paper account says what to hold tonight: whole contracts, orders
filled at the next settlement, costs, limits and a drawdown stop. No order leaves the computer.

**Theory.** With equity $E_t$, target weight $w_{i,t}$, price $P_{i,t}$ and US\$ per point $m_i$, the target is
$q_{i,t} = \mathrm{round}(w_{i,t} E_t / (P_{i,t} m_i))$ contracts, cut so that $|q_i P_i m_i| \le 0.4\,E$ for each product
and $\sum_i |q_i P_i m_i| \le 2E$. The order $q_{i,t} - q_{i,t-1}$ is filled at the settlement of $t+1$. Once
$E_t \le 0.8 \max_{s \le t} E_s$, orders can only make positions smaller. All these numbers are in `[parameters.paper]`.

```python
import datetime as dt
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

folder = Path(tempfile.mkdtemp())  # normally data/paper/<account>/, ignored by git
store = replace(settings, data_dir=folder)
store.history_path("ZS").parent.mkdir(parents=True)
shutil.copy(settings.history_path("ZS"), store.history_path("ZS"))

services.paper_init(store, "beans", "momentum", ["ZS"], start=dt.date(2025, 1, 2), options={"lookback": 126})
added = services.paper_run(store, "beans")  # every stored day the account has not seen; again: nothing
status = services.paper_status(store, "beans")
print(added.days, "days to", status.account.through, "| equity", round(status.account.state.equity))
print(status.ledgers["fills"].tail(3))
print([(o.contract, o.quantity) for o in status.account.state.orders])  # to do in the next session
shutil.rmtree(folder)
```

An account freezes its signal, its parameters and the facts of its products (contract size, unit, expiry and roll
rules) when it is opened: a later change of `config.toml` does not touch it. The limits hold for what is decided; prices
can take the book past them until the next decision. Fetch every root often enough: a position in a contract that
expired without prices is closed at the last one known, with a warning. **The stop is not a floor**: it forbids new risk, it does not sell what the signal still wants to hold. In
notebook 19 it changes the largest fall by less than one point.

![What frictions take](docs/img/paper_frictions.png)

*Filling a day later spreads the result without a direction; the costs are certain (synthetic, seeded; notebook 19).*

## 10. Options: Black-76, surfaces and beyond

**Context.** Options on futures are priced with Black-76 (European, positive prices). Real markets need more: negative
prices (WTI in April 2020) need a normal model, American exercise (CBOT grains, many energy options) needs an
early-exercise premium, and a quoted smile needs an arbitrage-aware fit. Implied vols and surfaces come from quotes
you supply (`QUOTE_COLUMNS`: date, underlying, contract, expiry, strike, kind, price).

**Theory.** Black-76 for a call with forward $F$, strike $K$, maturity $T$, volatility $\sigma$ and rate $r$:

$$ C = e^{-rT}\big[F\,\Phi(d_1) - K\,\Phi(d_2)\big],\qquad d_{1,2} = \frac{\ln(F/K) \pm \tfrac12\sigma^2 T}{\sigma\sqrt T}. $$

Bachelier (arithmetic) uses a volatility in price units, $C = e^{-rT}\big[(F-K)\,\Phi(d) + \sigma\sqrt T\,\varphi(d)\big]$
with $d = (F-K)/(\sigma\sqrt T)$, valid for $F, K \le 0$. The Barone-Adesi-Whaley approximation adds to the European
value an early-exercise premium $A\,(F/F^{*})^{q}$ above a critical price $F^{*}$. Bjerksund and Stensland (2002) value a
simple rule instead: exercise when the future touches one flat trigger in the first 61.8 % of the life, another one after
that. The best rule is worth at least as much, so their price is a **lower bound: it may underprice, never overprice**
(against a tree, within 20 % of the money: at most 0.16 % of the strike up to half a year, 0.21 % up to one year, 0.73 % up to
three; deep in the money up to about 3.2 % of the price at a vol of 60 % and three years). Barone-Adesi-Whaley errs less on
average up to about two years, Bjerksund-Stensland is usually closer at three. Greeks of the American models are central differences. The raw SVI smile in total
variance $w = \sigma^2 T$ is

$$ w(k) = a + b\left[\rho\,(k - m) + \sqrt{(k-m)^2 + s^2}\right],\qquad k=\ln(K/F), $$

with no butterfly arbitrage iff the density factor $g(k) \ge 0$. SABR starts from a model of the future,
$dF = a F^{\beta} dW$, $da = \nu a\, dZ$, $dW\,dZ = \rho\, dt$, $a_0 = \alpha$; the formula of Hagan et al. (2002) turns
$(\alpha, \beta, \rho, \nu)$ into implied vols. Fix $\beta$ yourself: one expiry cannot tell it from $\rho$. The formula is an
expansion and can fail the density test far from the money, so `sabr_fit` checks beyond the quoted strikes and lists the
strikes that fail. Quotes close to the money say little about $\rho$ and $\nu$: if the search stops before it settles, the
`note` says so. A delta-hedged position earns, to second order,
$\tfrac12\,\Gamma F^2\,(\Delta \ln F^2 - \sigma^2\Delta t)$: gamma earns realised variance and pays the implied variance
through theta.

```python
from commodities_quant.option_models import (
    american_tree,
    baw_price,
    bachelier_implied_vol,
    bachelier_price,
    bjs_price,
    delta_hedged_pnl,
    option_vol,
    price_option,
    sabr_fit,
    sabr_vol,
    svi_butterfly,
    svi_fit,
)
from commodities_quant.options import black76_greeks, black76_price, implied_vol, implied_vols
from commodities_quant.surface import vol_surface

print(round(float(black76_price(19.0, 19.0, 0.75, 0.28, 0.10)), 4))  # 1.7011, Haug's example
print(black76_greeks(19.0, 19.0, 0.75, 0.28, 0.10)["delta"].round(4))

put = bachelier_price(-5.0, -5.0, 0.5, 8.0, 0.0, False)  # a put on a negative forward: Black-76 cannot price it
print(round(float(put), 3), round(float(bachelier_implied_vol(put, -5.0, -5.0, 0.5, 0.0, False)), 3))

american = baw_price(20.0, 24.0, 1.0, 0.30, 0.05, False)  # American put on a future
european = black76_price(20.0, 24.0, 1.0, 0.30, 0.05, False)
tree = american_tree(20.0, 24.0, 1.0, 0.30, 0.05, False, steps=500)
print(f"early-exercise premium {american - european:.3f}; BAW {american:.3f} against a tree {tree:.3f}")
print(f"Bjerksund-Stensland {bjs_price(20.0, 24.0, 1.0, 0.30, 0.05, False):.3f}: a lower bound")

value = price_option(20.0, 24.0, 1.0, 0.30, 0.05, False, style="american", greeks=True)  # any model, one call
assert value.greeks is not None
print(value.model, round(value.price, 3), {name: round(g, 3) for name, g in value.greeks.items()})
print("implied vol:", round(option_vol(value.price, 20.0, 24.0, 1.0, 0.05, False, model="baw"), 4))

k = np.linspace(-0.4, 0.4, 17)
w = (0.04 + 0.10 * (0.3 * (k - 0.0) + np.sqrt((k - 0.0) ** 2 + 0.1**2))) * 1.0  # a planted SVI smile, T = 1
fit = svi_fit(k, w)
print(f"SVI fit rmse {fit.rmse:.1e}, butterfly-free: {fit.butterfly_ok}, min g {svi_butterfly(fit.params):.3f}")

sabr_k = np.linspace(50.0, 200.0, 13)
smile = sabr_vol(100.0, sabr_k, 5.0, 0.28, 1.0, -0.3, 0.9)  # five years and a high vol of vol
sabr = sabr_fit(100.0, sabr_k, 5.0, smile, beta=1.0)
print(f"SABR rho {sabr.params.rho:.2f}, nu {sabr.params.nu:.2f}, butterfly-free: {sabr.butterfly_ok}; {sabr.note}")

fwd, expiry = 19.0, pd.Timestamp("2027-03-19")
strikes = np.array([17.0, 18.0, 19.0, 20.0, 21.0])
vols_true = 0.28 + 0.1 * np.log(strikes / fwd) ** 2 * 10
quotes = pd.DataFrame(
    {
        "base_date": pd.Timestamp("2026-12-07"),
        "underlying": "ZS",
        "contract": "ZSH27",
        "expiry": expiry,
        "strike": strikes,
        "kind": "C",
        "price": black76_price(fwd, strikes, 0.28, vols_true, 0.0),
        "forward": fwd,
    }
)
ivs = services.quotes_with_vols(settings, quotes, rate=0.0)  # + T, k, iv, otm
print(ivs[["strike", "iv"]].round(4).to_string(index=False))
surface = services.surface_from_quotes(settings, quotes, rate=0.0)
print(
    "surface vol at the money:", round(float(surface.vol(0.0, 0.28)), 4), "| arbitrage rows:", len(surface.arbitrage())
)
```

`commodities-quant price-option --forward 20 --strike 24 --years 1 --rate 0.05 --vol 0.3 --put --style american` prints the
price and the Greeks; `--price 4.6` instead of `--vol` solves for the implied vol. POST `/v1/options/price` takes the same
`model` (`black76`, `bachelier`, `baw`, `bjs`, `tree`) and `style` (`european`, `american`); a pair that contradicts itself,
such as `black76` and `american`, is refused. For prices at or below zero use `bachelier`, and `sabr_fit(..., beta=0.0,
normal=True)` for the smile. `commodities-quant iv chain.csv` writes implied vols to `data/options/`.

**American quotes.** CBOT grain options are American, and Black-76 reads their right to exercise early as extra volatility.
`commodities-quant iv chain.csv --model baw` (or `bjs`, `tree`) reads the quotes as American; so do `model=` in
`quotes_with_vols` and `surface_from_quotes`, the field `model` of the API, and `model` in `[parameters.iv]`. At a rate of
5 % and one year, Black-76 is up to 3.2 vol points too high in the money and 0.3 out of the money (synthetic, notebook 14).
Surfaces use the out-of-the-money quotes, so they change less.

![Bachelier prices below zero](docs/img/options_bachelier.png)

*Bachelier prices below zero while the lognormal vol it implies explodes near zero (synthetic, seeded; notebook 14).*

![American put premium](docs/img/options_american_put.png)

*The American premium on a futures put grows with the rate and the depth.*

![SVI smiles](docs/img/options_svi_smiles.png)

*Four expiries of noisy quotes and their SVI slices.*

![Delta-hedged P&L](docs/img/options_hedged_pnl.png)

*A delta-hedged long call: gamma earns, theta pays, and the sign follows realised minus implied variance.*

![Implied-volatility surface and risk](docs/img/vold_and_risk.png)

*Top: an implied-volatility surface recovered from Black-76 prices. Bottom: the one-day P&L of a short-option book with
its 99 % VaR by three methods (synthetic, seeded; notebook 09).*

## 11. Risk: VaR, ES and the tails

**Context.** `risk_run` values a book of futures and options in full (options are revalued, not approximated) with
historical, delta-normal and Gaussian Monte Carlo VaR and ES. Commodity returns have volatility clusters and fat tails,
so those methods are too low after a calm spell and too high after a storm. `tail_risk_run` adds tail models that
follow the current volatility and the shape of the tail, and tests that say whether a VaR model is any good.

**Theory.** With losses $L$ positive, $\mathrm{VaR}_\alpha$ is the $\alpha$-quantile of $L$ and
$\mathrm{ES}_\alpha = \mathbb{E}[L \mid L \ge \mathrm{VaR}_\alpha]$. A GARCH(1,1) filters the volatility,

$$ r_t = \mu + \sigma_t z_t,\qquad \sigma_t^2 = \omega + \alpha\,(r_{t-1}-\mu)^2 + \beta\,\sigma_{t-1}^2 , $$

and *filtered historical simulation* bootstraps the standardised residuals $z_t$ through the fitted recursion from
today's $\sigma$. *Peaks over threshold* fits the excesses over a threshold $u$ with a generalised Pareto
(shape $\xi$, scale $\beta$) and extrapolates (McNeil and Frey):

$$ \mathrm{VaR}_\alpha = u + \frac{\beta}{\xi}\left[\left(\frac{n}{N_u}(1-\alpha)\right)^{-\xi} - 1\right],\qquad
\mathrm{ES}_\alpha = \frac{\mathrm{VaR}_\alpha}{1-\xi} + \frac{\beta - \xi u}{1-\xi}. $$

The filtered simulation takes its tail from past residuals. The *Student-t GARCH* states it instead: $z_t$ follows a t with
$\nu$ degrees of freedom scaled to unit variance, so with $q$ the $\alpha$-quantile of the t and $\hat\sigma$ the forecast for
the next day,

$$ \mathrm{VaR}_\alpha = -\mu + \hat\sigma\sqrt{\tfrac{\nu-2}{\nu}}\;q . $$

For several markets, *constant conditional correlation* joins the volatility forecasts $D$ of the single fits with the
correlation $R$ of their residuals: $H = D R D$.

*Kupiec's test* asks whether the number of VaR exceptions $x$ in $n$ days fits the level $p = 1-\alpha$,
$\mathrm{LR}_{uc} = -2\ln\!\big[(1-p)^{n-x}p^{x}\big] + 2\ln\!\big[(1-x/n)^{n-x}(x/n)^{x}\big] \sim \chi^2_1$;
*Christoffersen's* test asks whether an exception is more likely right after another, $\chi^2_1$; their sum tests both
($\chi^2_2$). Risk *contributions* are the Euler decomposition $\mathrm{RC}_i = w_i(\Sigma w)_i/\sigma_p$, which adds up
to the portfolio volatility.

```python
from commodities_quant.risk_models import (
    christoffersen_independence,
    evt_var,
    fhs_var,
    garch_fit,
    kupiec_pof,
    risk_contributions,
    rolling_var,
    shock_stress,
    var_exceptions,
)

# a soybean future and a put on it, valued in full (an option needs strike, expiry and `vol`; quantity in bushels)
portfolio = pd.DataFrame(
    {
        "underlying": ["ZS", "ZS"],
        "kind": ["F", "P"],
        "strike": [np.nan, 1200.0],
        "expiry": [pd.NaT, pd.Timestamp("2027-03-12")],
        "quantity": [50_000.0, 100_000.0],
        "forward": [1254.75, 1254.75],  # bushels; forward in USc/bu
        "vol": [np.nan, 0.20],
    }
)
report = services.risk_run(settings, portfolio, methods="all", level=0.99, window=250, paths=20_000)
for res in report.results:
    print(f"{res.method:>10}: VaR {res.var:,.0f}, ES {res.es:,.0f} {res.currency}  {res.note}")

tail = services.tail_risk_run(settings, ["ZS"], weights={"ZS": 1.0}, level=0.99, sims=2000)
for res in tail.results:
    print(f"{res.method:>10}: VaR {res.var:.2%}, ES {res.es:.2%}")

# the models on a return series you supply (generated here: GARCH with fat tails)
rng = np.random.default_rng(1)
z = rng.standard_t(5, 3000) / np.sqrt(5 / 3)
r, s2 = np.empty(3000), 4e-6 / 0.02
for t in range(3000):
    r[t] = np.sqrt(s2) * z[t]
    s2 = 4e-6 + 0.10 * r[t] ** 2 + 0.88 * s2
series = pd.Series(r, index=pd.bdate_range("2012-01-02", periods=3000))
fit = garch_fit(series.to_numpy())
print(f"GARCH persistence {fit.alpha + fit.beta:.3f}")
print(
    "FHS  :",
    round(fhs_var(series.to_numpy(), 0.99, 1, 5000).var, 4),
    "| EVT:",
    round(evt_var(series.to_numpy(), 0.995).var, 4),
)
var = rolling_var(series, "fhs", 0.99, window=750, refit=63)  # point-in-time: day t uses returns before t
ex = var_exceptions(series, var).iloc[750:]
print(
    "Kupiec p:",
    round(kupiec_pof(ex.to_numpy(), 0.99).pvalue, 3),
    "| independence p:",
    round(christoffersen_independence(ex.to_numpy()).pvalue, 3),
)

cov = np.array([[0.0004, 0.0001], [0.0001, 0.0009]])
rc = risk_contributions(cov, np.array([0.6, 0.4]))
print(
    "risk shares:",
    rc.share.round(2),
    "| sum of contributions equals the volatility:",
    np.isclose(rc.contribution.sum(), rc.volatility),
)
print(shock_stress(pd.Series({"ZS": 1e6, "CL": 2e6}), {"CL": -0.4}).pnl)  # a hypothetical 40 % oil fall
```

Student-t shocks and the covariance of several markets, on the same generated series:

```python
from commodities_quant.risk_models import ccc_covariance, garch_t_var

fit_t = garch_fit(series, dist="t")
print(f"degrees of freedom {fit_t.nu:.1f}; log-likelihood gain over the normal {fit_t.loglik - fit.loglik:.0f}")
one, ten = garch_t_var(series, 0.99), garch_t_var(series, 0.99, horizon=10)  # one day: formula; ten: simulated
print(f"99 % VaR: one day {one.var:.2%}, ten days {ten.var:.2%}")

markets = pd.DataFrame({"A": series, "B": 0.5 * series + rng.normal(0, 0.01, len(series))})
print(ccc_covariance(markets))  # tomorrow's covariance; NaN days may differ between markets

tail_t = services.tail_risk_run(settings, ["ZS"], sims=2000, dist="t")  # adds the method `garch_t`
print({res.method: round(res.var, 4) for res in tail_t.results})
```

The t filter hardly moves `fhs`, whose shocks are the residuals either way; `garch_t` is the figure that uses $\nu$. With a
year or two of data $\nu$ is known roughly, so read it with the backtest. Correlations are constant in `ccc_covariance`: it
does not show them rising in a crisis.

Stress by *window* (`window_stress`, with the dates of `STRESS_WINDOWS`: 2008, 2020, the 2012 drought) uses your own
return history: a window the data does not cover is NaN with a note, never a guess. On the command line:
`commodities-quant risk book.csv` and `commodities-quant tail-risk ZS ZM --weights ZS=0.6,ZM=0.4` (`--dist t` for
Student-t shocks).

![A VaR that follows the volatility](docs/img/risk_filtered_var.png)

*The filtered VaR breathes with the volatility; the window VaR is nearly flat (synthetic, seeded; notebook 15).*

![The fitted Student-t tail](docs/img/risk_student_t.png)

*Left: beyond two sigma the losses leave the normal curve and follow the fitted t. Right: VaR with a normal quantile (grey)
is exceeded too often (synthetic, seeded; notebook 15).*

![Backtest of four VaR methods](docs/img/risk_var_backtest.png)

*Exceptions against the expected number, and the Kupiec and Christoffersen p-values, for four methods.*

![The Pareto tail](docs/img/risk_evt_tail.png)

*A Pareto curve through the exceedances, and the VaR by level against the truth.*

![Risk share against capital share](docs/img/risk_contributions.png)

*Energy is half the money and most of the risk.*

## 12. Relationships: lead-lag, unit roots, cointegration

**Context.** Which market moves first, is a series a random walk, and do two prices share a long-run relation (a
spread that mean-reverts)? These services need the `stats` extra for some tests.

**Theory.** *Lead-lag* uses the cross-correlation of prewhitened returns, $\rho_{xy}(k)=\operatorname{corr}(x_{t-k}, y_t)$,
with the Hayashi-Yoshida estimator for asynchronous data and a Granger test. A *unit-root* test (ADF, DF-GLS,
Phillips-Perron, KPSS, Zivot-Andrews) asks whether $\Delta y_t = \mu + \gamma y_{t-1} + \sum_i \phi_i \Delta y_{t-i} + \varepsilon_t$
has $\gamma = 0$. *Cointegration* (Johansen, with bootstrap p-values) finds a vector $\beta$ such that $\beta^\top y_t$ is
stationary; the spread's *half-life* is $\ln 2 / (-\ln \phi)$ for an AR(1) coefficient $\phi$.

```python
rel, skipped = services.relationship_series(settings, ["ZS", "ZM"], kind="returns")
print(rel.shape, "dates x assets; skipped:", skipped)

ll = services.leadlag_run(settings, "ZS", "ZM", max_lag=5)
print(
    ll.n,
    "rows; best lag",
    ll.ccf.best_lag,
    f"(corr {ll.ccf.best_corr:+.2f}, Sidak p {ll.ccf.pvalue:.3f}); positive lag: ZS leads",
)

ur = services.unitroot_run(settings, "ZS", on="levels")
print(ur.verdict)

co = services.coint_run(settings, ["CL", "HO"], bootstrap=99)  # the shipped roots overlap on few dates: a thin sample
print("Johansen rank:", co.johansen.rank, "| trace statistics:", co.johansen.trace.round(1))
```

![Lead-lag matrix](docs/img/lags.png)

*"Row leads column by k sessions", keeping only pairs whose Sidak p-value is below 1 % (synthetic, seeded; notebook 09).*

## 13. Seasonality of series and of curves

**Context.** `deseason_run` removes a calendar-time seasonal from a stored series and tests whether seasonality is
there at all; `curve_season_run` estimates a seasonal premium *by delivery month* from every contract of the curve, not
only the front.

**Theory.** The harmonic seasonal is a Fourier regression in calendar time (so holidays and gaps do not move the
phase), $s_t = \sum_{j=1}^{H}\big[a_j\cos(2\pi j\,\tau_t) + b_j\sin(2\pi j\,\tau_t)\big]$ with $\tau_t$ the year fraction.
The curve premium for delivery month $m$ is the mean difference of the log price of contracts delivering in $m$ from
the curve's average.

```python
from commodities_quant.deseasonalize import harmonic_seasonal

ds = services.deseason_run(settings, "ZS", method="harmonic", harmonics=2)  # a stored series
print("shipped ZS:", ds.verdict, "(about a year is too short to call a seasonal)")

rng = np.random.default_rng(3)  # a generated series with a planted seasonal: amplitude 0.10 peak to trough
dates = pd.bdate_range("2019-01-02", periods=1500)
year = dates.day_of_year.to_numpy() / 365.25
level = pd.Series(np.cumsum(rng.normal(0, 0.01, 1500)) + 0.05 * np.sin(2 * np.pi * year), index=dates)
fit = harmonic_seasonal(level, harmonics=1)
print(
    f"found amplitude {float(fit.amplitude.iloc[0]):.3f} (planted 0.100), R2 of the differences {float(fit.r2.iloc[0]):.3f}"
)
cs = services.curve_season_run(settings, "ZS", basis="months")
print(cs.premium.head(3).round(4).to_dict("records"), "| dates used", cs.dates_used)
```

![A seasonal inside a random walk](docs/img/seanonal.png)

*A seasonal hidden in a random walk, found in calendar time despite holes (synthetic, seeded; notebook 09).*

## 14. Data infrastructure: revisions and survivorship

**Context.** Two ways a backtest quietly sees the future. A figure that is *revised* after release (stocks,
production, balance-sheet estimates) read from a database shows the settled value on the day of the first release.
A *universe* built from today's roots leaves out the contracts that were delisted, so the past looks better than it was.
Both work on files you bring; nothing is downloaded.

**Theory.** For a vintage table of rows $(\text{observed } o,\ \text{published } v,\ x)$, the point-in-time value on
day $d$ is $x(o^*, v^*)$ with $o^* = \max\{o : v \le d\}$ and $v^* = \max\{v \le d : \text{observation } o^*\}$. The
look-ahead gap is $x^{\text{final}}(o^*) - x^{\text{pit}}_d$, and the *revision bias* is the mean of last minus first
vintage with $t = \bar\rho\,/\,(s_\rho/\sqrt n)$. A universe has one row per listing spell; a root is tradable from
$\text{listed} + \text{lag}$ sessions until its delisting day. Positions are held from the previous close, so a root
delisted on day $D$ earns day $D$'s return. The survivorship bias in year $y$ is
$\sum_{t\in y}\bar r^{\text{survivors}}_t - \sum_{t\in y}\bar r^{\text{tradable}}_t$; `mean_bias` is the same difference per session,
times 252, so that a partial first or last year weighs by its sessions.

```python
from commodities_quant.universe import apply_membership, load_universe, members, membership, survivors
from commodities_quant.vintages import as_of, load_vintages, lookahead_gap, pit_series, revision_stats

vint = pd.DataFrame(
    {
        "observed": ["2026-01-31", "2026-01-31", "2026-02-28", "2026-02-28"],
        "vintage": ["2026-02-15", "2026-03-15", "2026-03-15", "2026-04-15"],
        "value": [100.0, 104.0, 110.0, 108.0],
    }
)
run = services.vintage_run(vint, when="2026-03-20")  # a file path works the same
print(
    run.known.tolist(),
    "| mean revision",
    run.stats.mean,
    "over",
    run.stats.n,
    "observations (the t-statistic needs more)",
)
print(run.stats.table)  # first and last value of each observation
days = pd.DatetimeIndex(["2026-02-16", "2026-03-16", "2026-04-20"])
print(lookahead_gap(load_vintages(vint), days).round(1))  # pit, first release, final, gap = final - pit

uni = pd.DataFrame(
    {
        "root": ["ZS", "ZM", "ZL"],
        "listed": [None, None, "2026-06-01"],
        "delisted": [None, "2026-10-01", None],
        "reason": ["", "stopped trading", ""],
    }
)
ur = services.universe_run(uni, settings=settings, roots=["ZS", "ZM", "ZL"], when="2026-11-01", lag=1)
print("tradable:", ur.members, "| still listed:", ur.survivors)
print(ur.bias.table.round(4))  # survivors-only against tradable at the time, by year
grid = membership(load_universe(uni), pd.bdate_range("2026-05-25", periods=10), lag=1)  # date x root booleans
```

![The point-in-time series](docs/img/infra_point_in_time.png)

*The point-in-time series steps on each release and again on each revision (synthetic, seeded; notebook 16).*

![Settled values against point in time](docs/img/infra_naive_vs_pit.png)

*The same strategy on settled values and on what was known at the time.*

![Universe membership](docs/img/infra_universe_membership.png)

*Blue: tradable. A root can leave, come back or join late.*

![Survivorship bias](docs/img/infra_survivorship_bias.png)

*Survivors look better in the years a delisted root was still trading.*

## 15. Command line and HTTP API map

Every service has a command; most have a route. The CLI prints boxed tables on a terminal and plain Markdown when piped.

| Service | Command | HTTP route |
|---|---|---|
| `instruments_table`, `spreads_table` | `instruments`, `spreads` | GET `/v1/instruments`, `/v1/spreads` |
| `stored_history`, `history`, `curve` | `show`, `fetch`, `backfill` | GET `/v1/history/{root}`, `/v1/curves/{root}` |
| `continuous`, `carry` | `continuous`, `carry` | GET `/v1/continuous/{root}`, `/v1/carry/{root}` |
| `spread` | `spread` | GET `/v1/spreads/{name}/series` |
| `seasonal` | `seasonal` | GET `/v1/seasonal/{target}` |
| `backtest_run` | `backtest` | POST `/v1/backtest` |
| `regime_run`, `ml_run` | `regime`, `ml` | POST `/v1/regime`, `/v1/ml` |
| `paper_init`, `paper_run`, `paper_status`, `paper_resume` | `paper init`, `run`, `status`, `orders`, `resume` | (none: it writes state) |
| `sweep_run` | `sweep` | POST `/v1/sweep` |
| `validate_run` | `validate` | POST `/v1/validate` |
| `quotes_with_vols`, `surface_from_quotes` | `iv` | POST `/v1/options/iv`, `/v1/options/surface` |
| (`option_models.price_option`, `option_vol`) | `price-option` | POST `/v1/options/price` (`model`, `style`) |
| `risk_run` | `risk` | POST `/v1/risk` |
| `tail_risk_run` | `tail-risk` | POST `/v1/risk/tail` |
| `fetch_public`, `cot_frame` | `fetch-data` | (none: it downloads) |
| `weather_run`, `enso_frame` | `weather` | (none) |
| `inventory_run` | `inventories` | (none) |
| `key_status` | `keys` | (none) |
| `vintage_run` | `vintages` | (none: it reads files) |
| `universe_run` | `universe` | (none: it reads files) |
| `leadlag_run` | `leadlag` | POST `/v1/leadlag` |
| `coint_run` | `coint` | POST `/v1/cointegration` |
| `unitroot_run` | `unitroot` | POST `/v1/unitroot` |
| `deseason_run` | `deseason` | POST `/v1/deseasonalize` |
| `curve_season_run` | `curve-season` | POST `/v1/curve-seasonality` |

`commodities-quant serve` starts the API on `127.0.0.1:8765` with interactive docs at `/docs`; `create_app(settings)`
returns the ASGI app (see notebook 06). Library-only features (portfolio, execution inputs other than the backtest
flags, smile fits and other option models beyond pricing, risk models, factor signals beyond the backtest) are used as in the
sections above.

## 16. Keys and accounts

Most data needs no key: Yahoo and B3 prices, CFTC positioning, NASA weather and the NOAA index. Two sources need one, and
one of them costs money:

| Variable | For | Cost |
|---|---|---|
| `EIA_API_KEY` | `fetch-data eia`: US oil and gas stocks | free |
| `DATABENTO_API_KEY` | `fetch --provider databento`: settlements since 2010 | **paid**, by download |

**Get the EIA key**

1. Open <https://www.eia.gov/opendata/register.php>.
2. Fill in your name and e-mail, accept the terms and send the form.
3. EIA sends the key by e-mail, a line of about 40 letters and digits. If it is not there after a few minutes, look in the
   spam folder.

**Get the Databento key**

1. Create an account at <https://databento.com/signup>. New accounts get a credit (US$ 125 for six months when this was
   written; the site has the current terms).
2. **Before anything else, set a monthly limit** in the portal, under Billing. Without one, spending has no ceiling on their
   side.
3. Open <https://databento.com/portal/keys> and copy the key: 32 characters that start with `db-`.
4. Install the client: `pip install "commodities-quant[databento]"` (in this repository, `uv sync --all-extras`).

**Store a key.** Keys are read from environment variables only, never from `config.toml`, and the package does not load
`.env` files. The commands below ask for the key, so it does not stay in the history of the terminal. Never commit a
key, send it in a chat or put it in a notebook.

Windows (PowerShell), for your user, from the next terminal on:

```powershell
[Environment]::SetEnvironmentVariable("EIA_API_KEY", (Read-Host "EIA key"), "User")
```

Without a terminal: Start menu, "Edit environment variables for your account", New, name `EIA_API_KEY`. For Databento, do
the same with the name `DATABENTO_API_KEY`.

Linux and macOS, for the current terminal:

```bash
read -rs EIA_API_KEY && export EIA_API_KEY
```

To keep it, add `export EIA_API_KEY=...` to `~/.profile` with an editor and run `chmod 600 ~/.profile`.

**Check.** Open a new terminal. `keys` says `set` or `missing` and never shows the value:

```bash
commodities-quant keys
commodities-quant fetch-data eia
commodities-quant inventories
```

**Buy the first history.** Ask the price, then buy. Above the limit nothing is bought:

```bash
commodities-quant fetch ZS --provider databento --start 2010-06-07 --dry-run
commodities-quant fetch ZS --provider databento --start 2010-06-07
commodities-quant --source databento show ZS
```

The limit is US$ 5 per download. Change it for one call with `--max-usd`, or for good in `config.toml`:

```toml
[parameters.databento]
max_usd = 5.0
```

The files received stay in `data/vendor/databento/raw/` and are never bought twice. Paid prices have their own store, out of
git; `--source databento`, `COMMODITIES_QUANT_SOURCE` or `data_source` in `config.toml` selects it. Choosing the
store never buys: a purchase needs `--provider databento`. The licence is yours:
do not commit or pass on the prices. The API refuses to serve them. If the command says that prices are many times the
free ones, stop and check the unit.

`HTTP 403` means that EIA refused the key, and `401` that Databento did: copy it again, without spaces. To
replace a leaked key, register again at EIA or delete it in the Databento portal, and store the new one.

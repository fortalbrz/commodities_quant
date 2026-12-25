# Future features

What the toolkit lacks next to the state of the art in commodity quant research and trading, ranked by how much each
item would change a result. This is a gap analysis made from the README, the [roadmap](roadmap.md) and the module
list (2026-12-20), not from a line-by-line code read: an item may already exist in part. Milestones in the roadmap
are the plan; this file is the backlog behind it.

## 1. Validation (the biggest gap) — done in 1.1.2 (`commodities_quant.validation`, `commodities-quant validate`)

`momentum_sweep` scans many lookback and skip pairs but applies no multiple-testing correction, so the best cell is
mostly selection luck.

- Deflated Sharpe ratio, probability of backtest overfitting (CSCV), White's reality check or Hansen's SPA, and the
  Harvey-Liu-Zhu t > 3 hurdle.
- Purged and embargoed walk-forward cross-validation.
- Bootstrap confidence intervals on Sharpe and drawdown.

## 2. Commodity-specific data and signals — done in 1.1.2 (offline: data enter as files; no fetchers)

Signals today are price-only (momentum, carry, value, seasonal). The literature's commodity factors also use:

- **Positioning:** CFTC COT, hedging pressure, speculative pressure.
- **Fundamentals:** EIA inventories, USDA WASDE, crop progress, stocks-to-use, report-day surprises.
- **Weather:** NOAA, degree days, ENSO.

All three have free sources. Factors that need no new data:

- Basis-momentum (Boons-Prado); curve slope and curvature as signals.
- Skewness and idiosyncratic-volatility factors.
- Carry along the whole curve rather than the front two contracts.

Also: trend ensembles with a forecast-diversification multiplier (Carver-style), regime detection (HMM,
change-point), machine learning with purged cross-validation.

**Done in 1.2.0:** regimes and the ML signal in the services, the CLI and the API (`regime`, `ml`, `backtest ml`). The
COT is fetched since 1.2.0 (`fetch-data cot`, signals `hedging` and `speculative`); temperature, rain and
ENSO too (`fetch-data weather`, `fetch-data enso`), and EIA stocks (`fetch-data eia`, free key). WASDE data enter as files you
supply: the USDA page refuses automated access.

## 3. Portfolio construction — done in 1.1.2 (`commodities_quant.portfolio`, `backtest --sizing / --buffer / --max-gross`)

Volatility targeting exists. Missing:

- Covariance shrinkage (Ledoit-Wolf); correlation-aware sizing; risk parity or hierarchical risk parity.
- Trade buffering (no-trade bands) to cut turnover.
- Margin and leverage limits, position limits, capacity and market-impact estimates.

## 4. Execution realism — done in 1.1.2 (`commodities_quant.execution`; intraday data stays out of scope)

Costs are a flat 2 bp today. Missing:

- Bid-ask and slippage models that vary by contract liquidity.
- Roll-day execution (spreading the roll over several days).
- Limit-up and limit-down handling; settlement versus close prices.
- Intraday data.
- BRL/USD effects for the B3 contracts.

**Not done:** intraday data. Slippage in the volatility warm-up and a limit lock together with `max_gross` were fixed
for 1.2.0.

## 5. Options — done in 1.1.2 (`commodities_quant.option_models`; SABR, Bjerksund-Stensland and the command in 1.2.0)

Black-76 is European and assumes positive prices.

- American pricing (Barone-Adesi-Whaley or Bjerksund-Stensland): CBOT grain and many energy options are American.
- A normal (Bachelier) model: WTI settled negative in April 2020.
- SVI or SABR surface fits with arbitrage-free constraints.
- Variance-risk-premium and skew strategies; delta-hedged P&L attribution.

SABR, Bjerksund-Stensland, American Greeks and implied vols, a `style` field on the API and the `price-option` command were
added for 1.2.0.

**Not done:** a smile fit free of arbitrage by construction (SVI and SABR fits measure and report it). The `iv` command and
the surfaces read quotes as European (Black-76). Known limits: BAW can miss a fine binomial tree by several percent on long,
high-carry options; Bjerksund-Stensland is a lower bound and may underprice, most near the exercise trigger.

## 6. Risk — done in 1.1.2 (`commodities_quant.risk_models`); Student-t and constant-correlation GARCH in 1.2.0

- Filtered historical simulation (GARCH) and extreme value theory for the tails.
- Stress scenarios (2008, 2020, drought years).
- VaR backtests (Kupiec, Christoffersen), if not already present.
- Factor-based risk attribution.

**Not done:** dynamic correlations (DCC GARCH): more parameters than one to two years of data support. `ccc_covariance` is
library only: no command or route. Deferred minor: a constant factor in `factor_attribution` splits the intercept.

## 7. Infrastructure — point-in-time revisions and the universe done in 1.1.2; the rest waits for the author

- Paid providers: Databento done in 1.2.0 (`fetch --provider databento`), not verified with a real key yet.
- Point-in-time handling of revised fundamentals.
- Paper trading: done in 1.2.0 (`paper`). Real orders need a broker and are not planned.
- A survivorship-aware universe; seed data longer than the current 1-2 years.

**Done:** vintage tables and the survivorship-aware universe (`commodities_quant.vintages`, `commodities_quant.universe`,
commands `vintages` and `universe`). **Not done:** no API route for either (a route that reads server paths is a risk
for no benefit); `survivorship_bias` averages partial first and last years.

## Still open

Everything left needs a decision or a resource only the author has:

- **Databento, first live run:** needs the author's key. Open until then: the price unit of each root, the settlement flags
  before November 2015, and whether ICE US (`KC`, `SB`) has settlements there.
- **Paper accounts:** spreads, products priced in reais (they need an FX series) and dated exchange limits are not covered.
- **Seed data longer than 1-2 years:** Databento gives it from 2010 for private use; the committed seed stays short.
- **Version label:** 1.1.2 was applied literally (the earlier releases were 0.1.0 and 0.1.1); if 0.1.2 was meant, it is
  a one-line change per file.

## Suggested order

Validation first, because it makes every later result credible. Then free positioning and fundamentals data with
basis-momentum and hedging-pressure signals. Then portfolio construction, then American and Bachelier options.
Sections 4 and 7 matter only if the toolkit is used to trade live.

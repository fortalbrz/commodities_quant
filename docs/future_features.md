# Future features

What the toolkit lacks next to the state of the art in commodity quant research and trading, ranked by how much each
item would change a result. This is a gap analysis made from the README, the [roadmap](roadmap.md) and the module
list (2026-12-20), not from a line-by-line code read: an item may already exist in part. Milestones in the roadmap
are the plan; this file is the backlog behind it.

## 1. Validation (the biggest gap) — done in 0.1.1 (`commodities_quant.validation`, `commodities-quant validate`)

`momentum_sweep` scans many lookback and skip pairs but applies no multiple-testing correction, so the best cell is
mostly selection luck.

- Deflated Sharpe ratio, probability of backtest overfitting (CSCV), White's reality check or Hansen's SPA, and the
  Harvey-Liu-Zhu t > 3 hurdle.
- Purged and embargoed walk-forward cross-validation.
- Bootstrap confidence intervals on Sharpe and drawdown.

## 2. Commodity-specific data and signals — done in 0.1.1 (offline: data enter as files; no fetchers)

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

## 3. Portfolio construction — done in 0.1.1 (`commodities_quant.portfolio`, `backtest --sizing / --buffer / --max-gross`)

Volatility targeting exists. Missing:

- Covariance shrinkage (Ledoit-Wolf); correlation-aware sizing; risk parity or hierarchical risk parity.
- Trade buffering (no-trade bands) to cut turnover.
- Margin and leverage limits, position limits, capacity and market-impact estimates.

## 4. Execution realism — done in 0.1.1 (`commodities_quant.execution`; intraday data stays out of scope)

Costs are a flat 2 bp today. Missing:

- Bid-ask and slippage models that vary by contract liquidity.
- Roll-day execution (spreading the roll over several days).
- Limit-up and limit-down handling; settlement versus close prices.
- Intraday data.
- BRL/USD effects for the B3 contracts.

## 5. Options — done in 0.1.1 (`commodities_quant.option_models`; SABR and Bjerksund-Stensland not done)

Black-76 is European and assumes positive prices.

- American pricing (Barone-Adesi-Whaley or Bjerksund-Stensland): CBOT grain and many energy options are American.
- A normal (Bachelier) model: WTI settled negative in April 2020.
- SVI or SABR surface fits with arbitrage-free constraints.
- Variance-risk-premium and skew strategies; delta-hedged P&L attribution.

## 6. Risk — done in 0.1.1 (`commodities_quant.risk_models`; no Student-t or multivariate GARCH)

- Filtered historical simulation (GARCH) and extreme value theory for the tails.
- Stress scenarios (2008, 2020, drought years).
- VaR backtests (Kupiec, Christoffersen), if not already present.
- Factor-based risk attribution.

## 7. Infrastructure — point-in-time revisions and the universe done in 0.1.1; the rest waits for the author

- Paid providers (the open part of M1b; waits for the vendor choice).
- Point-in-time handling of revised fundamentals.
- Paper and live trading with an order layer.
- A survivorship-aware universe; seed data longer than the current 1-2 years.

## Suggested order

Validation first, because it makes every later result credible. Then free positioning and fundamentals data with
basis-momentum and hedging-pressure signals. Then portfolio construction, then American and Bachelier options.
Sections 4 and 7 matter only if the toolkit is used to trade live.

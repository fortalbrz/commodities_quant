# Tail-risk models, VaR backtests, stress and attribution: design

Item 6 of [future_features.md](../../future_features.md). Autonomous period: choices below were taken by default.

## Intent

`risk.py` prices a book of futures and options with historical, delta-normal and Gaussian Monte Carlo VaR. Commodity
returns have volatility clusters and fat tails, so those three understate the tail after a calm spell and overstate it
after a storm. The book needs (a) tail models that follow the current volatility and the shape of the tail, (b) a way to
know whether a VaR model is any good (coverage and independence tests), (c) stress P&L, and (d) a split of the risk
into its sources. Offline, NumPy only (`statsmodels` and SciPy are optional or absent).

## Goals

1. `garch_fit(returns)`: Gaussian GARCH(1,1) by quasi-maximum likelihood with variance targeting; a vectorised
   search over `(alpha, beta)` with local refinement; returns parameters, conditional sigma, standardised residuals,
   log-likelihood. Deterministic.
2. `fhs_var(returns, level, horizon, n_sims, seed)`: filtered historical simulation: bootstrap standardised residuals
   through the fitted recursion; VaR and ES of the `horizon`-day return, from the volatility of today.
3. `evt_var(returns, level, threshold_q)`: peaks over threshold on the loss tail; generalised Pareto by probability-
   weighted moments; VaR and ES by the McNeil-Frey formulas; the tail index `xi` and the exceedance count reported;
   `xi >= 1` gives NaN ES (infinite mean).
4. VaR backtests: `var_exceptions`, `kupiec_pof` (unconditional coverage), `christoffersen_independence`,
   `christoffersen_cc`, each with its p-value; `rolling_var(returns, method, level, window, refit)` builds a point-in-
   time VaR series for `historical`, `normal`, `ewma` and `fhs` (refit every `refit` days, parameters fixed between).
5. Stress: `shock_stress(exposures, shocks)` (hypothetical, per root) and `window_stress(returns, exposures, start,
   end)` over a historical window of the user's own data (named windows `STRESS_WINDOWS`: 2008 Lehman autumn, 2020
   Covid spring and oil, 2012 US drought summer; dates only, the P&L comes from the data supplied; a window the data
   does not cover gives NaN and a note).
6. Attribution: `risk_contributions(cov, weights)` (Euler: contributions add to the portfolio volatility) and
   `factor_attribution(asset_returns, weights, factors)` (OLS of the portfolio return on factors; variance shares per
   factor, the unexplained share) with `sector_factors(returns, sectors)` (equal-weight sector returns).
7. Service `tail_risk_run`, CLI `tail-risk`, `POST /v1/risk/tail` on the stored front returns of roots.
8. Notebook 15.

## Non-goals

Student-t or skewed GARCH, EGARCH/GJR, multivariate GARCH (the book's return series is one-dimensional: weights times
the asset returns), a hand-typed table of historic crisis returns (the numbers are the user's data), liquidity-
adjusted VaR, options in the tail models (the existing `risk.py` handles them by revaluation), GPU.

## Anti-goals

A VaR model reported as fine without a coverage test; look-ahead in the rolling VaR; a stress "result" for a window
the data does not cover; an exception on a short or flat series (NaN and a note instead).

## Approaches

A. **One module `risk_models.py` of pure functions on return arrays** (picked); the service builds the portfolio
return from stored front returns.
B. Extend `risk.py`: it is built around a `Book` of positions and revaluation; these models work on a return series.
C. `arch` / `statsmodels`: optional or absent, and a fit in a few dozen lines is enough for GARCH(1,1).

## Conventions

Returns are log returns; losses are positive numbers, in the return's unit (a fraction of capital). A rolling VaR for
date `t` uses returns up to `t - 1`; an exception is `return_t < -VaR_t`. GARCH: `s2_t = omega + alpha e_(t-1)^2 +
beta s2_(t-1)`, `omega = var (1 - alpha - beta)`, `alpha >= 0`, `beta >= 0`, `alpha + beta <= 0.9999`. Test p-values
by the chi-square survival function through `erfc` (1 df) and `exp(-x/2)` (2 df).

## Testing plan

Exact (Kupiec LR by hand, p-values, Euler sum), recovery (GARCH parameters from a simulated path, GPD from simulated
Pareto draws), properties (FHS VaR rises after a volatile spell; EVT VaR increases with the level; contributions sum
to the volatility), degenerate input (constant returns, too few points, NaN), look-ahead (a perturbation after
`t` does not change the rolling VaR before `t`), service / CLI / API parity.

## Decisions taken by default

1. Gaussian GARCH(1,1) and PWM-GPD. 2. The historical windows are dates only. 3. Builder check replaced by the final
review. 4. The tail models act on the return series of a weighted portfolio of roots.

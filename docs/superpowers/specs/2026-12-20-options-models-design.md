# Option models beyond Black-76: design

Item 5 of [future_features.md](../../future_features.md). Autonomous period: choices below were taken by default.

## Intent

Black-76 is European and needs a positive forward. CBOT grain and many energy options are American, WTI settled at
-37 in April 2020, and a surface needs a smooth, arbitrage-free parameterisation. Strategies that sell volatility need
the variance risk premium and a proper account of where a hedged position makes or loses money. All offline, on user
quotes, NumPy (the arrays are small; no GPU path pays).

## Goals

1. **Bachelier** (normal model): `bachelier_price`, `bachelier_greeks` (delta, gamma, vega, theta), `bachelier_implied_vol`;
   negative and zero forwards and strikes are fine.
2. **American options on futures** (Barone-Adesi-Whaley 1987, cost of carry 0): `baw_price`, with the early-exercise
   premium; at `r = 0` it equals Black-76 (no premium without discounting). A CRR binomial tree `american_tree` is the
   independent check and a fallback for long tenors.
3. **SVI** (Gatheral raw): `svi_total_variance`, `svi_fit` per expiry (Zeliade's reduction: for fixed `(m, sigma)` the
   other three parameters solve a bounded linear least-squares), with the butterfly condition `g(k) >= 0` checked on
   a grid and the wing bound `b (1 + |rho|) <= 4 / T`-free form enforced (`b * (1 + |rho|) <= 4`), and
   `svi_calendar_violations` (total variance must not fall with expiry at any `k`). A fit reports its `rmse`,
   `butterfly_ok` and `min_g`; it never silently returns an arbitrageable slice as clean.
4. **Delta-hedged P&L attribution** (`delta_hedged_pnl`): the daily P&L of a long option hedged with the future, split
   into gamma, theta, vega and a residual, from the Greeks of the previous day.
5. **Variance risk premium** (`variance_risk_premium`): `IV_t^2 - RV_(t..t+h)^2` for evaluation, and the point-in-time
   predictor `iv_minus_rv` (`IV_t - trailing realised vol`); `svi_skew` (the vol difference at `+-k`).
6. `POST /v1/options/price` accepts `model` (`black76` default, `bachelier`, `baw`) and `style`.
7. Notebook 14.

## Non-goals

SABR (SVI covers the surface; SABR needs a beta choice and a second optimiser), Bjerksund-Stensland (BAW is enough
for the premium and has the tree as a check), local-vol or stochastic-vol pricing, an options backtest engine with
margining and assignment, GPU kernels.

## Anti-goals

A price outside its no-arbitrage bounds quietly turned into a vol; an SVI slice with a negative density reported as a
good fit; a Bachelier vol and a Black vol compared as if in the same units; look-ahead in the VRP predictor.

## Approaches

A. **One module `option_models.py` of pure functions** (picked) next to `options.py` (Black-76 untouched).
B. Extend `options.py` with a `model=` switch inside the Black-76 kernel: that kernel is device-generic and
   batch-invariant; mixing the models would blur both.
C. Wrap QuantLib: a heavy dependency for ~400 lines.

## Conventions

- Prices are discounted (`e^{-rt}`), as in `black76_price`; `sigma` of Bachelier is in price units per sqrt(year).
- Bachelier implied vol: undiscounted premium moved to the out-of-the-money option, then Newton inside a bracket;
  a premium at or below intrinsic gives NaN (logged once) never an exception.
- BAW on futures: `b = 0`, so `n = 0`, `M = 2r / sigma^2`, `K = 1 - e^{-rt}`; `q2 = (1 + sqrt(1 + 4M/K)) / 2`,
  `q1 = (1 - sqrt(1 + 4M/K)) / 2`; the critical price by Newton from the Seed of the paper; `r <= 0` or `t <= 0`:
  the European value.
- SVI total variance `w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2))`; `k = ln(K / F)`; `w = sigma_impl^2 t`.
- P&L attribution at day `i` from the state at `i - 1` (`dF`, `dsigma`, `dt`): `gamma = 0.5 Gamma dF^2`,
  `theta = Theta dt`, `vega = Vega dsigma`, `hedged = dV - Delta dF`, `residual = hedged - gamma - theta - vega`.

## Testing plan

Exact values (Bachelier ATM `sigma sqrt(t / 2 pi)`, put-call parity, BAW vs the tree to 0.5 %, SVI recovering a known
slice, butterfly detection on a planted bad slice), properties (American >= European, call-put bounds, Bachelier vol
round trip, attribution residual shrinks with the step), degenerate inputs (zero vol, expired, negative forward, price
below intrinsic), service / API parity.

## Decisions taken by default

1. BAW (not Bjerksund-Stensland); SVI only (no SABR). 2. NumPy only. 3. The fit enforces the wing bound and
reports `g(k)`; it does not do a constrained global optimisation for density positivity. 4. Builder check replaced
by the final review. 5. CLI unchanged (no option pricing command exists); API `model` field added.

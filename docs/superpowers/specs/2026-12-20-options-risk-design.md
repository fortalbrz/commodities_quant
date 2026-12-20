# M4 — Options and risk (design)

Status: approved by default (autonomous period 2026-12-19..21; every call below is **(default)** and listed in the
decision table for the author to check). Branch `feat/m4-options-risk`, from M3 `72fe13e`.

## Intent

Price and risk-manage options on commodity futures with the same guarantees as the rest of the library: one code path
on `xp` (CuPy on the GPU, NumPy otherwise), numbers pinned by tests, and no silent fallbacks. The vision lists four
things: Black-76 prices, Greeks and implied vol; volatility surfaces; and historical, parametric and Monte Carlo
VaR/ES, with the Monte Carlo on the GPU. The success criterion that shapes the numerics: "Black-76 prices, Greeks and
implied vols match published reference values to 1e-10".

## Goals

1. `options.py`: Black-76 price, delta, gamma, vega, theta, rho, vectorised on `xp` with broadcasting; `implied_vol`
   for whole chains at once (CPU or GPU), NaN (never an exception) where no volatility reproduces the price.
2. `special.py`: the normal CDF, PDF and inverse CDF on `xp`, no SciPy, accurate to double precision.
3. Option quotes: a frame schema (`load_option_quotes` from CSV/Parquet, `implied_vols(quotes)`), using
   out-of-the-money options for the surface.
4. `surface.py`: `VolSurface` built from implied vols: interpolation in log-moneyness within an expiry and in total
   variance across expiries; calendar and butterfly arbitrage diagnostics (reported, never repaired).
5. `risk.py`: a portfolio of futures and options on roots; VaR and ES at a level and horizon by three methods:
   historical (full revaluation on the roots' own past returns), parametric (delta-normal) and Monte Carlo (Gaussian,
   full revaluation, chunked, device-invariant); `var_es` of any P&L sample, including an M3 `BacktestResult`.
6. GPU paths kept only by recorded benchmark: Black-76/implied vol on large chains, Monte Carlo revaluation.
7. CLI `iv QUOTES` and `risk PORTFOLIO`; notebook 05; docs.

## Non-goals

- Fetching option quotes: no free source serves futures options (Yahoo's chart API and the B3 settlement files hold
  futures only). Quotes come from the user's files; a free or paid source is the author's call (queued question).
- American exercise (CME agricultural options are American; Black-76 ignores the early-exercise premium, which is
  small for options on futures), Bachelier / negative prices, SVI, SABR or any fitted parametric surface, stochastic
  volatility (bshare's `osbc/gabillon` is excluded by the author's rule).
- FX: a portfolio whose positions are in different currencies is a `ConfigError`, as for spreads in M2.
- Several risk factors per root (calendar-spread risk inside one root): one factor per root, its front continuous
  return.
- Contract multipliers and margin: quantities are in the price unit's quantity (bushels, barrels, pounds).
- VaR backtesting (Kupiec, Christoffersen), stressed VaR, scenario libraries, an HTTP endpoint.

## Anti-goals

- An implied vol returned for a price outside the no-arbitrage bounds (it must be NaN and counted).
- A surface that silently "fixes" arbitrage in the quotes.
- Monte Carlo results that change with the chunk size, the memory budget or `n_jobs`; CPU vs GPU differences beyond
  the stated tolerance.
- Risk computed on adjusted levels: scenario returns are the held contract's own returns (M1b `ret`).

## Approaches

- **A. Pure functions on `xp` with in-house special functions (chosen).** One code path for CPU and GPU; no new
  dependency; batched over chains, surfaces and scenarios.
- **B. SciPy / QuantLib / py_vollib (rejected).** Heavy dependencies, scalar loops, no CuPy path; CuPy may only be
  imported in `backend.py`, so `cupyx.scipy.special` cannot be called from the pricing code either.
- **C. A fitted parametric surface (SVI / SABR) (rejected for M4).** Needs a non-linear optimiser with local minima
  and per-slice tuning; the interpolated surface is deterministic and enough for risk. SVI can be added later behind
  the same `VolSurface` interface.

## Design

### Special functions (`special.py`)
- `norm_cdf(x, xp)`: `0.5 * erfc(-x / sqrt(2))`; `erfc` vectorised with the algorithm CPython used before delegating
  to libm: a power series for `|x| < 1.5` (25 terms) and a continued fraction for `1.5 <= |x| < 30` (50 terms), 0 / 2
  beyond, all branches computed and selected with `xp.where`. Tested against `math.erfc` on a grid of 10 001 points in
  `[-38, 38]` (scaled): absolute error <= 1e-15 and relative error <= 1e-13 where the value is >= 1e-300.
- `norm_pdf(x, xp)`.
- `norm_ppf(p, xp)`: Acklam's rational approximation refined by one Halley step with `norm_cdf`; tested
  `norm_cdf(norm_ppf(p)) == p` to 1e-15 relative on `p` in `[1e-12, 1 - 1e-12]`; NaN outside `(0, 1)`.

### Black-76 (`options.py`)
Inputs broadcast: `F` (futures price), `K`, `T` (years), `sigma`, `r` (continuously compounded, default 0.0),
`is_call` (bool or boolean array), `device=None`. Device inputs (CuPy) compute and return on the device; host inputs
return host arrays, computed on the GPU only when `device` asks for it or, with `device=None`, when
`OPTIONS_GPU_PAYS` and the broadcast size is >= `OPTIONS_GPU_MIN_SIZE` = 65 536 (call 2 below).
- `black76_price(F, K, T, sigma, r=0.0, is_call=True, device=None)`; `d1 = (ln(F/K) + sigma^2 T / 2) / (sigma sqrt T)`.
- Greeks (`black76_greeks` returns a dict of arrays): `delta` (e^{-rT} N(d1), put e^{-rT}(N(d1) - 1)), `gamma`
  (e^{-rT} phi(d1) / (F sigma sqrt T)), `vega` (F e^{-rT} phi(d1) sqrt T, per 1.00 of vol), `theta` (dV/dt per
  year = -dV/dT: -F e^{-rT} phi(d1) sigma / (2 sqrt T) + r V), `rho` (-T V).
- Edge cases, no exceptions: `T <= 0` → intrinsic value (`max(F-K, 0)` / `max(K-F, 0)`), Greeks: delta of intrinsic,
  others 0; `sigma <= 0` → discounted intrinsic; `F <= 0`, `K <= 0` or non-finite input → NaN.
- `implied_vol(price, F, K, T, r=0.0, is_call=True, device=None)`: `price` is the market (discounted) premium,
  undiscounted by `e^{rT}`, converted to the out-of-the-money side by put-call parity; NaN when the price is not
  bracketed by the prices at `sigma = 1e-6` and `sigma = 10` (so at or below intrinsic, at or above the upper bound
  `F` / `K`, or in the unreachable extremes) or `T <= 0`. Solver: bracketed Newton on `sigma` in `[1e-6, 10]` (a Newton step that leaves the bracket is
  replaced by bisection), fixed 100 iterations or all converged (`|dsigma| <= 1e-15 sigma`), so the result does not
  depend on the batch it ran in. Round trip `implied_vol(black76_price(sigma)) == sigma` within 1e-10 absolute for
  `sigma` in `[0.01, 3]`, `T` in `[1/365, 5]`, `ln(K/F)` in `[-1, 1]` wherever vega >= 1e-8 F (below that the
  price does not determine sigma to 1e-10; those points are tested at 1e-6).
- References: Haug (2007), "The Complete Guide to Option Pricing Formulas", Black-76 example F = 19, K = 19,
  T = 0.75, r = 0.10, sigma = 0.28: call = put = 1.7011 — pinned at its printed precision (4 decimals). The 1e-10
  criterion is pinned against an independent scalar implementation in the test (`math.erf`, libm) to 1e-12, plus
  identities: put-call parity (1e-12 F), Greeks vs central finite differences (1e-6 relative), theta = -dV/dT.

### Option quotes (`options.py`)
- Schema: `base_date, underlying, contract, expiry, strike, kind ("C"/"P"), price` (market premium), optional
  `forward` and `rate`.
  `underlying` is a root; `contract` the futures code the option is on; `forward` that future's price on `base_date`
  (same unit as `strike` and `price`).
- `load_option_quotes(path)` (CSV or Parquet): missing required columns → `ConfigError`; rows with a bad `kind`,
  non-positive strike or forward, or `expiry <= base_date` are dropped and counted (logged).
- `attach_forwards(quotes, histories)`: fills a missing `forward` from the stored futures histories by
  `(base_date, contract)`; still missing → NaN, logged.
- `implied_vols(quotes, rate=0.0, device=None)` → the quotes plus `T` (ACT/365 from `base_date` to `expiry`), `k`
  (`ln(K/F)`), `iv`, `otm` (put if `K < F`, call otherwise); NaN `iv` counted and logged.

### Volatility surface (`surface.py`)
- `vol_surface(ivs, otm_only=True)` → `VolSurface` for one `(base_date, underlying)` (`ConfigError` if the frame holds
  several): per expiry, the sorted `(k, iv)` points (duplicate strikes: mean), the expiry's `T` and forward.
- `VolSurface.vol(k, T)` (vectorised, NumPy): within an expiry, linear in `k` on implied vol, flat beyond the quoted
  range; across expiries, linear in total variance `w = iv^2 T` at the same `k`; before the first expiry, the first
  expiry's vol; after the last, the last expiry's vol. `VolSurface.vol_at_strike(K, T, F)` uses `k = ln(K/F)`.
- Diagnostics (`VolSurface.arbitrage()` → frame of violations, logged, never repaired): calendar (`w(k, T2) <
  w(k, T1) - 1e-12` for `T2 > T1` on each expiry's quoted `k`), butterfly (undiscounted call prices from the slice not
  convex or not decreasing in strike, on the quoted strikes).

### Risk (`risk.py`)
- Portfolio frame: `underlying` (root), `kind` ("F", "C", "P"), `strike`, `expiry` (options), `quantity` (signed, in
  the underlying's quantity unit), `forward` (price of the position's contract today), `vol` (options; or a
  `VolSurface` per underlying, sticky strike), optional `rate`. `load_portfolio(path)` validates like the quotes
  (bad rows → `ConfigError` here: a portfolio is configuration, not batch data).
- Currency: each root's price unit (e.g. `USc/bu`) gives a factor to the major currency (`USc` → `US$` = 0.01); all
  positions must share one major currency, else `ConfigError`. Results are in that currency.
- Scenario factors: daily log returns `log1p(ret)` of each root's front continuous series (M1b), on the dates where
  every root of the portfolio has a finite return (dropped dates counted, logged); `horizon` h days → overlapping
  h-day sums (historical) or `h x` covariance (parametric, Monte Carlo).
- Revaluation: `F' = F exp(x)`, options at `T - h/365` (expired → intrinsic), same vol (sticky strike), same rate.
  P&L = sum of `quantity x (V' - V) x currency factor`; futures `V = F`.
- Valuation date `as_of` (a required argument): options use `T = (expiry - as_of)/365`, scenario returns use dates
  `<= as_of` only. `window` counts daily dates (the last `window` common dates); fewer → all available, logged.
  Historical uses `window - horizon + 1` overlapping h-day scenarios. Too little data gives a NaN result with the
  reason in `RiskResult.note` (no exception): historical with fewer than `ceil(1 / (1 - level))` scenarios,
  parametric / Monte Carlo with fewer than 30 dates. Option vols: the `vol` column where finite, else
  `surfaces[underlying].vol_at_strike(K, T, F)` from an optional `surfaces` mapping, else `ConfigError`.
- `historical_var(portfolio, returns, as_of, level=0.99, horizon=1, window=500)`, `parametric_var(...)` (delta-normal:
  dollar deltas `quantity x delta x F x factor` against the sample covariance (ddof 1) of the last `window` returns;
  VaR = `z sigma`, ES = `sigma phi(z) / (1 - level)`, mean 0), `monte_carlo_var(..., n_paths=100_000, seed=0,
  device=None)`; each returns `RiskResult(method, level, horizon, var, es, n_scenarios, currency, as_of, note)`.
- `var_es(pnl, level=0.99)`: losses `L = -pnl` sorted descending, `n_tail = ceil(n (1 - level))`, VaR = `L[n_tail-1]`,
  ES = mean of the `n_tail` largest losses; accepts an array, a Series or a `BacktestResult` (its `net`).
- Monte Carlo: Gaussian factors `x = A z`, `A` = Cholesky of `h Sigma` (eigen square root with negative eigenvalues
  clipped to 0 when Cholesky fails, logged); paths in fixed blocks of 65 536 drawn on the host from
  `SeedSequence(seed).spawn(n_blocks)` (PCG64, block `b` always uses child `b`), moved to `xp`, revalued there and
  reduced: results identical for any memory budget and `n_jobs`, and CPU = GPU within 1e-9 relative (only the
  revaluation runs on the device). The P&L sample is kept on the host for `var_es`.
- Device: `device=None` → `"auto"` when the recorded benchmark says the GPU pays (`MC_GPU_PAYS`), else `"cpu"`;
  likewise `OPTIONS_GPU_PAYS` for `implied_vol` / `black76_*` on host inputs.

### CLI
- `commodities-quant iv QUOTES [--rate 0] [--config F] [--output F]` (missing forwards filled by `attach_forwards`
  from the stored histories) → implied vols Parquet (default
  `<data_dir>/options/<stem>_iv.parquet`); prints per `(base_date, underlying, expiry)` the ATM vol (nearest `k` to
  0), the number of quotes and of NaN vols. Exit 1 when no quote is usable, 2 on a bad file/option.
- `commodities-quant risk PORTFOLIO [--method all|historical|parametric|mc] [--level 0.99] [--horizon 1]
  [--window 500] [--paths 100000] [--seed 0] [--as-of D] [--device ...] [--config F]`: scenario returns from the
  stored histories (front continuous series of each root); `--as-of` defaults to the last date on which every root of
  the portfolio has a finite return; option rows need `vol`. Prints VaR and ES per method with the currency and the
  `as_of`. A root without stored history → exit 1 with its name; every method NaN → exit 1 (notes printed).

### Notebook 05 (`notebooks/05_options_and_risk.ipynb`)
Black-76 vs Haug; Greeks vs finite differences; implied-vol round trip on a large chain, CPU vs GPU time; a synthetic
smile with a planted skew → quotes → `implied_vols` → `VolSurface`, with a planted calendar violation found by
`arbitrage()`; a toy book (long ZS futures, short ZS calls, CL puts) on the seed returns: historical, parametric and
Monte Carlo VaR/ES side by side, Monte Carlo convergence with `n_paths`, CPU vs GPU timing; `var_es` of an M3 backtest;
non-stop behaviour (bad quotes counted, NaN vols).

## Tests (beyond the M1–M3 conventions)
- Special functions vs `math.erfc` (grid above), `norm_ppf` round trip.
- Black-76: Haug value; independent scalar reference 1e-12; parity; Greeks vs finite differences; edge cases (T <= 0,
  sigma <= 0, F <= 0) without warnings; broadcasting shapes; CPU vs GPU 1e-12 relative.
- Implied vol: round trip grid (1e-10 / 1e-6 as above); prices outside bounds → NaN; batch-invariance (a quote's vol
  is the same alone and inside a large batch); CPU vs GPU 1e-10.
- Surface: hand numbers for interpolation in k and in total variance, flat extrapolation, a planted calendar and a
  planted butterfly violation found.
- Risk: `var_es` hand numbers; a linear (futures-only) book: parametric = Monte Carlo within 3 standard errors, and
  historical = `var_es` of hand-built P&L; an option book's Monte Carlo VaR with the same seed is identical for two
  memory budgets and on CPU vs GPU (1e-9); currency mismatch → `ConfigError`; dropped-date counting.
- CLI: `iv` and `risk` happy paths, exit codes.

## Left to the builder
Internal helpers, log wording, the block-to-chunk packing in Monte Carlo, frame column order beyond the lists above.

## Decision table (all **(default)**, autonomous period)

| # | Decision | Default | Why | Cost if wrong |
|---|---|---|---|---|
| 1 | Option model | European Black-76 | Market convention for futures options; American premium small | Slight underpricing of deep ITM American puts/calls |
| 2 | Normal CDF | In-house erfc (series + continued fraction) on `xp` | No SciPy; CuPy only in `backend.py`; one code path | None if the accuracy test holds |
| 3 | Reference precision | Haug at 4 decimals; 1e-10 vs independent libm scalar + identities | Published values are printed to 4 decimals | None |
| 4 | Time to expiry | ACT/365 calendar days | Simple, standard for futures options | Small vs business-day time |
| 5 | Rate | Argument / column, default 0 | No rate data source in the project | Discounting ignored unless given |
| 6 | IV solver | Bracketed Newton, OTM side, fixed iterations | Vectorises; batch-invariant; robust in the wings | Slower than rational guesses (Jäckel) |
| 7 | Surface | Linear in k on vol, linear in total variance across T, flat extrapolation; diagnostics only | Deterministic, no optimiser | Kinks; no smooth wings |
| 8 | Risk factors | One per root: front continuous log return | Matches M1b data; tradable returns | Calendar-spread risk inside a root missed |
| 9 | Vol in scenarios | Sticky strike, vol unchanged | No vol history | Vol risk (vega) not in VaR |
| 10 | VaR/ES estimator | Order statistic `ceil(n(1-level))`, ES = tail mean; positive losses | Simple hand numbers, coherent ES | Differs slightly from interpolated quantiles |
| 11 | Monte Carlo RNG | Host PCG64 blocks of 65 536 from `SeedSequence`, revaluation on `xp` | Device- and budget-invariant results | Host draws limit the GPU speed-up |
| 12 | Defaults | level 0.99, horizon 1 day, window 500, 100 000 paths | Common desk settings | None |
| 13 | Quotes source | User files only; no fetcher in M4 | No free source of futures options | Author must supply quotes (queued question) |
| 14 | GPU keep rule | Benchmarks: IV on 10^6 quotes; Monte Carlo 10^5 paths x 10 roots x 200 options | AGENTS hard rule | None |

## Calls made after the builder check (all **(default)**)

1. **Valuation date:** an explicit `as_of` argument (CLI `--as-of`, default the last common return date of the
   portfolio's roots); returns after `as_of` are never used. Rejected: the wall clock (not reproducible) and a
   per-row date (one book, one date).
2. **Device of host inputs:** host in → host out, device in → device out. `device=None` sends host inputs to the GPU
   only when the benchmark set `OPTIONS_GPU_PAYS` and the batch has >= 65 536 elements (a round trip per small call
   costs more than it saves). Rejected: always NumPy for host inputs (a large chain would never use the GPU).
3. **Short histories:** `window` counts daily dates; fewer → use what exists (logged); below the minimum (historical:
   one tail scenario; parametric / Monte Carlo: 30 dates) → NaN result with a note, never an exception (non-stop).
4. **Vols in risk:** `vol` column first, then an optional `surfaces` mapping, else `ConfigError`; the CLI needs `vol`
   in the file (a `--quotes` option is left for later).
5. **Implied vol range:** NaN for any price the `[1e-6, 10]` bracket does not contain (counted as NaN in `iv`);
   `price` is the market premium (undiscounted inside).
6. **Forwards:** optional in the quotes; filled from the stored histories by `attach_forwards` (CLI `iv --config`).

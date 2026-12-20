# Options and Risk Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Black-76 prices, Greeks and implied vols on `xp`; an interpolated volatility surface with arbitrage
diagnostics; historical, parametric and Monte Carlo VaR/ES of a futures-and-options book; CLI `iv` / `risk`;
notebook 05.

**Architecture:** In-house special functions (`special.py`) make one `xp` code path for pricing (`options.py`); the
surface (`surface.py`) is host-side NumPy; risk (`risk.py`) builds a validated `Book`, scenario log returns from the
M1b continuous series, and one `xp` revaluation kernel shared by the three methods. GPU defaults come from recorded
benchmarks.

**Tech Stack:** Python >= 3.10, NumPy, pandas, CuPy (optional `gpu` extra) via `array_module`, Typer (CLI).

**Spec:** `docs/superpowers/specs/2026-12-20-options-risk-design.md` (its "Calls made after the builder check"
override the body where they differ).

## Global Constraints

- No new dependency (no SciPy). `cupy` is imported only in `backend.py`; kernels take `xp`.
- Black-76 with `T` in years (ACT/365 from dates), `r` continuously compounded, default 0.0; vega per 1.00 vol,
  theta per year (`-dV/dT`).
- Numbers that never raise: bad numeric inputs give NaN; bad configuration (missing columns, unknown kind, level
  outside (0, 1), currency mismatch) raises `ConfigError`.
- Host inputs → host outputs; device inputs → device outputs; `device=None` with host inputs uses the GPU only when
  `OPTIONS_GPU_PAYS` and size >= `OPTIONS_GPU_MIN_SIZE = 65_536`.
- Risk: losses positive; `n_tail = ceil(n (1 - level) - 1e-9)`; Monte Carlo blocks of `MC_BLOCK = 65_536` paths
  from `SeedSequence(seed).spawn(n_blocks)` (PCG64) on the host.
- Gate per task: `uv run ruff format .`, `uv run ruff check . --fix`, `uv run pyrefly check`, `uv run pytest -x -q`
  (coverage >= 90 %), no pipe hiding exit codes. Google docstrings; Raises sections only for explicit raises.
- Every public symbol goes into `llms-full.txt` (Task 11); every feature into notebook 05 (Task 10).

## Review Focus

1. Options expired at `as_of` or expiring inside the horizon: valued at intrinsic, no NaN, no warning (Task 6,
   `test_expiring_options_revalue_at_intrinsic`).
2. Far-wing quotes with tiny vega: a vol within 1e-6 or NaN, never a warning or an exception (Task 3,
   `test_wings_no_warnings`).
3. Scalars, Python floats and pandas Series mixed in one call: broadcast, NumPy result (Task 2,
   `test_accepts_series_and_scalars`).
4. A book across calendars (a root closed on a date the other traded): scenarios on common dates, dropped dates
   counted (Task 6, `test_mixed_calendars_common_dates`).
5. Quotes with repeated strikes and both a call and a put at one strike: one OTM point per strike, mean of
   duplicates (Task 5, `test_duplicate_strikes`).

---

### Task 1: Special functions

**Files:** Create `src/commodities_quant/special.py`, `tests/test_special.py`; modify `src/commodities_quant/backend.py`.

**Interfaces:** Produces `erfc(x, xp)`, `norm_cdf(x, xp)`, `norm_pdf(x, xp)`, `norm_ppf(p, xp)` (arrays in, arrays
out, float64); `backend.is_device_array(x) -> bool` (`type(x).__module__` starts with `cupy`).

- [ ] **Step 1: Tests** — `test_erfc_matches_math`: `x = np.linspace(-38, 38, 10_001)` plus `[0, ±1.5, ±1.5±1e-12,
  ±30]`; `ref = [math.erfc(v) for v in x]`; abs error <= 1e-15 and relative error <= 1e-13 where `ref >= 1e-300`.
  `test_norm_ppf_round_trip`: `p = np.concatenate([np.logspace(-12, -1, 500), np.linspace(0.01, 0.99, 500), 1 -
  np.logspace(-12, -1, 500)])`; `norm_cdf(norm_ppf(p))` vs `p` relative <= 1e-13; `norm_ppf([0, 1, -0.1, nan])` all
  NaN without warnings (`warnings.simplefilter("error")`). `test_norm_pdf_and_cdf_values`: `norm_cdf(0) == 0.5`,
  `norm_pdf(0) == 1/sqrt(2 pi)`. `test_gpu_parity` (skip without GPU): erfc / ppf on CuPy equal NumPy within 1e-15
  abs. `test_is_device_array`: NumPy False, CuPy True (when usable).
- [ ] **Step 2:** Run → FAIL (module missing).
- [ ] **Step 3: Implement.** `erfc`: CPython's former algorithm, vectorised (all branches, `xp.where`):
  ```text
  series (|x| < 1.5, 25 terms): acc = 0; fk = 25.5; repeat 25: acc = 2 + x2*acc/fk; fk -= 1
                                erf = acc * x * exp(-x2) / sqrt(pi);  erfc = 1 - erf
  contfrac (1.5 <= a=|x| < 30, 50 terms): a_ = 0; da = 0.5; p = 1; p_last = 0; q = da + a2; q_last = 1
      repeat 50: a_ += da; da += 2; b = da + a2; p, p_last = b*p - a_*p_last, p; q, q_last = b*q - a_*q_last, q
      cf = p/q * a * exp(-a2) / sqrt(pi)      (a >= 30: cf = 0);  erfc = cf if x > 0 else 2 - cf
  ```
  Evaluate each branch on a clipped argument (series on `where(|x|<1.5, x, 0)`, contfrac on `clip(|x|, 1.5, 30)`)
  so no overflow warnings. `norm_cdf = 0.5*erfc(-x/sqrt 2)`. `norm_ppf`: Acklam (central `|p-0.5| <= 0.47575`,
  tails `sqrt(-2 ln p)`), coefficients:
  ```text
  a = -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00
  b = -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01
  c = -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00
  d = 7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00
  ```
  then one Halley step: `e = norm_cdf(x) - p; u = e*sqrt(2 pi)*exp(x^2/2); x -= u/(1 + x u/2)`; NaN outside (0, 1).
- [ ] **Step 4:** Tests PASS; gate.
- [ ] **Step 5:** Commit `feat(m4): special functions`.

### Task 2: Black-76 prices and Greeks

**Files:** Create `src/commodities_quant/options.py`, `tests/test_options.py`.

**Interfaces:** Consumes Task 1. Produces `OPTIONS_GPU_PAYS = False` (Task 8 sets it), `OPTIONS_GPU_MIN_SIZE =
65_536`, `black76_price(F, K, T, sigma, r=0.0, is_call=True, device=None) -> array`, `black76_greeks(F, K, T, sigma,
r=0.0, is_call=True, device=None) -> dict[str, array]` (keys `delta gamma vega theta rho`), and the private
`_module(arrays, device) -> tuple[ModuleType, bool]` (xp, return-on-host) used by Tasks 3 and 7.

- [ ] **Step 1: Tests** — `test_haug_reference`: F=K=19, T=0.75, r=0.10, sigma=0.28 → call and put round to 1.7011
  (`abs(v - 1.7011) < 5e-5`). `test_scalar_reference`: a 5 x 5 x 3 grid (F in [50, 150], K = 100, T in {0.1, 1, 3},
  sigma in {0.1, 0.3, 0.8}, r = 0.03) vs a scalar `math.erf` implementation written in the test, 1e-12 relative.
  `test_put_call_parity`: `c - p == e^{-rT}(F - K)` within 1e-12 F. `test_greeks_finite_differences`: central
  differences (h = 1e-4 relative for F, 1e-6 for sigma, T, r) match delta, gamma, vega, `-dV/dT` (theta), rho within
  1e-6 relative. `test_edge_cases_no_warnings` (`warnings.simplefilter("error")`): T = 0 → intrinsic, delta 1/0
  (call ITM/OTM), gamma = vega = 0; T < 0 same; sigma = 0 → `e^{-rT} max(F-K, 0)`; F <= 0, K <= 0 or NaN → NaN.
  `test_accepts_series_and_scalars` (Review Focus 3): `black76_price(pd.Series([90., 100.]), 100, 0.5, 0.2)` →
  `np.ndarray` shape (2,); `is_call=np.array([True, False])` broadcasts. `test_gpu_parity` (skip without GPU):
  `device="gpu"` on host inputs returns NumPy equal to CPU within 1e-12 relative; CuPy inputs return CuPy.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement** with the spec's formulas; compute with safe placeholders where invalid (`T > 0`,
  `sigma > 0`, `F, K > 0`) then select with `xp.where`, so no warnings. `_module`: any `is_device_array` input → GPU
  module, device result; else `device` given → `array_module(device)`, host result; else `OPTIONS_GPU_PAYS and size
  >= OPTIONS_GPU_MIN_SIZE` → `array_module("auto")`, host result; else NumPy.
- [ ] **Step 4:** PASS; gate. **Step 5:** Commit `feat(m4): black-76 prices and greeks`.

### Task 3: Implied volatility

**Files:** Modify `options.py`, `tests/test_options.py`.

**Interfaces:** Produces `implied_vol(price, F, K, T, r=0.0, is_call=True, device=None) -> array`; constants
`IV_LOW = 1e-6`, `IV_HIGH = 10.0`, `IV_ITERATIONS = 100`.

- [ ] **Step 1: Tests** — `test_round_trip_grid`: sigma in `linspace(0.01, 3, 25)`, T in `{1/365, 0.1, 1, 5}`,
  `ln(K/F)` in `linspace(-1, 1, 21)`, F = 100, r = 0.02, calls and puts; where `vega >= 1e-8 F`: `abs(iv - sigma) <=
  1e-10`; elsewhere `<= 1e-6` or NaN. `test_out_of_bounds_nan`: price below intrinsic, at intrinsic, >= F (call) /
  >= K (put) (discounted), T <= 0, NaN price → NaN. `test_batch_invariance`: the vol of one quote alone equals
  (bitwise) its vol inside a batch of 10 000 random quotes. `test_wings_no_warnings` (Review Focus 2): k = ±3,
  T = 1/365, sigma = 0.05 → NaN or within 1e-6, under `warnings.simplefilter("error")`. `test_gpu_parity`: 1e-10.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement.** Undiscount (`P = price e^{rT}`); move to the OTM side by parity (undiscounted
  `c - p = F - K`); bracket check `P_otm(IV_LOW) < P < P_otm(IV_HIGH)` else NaN; start at `sqrt(2 pi / T) P / F`
  clipped into the bracket; each iteration: `f = P_otm(sigma) - P`, shrink `[lo, hi]` by the sign of `f`, Newton
  step `sigma - f / vega`, bisection when the step leaves `(lo, hi)` or vega is 0; an element whose step is
  `<= 1e-15 sigma` is frozen (never updated again: batch-invariant); stop after `IV_ITERATIONS` or when all frozen.
- [ ] **Step 4:** PASS; gate. **Step 5:** Commit `feat(m4): implied volatility`.

### Task 4: Option quotes

**Files:** Modify `options.py`, `src/commodities_quant/config.py`, `tests/test_options.py`, `tests/test_config.py`.

**Interfaces:** Produces `QUOTE_COLUMNS = ("base_date", "underlying", "contract", "expiry", "strike", "kind",
"price")`, `load_option_quotes(path: Path) -> pd.DataFrame`, `attach_forwards(quotes, histories: Mapping[str,
pd.DataFrame]) -> pd.DataFrame` (histories by root, history schema), `implied_vols(quotes, rate=0.0, device=None) ->
pd.DataFrame` (adds `T`, `k`, `iv`, `otm`), `year_fraction(start, end) -> array` (ACT/365), and
`Settings.options_path(stem) -> <data_dir>/options/<stem>_iv.parquet`.

- [ ] **Step 1: Tests** — `test_load_quotes` (CSV and Parquet in `tmp_path`): missing `price` column →
  `ConfigError`; missing / unreadable file → `ConfigError`; rows with kind "X", strike <= 0, forward <= 0 or expiry
  <= base_date dropped, count logged; dates parsed. `test_attach_forwards`: fills NaN forward from the history row
  `(base_date, contract)`, keeps given forwards, logs the still-missing count. `test_implied_vols`: quotes built from
  `black76_price` at sigma 0.25, r 0.01 → `iv == 0.25` within 1e-10; `T == days/365`; `otm` True for puts with
  K < F and calls with K >= F; a `rate` column overrides the argument. `test_options_path` in `test_config.py`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS; gate. **Step 5:** Commit `feat(m4): option quotes`.

### Task 5: Volatility surface

**Files:** Create `src/commodities_quant/surface.py`, `tests/test_surface.py`.

**Interfaces:** Consumes `implied_vols` output, `black76_price`. Produces frozen `VolSurface(underlying, base_date,
expiries: tuple[pd.Timestamp, ...], T: np.ndarray, forwards: np.ndarray, ks: tuple[np.ndarray, ...], vols:
tuple[np.ndarray, ...])` with `vol(k, T) -> np.ndarray`, `vol_at_strike(K, T, F) -> np.ndarray`, `arbitrage() ->
pd.DataFrame` (columns `kind` ("calendar"/"butterfly"), `expiry`, `k`, `amount`); `vol_surface(ivs, otm_only=True)
-> VolSurface`.

- [ ] **Step 1: Tests** — `test_interpolation_hand_numbers`: slices T = 0.25 (k = -0.1, 0, 0.1; vols 0.30, 0.25,
  0.28) and T = 1.0 (0.26, 0.22, 0.24): `vol(0.05, 0.25) == 0.265`; `vol(0.2, 0.25) == 0.28`; `vol(0, 0.5) ==
  sqrt((0.25**2*0.25 + (0.5-0.25)/0.75*(0.22**2 - 0.25**2*0.25)) / 0.5)`; `vol(0, 0.1) == 0.25`; `vol(0, 2) ==
  0.22`. `test_calendar_violation_found`: second slice T = 0.5 with vol 0.15 at k = 0 → a "calendar" row, logged.
  `test_butterfly_violation_found`: strikes 95/100/105, vols 0.2/0.6/0.2 → a "butterfly" row. `test_clean_surface`:
  `arbitrage()` empty for a flat 0.2 surface. `test_duplicate_strikes` (Review Focus 5): two quotes at one strike
  (vols 0.2, 0.3) and a call and a put at another → one point each, the first = 0.25, the second from the OTM side.
  `test_several_dates_config_error`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement (NumPy, `np.interp` per slice with flat ends; across T linear in
  `w = vol^2 T` at fixed k). **Step 4:** PASS; gate. **Step 5:** Commit `feat(m4): volatility surface`.

### Task 6: Risk — book, historical and parametric

**Files:** Create `src/commodities_quant/risk.py`, `tests/test_risk.py`.

**Interfaces:** Consumes `black76_price`, `black76_greeks`, `_module`, `norm_ppf`, `norm_pdf`, `VolSurface`,
`units.parse_price_unit`, `BacktestResult`. Produces `PORTFOLIO_COLUMNS = ("underlying", "kind", "strike", "expiry",
"quantity", "forward")`, `load_portfolio(path) -> pd.DataFrame`, frozen `Book(as_of, roots: tuple[str, ...], root_idx,
is_future, is_call, strike, T, forward, quantity, sigma, rate, currency)` (arrays; `quantity` already x currency
scale), `book(portfolio, as_of, units: Mapping[str, str], surfaces: Mapping[str, VolSurface] | None = None) -> Book`,
`risk_returns(frames: Mapping[str, pd.DataFrame], as_of, window=500) -> pd.DataFrame` (date x root log returns),
`revalue(book, x, horizon, xp) -> array (S,)` (x: (S, R) log returns), frozen `RiskResult(method, level, horizon, var,
es, n_scenarios, currency, as_of, note)`, `var_es(pnl, level=0.99) -> tuple[float, float]`, `historical_var(book,
returns, level=0.99, horizon=1, window=500) -> RiskResult`, `parametric_var(...) -> RiskResult`, `MIN_DATES = 30`.

- [ ] **Step 1: Tests** — `test_var_es_hand_numbers`: pnl `[-5, -1, 0, 2, 3, -10, 4, 1, -2, 6]`: level 0.8 → (5,
  7.5); 0.99 → (10, 10); 100 values `-arange(100)` at 0.99 → n_tail 1 → (99, 99); a `BacktestResult` uses `net`;
  level 1.0 / 0 → `ConfigError`. `test_book_validation`: missing column, kind "Z", option without strike/expiry,
  option without vol and no surface → `ConfigError`; `{"A": "USc/bu", "B": "R$/bag"}` → `ConfigError` (currency);
  USc quantities scaled by 0.01; vol from `surfaces` when the column is NaN. `test_historical_linear_book`: one
  future, quantity 100, forward 10, unit `US$/bu`, returns x → `var_es(100*10*(exp(x)-1))`; horizon 2 uses
  overlapping 2-day sums (`window - 1` scenarios). `test_parametric_linear_book`: two futures, VaR `== z*sqrt(d' S d
  h)`, ES `== sigma*phi(z)/(1-level)` (z = `norm_ppf(level)`), S = sample covariance (ddof 1). `test_too_little_data`:
  50 scenarios at 0.99 → NaN, note names the minimum; parametric with 20 dates → NaN. `test_expiring_options_
  revalue_at_intrinsic` (Review Focus 1): an option expiring at `as_of` and one expiring inside a 5-day horizon:
  finite P&L, no warnings. `test_mixed_calendars_common_dates` (Review Focus 4): roots with different holidays →
  only common finite dates, the dropped count logged. `test_returns_stop_at_as_of`: data after `as_of` never used.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. Revaluation on `xp`: `F' = F exp(x[:, root_idx])`, options via
  `black76_price` at `max(T - h/365, 0)`; P&L `= sum(quantity * (V' - V0), axis=1)`. Parametric dollar delta per root
  `= sum(quantity * delta * F)` (futures delta 1). **Step 4:** PASS; gate. **Step 5:** Commit `feat(m4): historical
  and parametric var`.

### Task 7: Risk — Monte Carlo

**Files:** Modify `risk.py`, `tests/test_risk.py`.

**Interfaces:** Produces `MC_GPU_PAYS = False` (Task 8), `MC_BLOCK = 65_536`, `monte_carlo_var(book, returns,
level=0.99, horizon=1, window=500, n_paths=100_000, seed=0, device=None, max_bytes=2**28) -> RiskResult`.

- [ ] **Step 1: Tests** — `test_mc_matches_parametric_on_linear_book`: two futures, n_paths 400 000: VaR and ES
  within 2 % of `parametric_var`. `test_mc_invariant_to_memory_budget`: an option book, seed 7: `max_bytes=2**28`
  and `2**16` give identical VaR/ES (bitwise). `test_mc_paths_prefix`: block b uses child b (n_paths 70 000 vs
  131 072 share the first block's P&L: compare via a private `_scenario_block(book, A, seed, b, size)`).
  `test_mc_gpu_parity` (skip without GPU): CPU vs GPU VaR/ES within 1e-9 relative. `test_non_pd_covariance`: two
  identical roots (singular covariance) → finite result, logged eigen fallback.
- [ ] **Step 2:** FAIL. **Step 3:** Implement: `A = cholesky(h * S)` (fallback `V sqrt(max(w, 0))`), block `b` draws
  `rng_b.standard_normal((size_b, R))` with `rng_b = Generator(PCG64(children[b]))`, `x = z @ A.T`, revalue on `xp`,
  bring P&L to host; chunk = whole blocks fitting `max_bytes`. **Step 4:** PASS; gate. **Step 5:** Commit
  `feat(m4): monte carlo var`.

### Task 8: GPU benchmarks

**Files:** Create `scripts/bench_options.py`; modify `options.py`, `risk.py` (flags + docstring numbers).

- [ ] **Step 1:** Script (warm-up + best of 3, `sys.stdout.write`): (a) `implied_vol` on 10^6 random quotes, host in
  / host out, CPU vs `device="gpu"`; (b) `monte_carlo_var` with 10 roots, 200 options, 100 000 paths, CPU vs GPU;
  both print agreement (1e-10 / 1e-9).
- [ ] **Step 2:** Run on an idle GPU (`nvidia-smi` shows no other python); set each flag True only if the GPU wins
  end to end; record the numbers in the constants' comments and the ledger. **Step 3:** gate; commit
  `perf(m4): gpu benchmarks for options and monte carlo`.

### Task 9: CLI `iv` and `risk`

**Files:** Modify `src/commodities_quant/cli.py`, `tests/test_cli.py`.

- [ ] **Step 1: Tests** — `test_iv_command`: quotes CSV (no `forward` column) + stored ZS history → exit 0, Parquet at
  `options_path`, stdout has the ATM vol per expiry; a file without `price` → exit 2; all-NaN vols → exit 1.
  `test_risk_command`: a portfolio CSV (ZS future + ZS call with `vol`, CL put) with stored histories (as in
  `_two_roots`) → exit 0, stdout lists historical / parametric / mc VaR and ES with "USD" and `as_of`;
  `--method parametric` prints one; a root without history → exit 1 naming it; `--level 1.5` → exit 2.
- [ ] **Step 2:** FAIL. **Step 3:** Implement (`risk_command` registered as `risk`; `as_of` default = last common
  finite-return date of the portfolio's roots; units from `settings.spec(root).unit`). **Step 4:** PASS; gate.
  **Step 5:** Commit `feat(m4): iv and risk commands`.

### Task 10: Notebook 05

**Files:** Create `notebooks/_build/05_options_and_risk.py`, `notebooks/05_options_and_risk.ipynb`; modify `Makefile`
(`nb-05`, `notebooks`).

- [ ] **Step 1:** Sections per the spec (Black-76 vs Haug; Greeks vs finite differences; IV round trip on 10^6
  quotes CPU vs GPU; synthetic smile → surface → planted calendar violation; toy ZS/CL book with options on seed
  returns: three methods side by side, Monte Carlo convergence, CPU vs GPU; `var_es` of an M3 backtest; non-stop:
  bad quotes counted, NaN vols). Takeaways state only printed numbers.
- [ ] **Step 2:** `make nb-05` → 0 error outputs; read every output. **Step 3:** Commit `docs(m4): notebook 05
  options and risk`.

### Task 11: Docs and checks

**Files:** `README.md`, `llms.txt`, `llms-full.txt`, `docs/architecture.md` (modules + decisions log: Black-76
European, in-house special functions, sticky strike, device-invariant Monte Carlo, GPU keep results),
`docs/roadmap.md` (M4 done), `docs/development.md` (benchmarks, option quotes format).

- [ ] **Step 1:** Document every public symbol, the CLI, the quotes and portfolio file formats.
- [ ] **Step 2:** Wheel in a scratch venv (`commodities-quant risk --help`); Python 3.10 suite in a scratch
  `UV_PROJECT_ENVIRONMENT`; `make check` exit 0.
- [ ] **Step 3:** Commit `docs(m4): options and risk`.

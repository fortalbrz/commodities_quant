# M7 — Deseasonalization of series and of futures curves (design)

Status: approved by default (autonomous period, author away until 2026-12-21; recommended options taken, listed in
the decision table at the end). Research input: [docs/research/2026-12-20-deseasonalization-sota.md](../../research/2026-12-20-deseasonalization-sota.md).

## Intent

The author asked for *"1) dessazonalização de séries temporais e 2) dessazonalização de curvas de futuros de
commodities (para multiplos contratos)"*, with state-of-the-art methods. The use is quantitative research on
agricultural and energy futures: remove the calendar pattern before testing signals, relationships (M6) or risk,
and see the seasonal premium that a futures curve prices by delivery month.

Two problems, one per part:

1. **A series** (a root's continuous level, a spread, any dated Series): estimate its seasonal component in calendar
   time and remove it. Trading-session data has holidays, gaps and 365.25-day years, so the seasonal must be a
   function of the calendar date, not of the row number.
2. **A curve** (many contracts per date): the seasonality is a function of the **delivery month** T, shared by every
   contract (Borovkova-Geman 2006; Hevia, Petrella and Sola 2018). Deseasonalizing each contract on its own gives
   factors that disagree across maturities. The curve method must estimate one seasonal premium s(T) from the whole
   curve and remove it from every contract.

## Goals

- `deseasonalize.py`: harmonic (Fourier) seasonal of a series at 365.25 calendar days, number of harmonics by BIC,
  full-sample and expanding (no look-ahead) variants, batched over many columns on `xp`; MSTL and an unobserved-
  components (Kalman) seasonal from statsmodels as alternatives; seasonality tests.
- `curve_seasonality.py`: the seasonal premium by delivery month from the whole curve history (Borovkova-Geman with
  a per-date level and slope), full-sample and expanding variants, the deseasonalized curve, a Sørensen (2002)
  two-factor state-space model with a deterministic seasonal, estimated by maximum likelihood on every contract, and
  a PCA of the deseasonalized constant-position returns.
- Services, CLI commands and bounded API routes, as for M6; notebook 08; docs.
- Results do not depend on the device, on the chunk size, or on data appended after the sample (the stored level
  anchoring shifts earlier levels by a constant).

## Non-goals

- X-13ARIMA-SEATS, TRAMO-SEATS, JDemetra+ and DSA (Java / R binaries; official-statistics calendars).
- STR (R only); holiday and trading-day regressors; outlier detection beyond robust options that libraries provide.
- Dynamic Nelson-Siegel with seasonality (the per-date level and slope of the curve method cover the shape it would
  remove; a full DNS is a separate milestone if wanted).
- Forecasting. Intraday seasonality.

## Anti-goals

- **Look-ahead in anything a signal can use.** The expanding variants use only data strictly before the date they
  are evaluated on; a test pins it.
- **Seasonal estimated on the row index.** Rows are sessions, not days: a gap would shift the phase.
- **Per-contract seasonal factors for a curve** (inconsistent across maturities; the reason part 2 exists).
- **A spurious seasonal from a random walk.** Fitting harmonics to the *levels* of an integrated series gives large,
  unstable coefficients; the default fits them on differences (below).
- **Returning stored prices through the API.** Routes return factors and statistics only, as in M6.

## Constraints

- Python 3.10+, pandas 3 (copy-on-write: copy before in-place writes), numpy; statsmodels (MSTL,
  UnobservedComponents, MLEModel) and scipy only through the existing `stats` extra (`DependencyError` naming
  `commodities-quant[stats]` without it); no new dependency.
- GPU through `array_module(device)`; `DESEASON_GPU_PAYS = False` and `CURVE_SEASON_GPU_PAYS = False` until benchmarked
  on an idle GPU (the thesis job holds it now). Memory bounded by a byte budget with chunking (house pattern).
- Non-stop batch: a column or a date that cannot be estimated gives NaN and one log line; only an uninterpretable
  request raises `ConfigError`.
- Ruff, pyrefly, coverage ≥ 90 %; every public function documented (Google style).

## Approaches

| | Approach | Trades off |
|---|---|---|
| A | Wrap statsmodels only (`MSTL`, `UnobservedComponents`, `seasonal_decompose`) and apply per contract | Least code; but MSTL needs a regular period in rows (sessions are not), nothing batches on the GPU, and per-contract curves are the inconsistency the research warns about |
| **B (chosen)** | In-house harmonic regression in calendar time (batched, expanding, on `xp`) as the default for series; statsmodels MSTL and UC as alternatives; in-house curve-consistent seasonal premium by delivery month; Sørensen state-space model on statsmodels' `MLEModel` | More code, but each method is the one the research recommends for its case, the hot paths batch on the GPU, and the expanding variants serve signals |
| C | One state-space model for everything (UC for series, Sørensen for curves) | Most principled; slow (maximum likelihood per series), no batching, no simple expanding variant; kept as one method among others instead |

B was taken (recommended option; the author is away). The Sørensen model is included because it is the reference
model for seasonal commodity curves; it is CPU-only (sequential Kalman filter).

## Design

### Part 1 — series (`deseasonalize.py`)

**Calendar time.** For each date, `u = (date - 2000-01-01) / 365.25 days` (years, fractional). Harmonic k contributes
`a_k cos(2π k u) + b_k sin(2π k u)`. The seasonal component has zero mean over a year by construction.

**`harmonic_seasonal(frame, harmonics=None, max_harmonics=6, on="differences", device=None) -> HarmonicFit`**

- Input: a DataFrame (or Series) of levels on a DatetimeIndex, one column per series; NaN allowed per column.
- `on="differences"` (default; for integrated series such as log prices and spread levels): regress the change
  `y_t - y_{t'}` between consecutive *observed* rows of the column on the change of each harmonic between the two
  dates and a constant (drift per day of the gap: the constant multiplies the number of calendar days between the
  rows). This identifies the same seasonal coefficients as a levels regression with a random-walk trend, gives
  stationary errors, and is invariant to adding a constant to the levels.
- `on="levels"` (stationary series): regress the level on a constant and the harmonics.
- Number of harmonics: fixed `harmonics`, or chosen per column by BIC over `1..max_harmonics` (nested designs).
- Output `HarmonicFit(coef (frame: rows a1, b1, a2, ... per column), harmonics (per column), seasonal (frame, the
  seasonal component on the input dates), adjusted (frame: input minus seasonal), amplitude (peak-to-trough of the
  seasonal per column), r2 (share of the variance of the differences or levels explained by the seasonal), nobs)`.
- `seasonal_at(fit, dates)`: evaluate the fitted seasonal on any dates (e.g. a calendar grid for a plot or a table by
  month).
- Batched: per-column normal equations `X'X` (p × p, p = 2K + 1) solved in one batched call on `xp`. With
  `on="differences"` each column is differenced against its own previous observed date, so the differenced design
  differs by column; it is built per column on the shared date grid (the harmonic values per date are shared).

**Minimum history.** `min_years=2.0` (calendar span of the column's observed rows): annual harmonics against a drift
are not identified in less. A shorter column gives NaN and a log line. (All seed series are shorter: their CLI runs
show the degenerate path; the ZS curve carries the real-data illustration.)

**`expanding_harmonic(frame, harmonics=2, min_years=3, on="differences", device=None) -> DataFrame`**: the seasonal
component on each date estimated from rows strictly before that date (cumulative sums of `X'WX` and `X'Wy` shifted by
one row), NaN until `min_years` of data. Fixed K (BIC per date would make the series jump). Chunked over columns under
`DESEASON_MAX_BYTES`.

**`mstl(series, periods=(5, 252), ...)`** — statsmodels MSTL on the *session* index (rows), for a user who wants
LOESS trend and weekly plus annual components; documented as approximate (sessions are not days). Returns trend,
seasonal components, residual.

**`unobserved_seasonal(series, harmonics=2, ...)`** — statsmodels `UnobservedComponents` with a local linear trend
and a stochastic trigonometric seasonal at period 252 sessions (`freq_seasonal`); filtered (no look-ahead) and
smoothed seasonal. Documented: the period is in sessions.

**`seasonality_tests(series, by="month") -> DataFrame`**: on the differences (returns), (1) Kruskal-Wallis across
calendar months (stable seasonality, robust), (2) the joint Wald test of the harmonic coefficients with a HAC
covariance, (3) the F test of month dummies (as X-13's "stable seasonality" test). Columns: test, stat, pvalue,
df, reject_5. A `verdict`: "seasonal" when (2) and one other reject at 5 %, "not seasonal" when none does, else
"inconclusive".

### Part 2 — curves (`curve_seasonality.py`)

Input everywhere: a curve history in the stored long format (`base_date, contract, maturity, last_price`) and the
root's `ContractSpec`. The **delivery month comes from the contract code** (`parse_code`), not from the stored
`maturity` (CLF27 matures in December 2026; it delivers in January). τ = (maturity − base_date) in years / 365.25,
the maturity from the spec's expiry rule when the stored one is missing (as `backfill.py`). Rows with a non-positive price are dropped (logged): curves are
log-priced.

**Model.** `ln F(t, T_i) = L_t + S_t · τ_i + s(m_i) + e_ti`, with `τ_i` the time to maturity in years, `m_i` the
delivery month of contract i, `L_t`, `S_t` a per-date level and slope (the term structure, contango or
backwardation), and `s(m)` the seasonal premium by delivery month, normalised to sum to zero over the listed months.

**`seasonal_premium(history, spec, basis="months", harmonics=2, min_contracts=3, max_tau=2.0, device=None) ->
PremiumFit`**

- Per date, contracts with `0 < τ ≤ max_tau` and at least `min_contracts` of them (else the date is skipped,
  counted in the result).
- Frisch-Waugh: project out `[1, τ]` from `ln F` and from the seasonal basis within each date, then one pooled least
  squares for the seasonal coefficients. Basis `months`: one dummy per listed delivery month (sum-to-zero contrast);
  basis `fourier`: `harmonics` pairs in the delivery month (`cos(2π k m / 12)`, `sin(...)`), smoother when months are
  many (energy: 12 listed months).
- Output `PremiumFit(premium (Series by delivery month 1..12, NaN for unlisted months), se (Driscoll-Kraay), basis,
  dates_used, dates_skipped, r2, nobs)`. Standard errors: scores summed within each date, then Newey-West across dates
  with `se_lags` (default `floor(4 (D/100)^(2/9))`, D = dates used); `se_lags=0` is clustering by date. A contract's
  residual persists from day to day, so date clustering alone would understate the errors several times.
- Invariant to a constant added to all log prices of a date (absorbed by `L_t`), to multiplying a date's prices by a
  constant, and to the row order.

**`expanding_premium(history, spec, ..., min_dates=250)`** — the premium on each date from dates strictly before it
(cumulative normal equations), NaN before `min_dates` usable dates.

**`deseasonalize_curve(history, premium) -> DataFrame`** — the history with `seasonal` (= s(m) of the contract) and
`deseasonalized_price = last_price · exp(-s(m))`. With an expanding premium (a frame by date), each date uses its own.

**`sorensen(history, spec, harmonics=2, max_contracts=8, max_tau=2.0) -> SorensenFit`** — Sørensen (2002) / Schwartz-
Smith (2000) with a deterministic seasonal in the delivery date: `ln F(t,T) = e^{-κτ} χ_t + ξ_t + A(τ) + s(T) + ε`,
χ an OU short-term factor, ξ a Brownian long-term factor with drift, A(τ) the closed form, s(T) Fourier in the
delivery month; all contracts with `τ ≤ max_tau` (the nearest `max_contracts` per date, position j = the j-th listed
live contract, NaN when not priced) observed with independent errors, one variance per position (diagonal
observation covariance; the near contract is noisier); statsmodels `MLEModel` with a time-varying design (τ changes every day),
missing contracts as NaN. Output: parameters with standard errors, the seasonal premium by delivery month, filtered
χ and ξ, log-likelihood, convergence flag. Non-convergence → NaN parameters and a log line, never an exception.

**`seasonal_pca(history, spec, premium, tenors=6, max_tau=2.0, n_components=3) -> PcaResult`** — PCA of daily
log changes on a **constant-maturity grid**: `tenors` points evenly spaced in `(0, max_tau]`; on each date each point is
interpolated linearly in τ between that date's contracts (no extrapolation: NaN outside the date's range), from
`ln F - s(m)` (deseasonalized) and from `ln F` (raw). A fixed-τ point moves through delivery months over time, so this
is where the seasonal contaminates the raw PCA. Changes are taken between consecutive dates on the same grid point;
interpolation never mixes dates. PCA of the correlation matrix of the complete rows; loadings, explained variance, for
both the raw and the deseasonalized grid. (Builder check: constant-*position* returns within one contract are
identical before and after removing a constant s(m), so that version would show nothing.)

### Interfaces

- **Services** (`services.py`): `deseason_run(settings, asset, method="harmonic", harmonics=None, depth=1)` (levels
  from `relationship_series`), `curve_season_run(settings, root, basis="months", harmonics=2, model="premium"|
  "sorensen")`. Limits: `MAX_HARMONICS = 12`; Sørensen at most 8 contracts per date and 2 harmonics on the API.
- **CLI** (`Statistics` panel): `deseason ASSET [--method harmonic|mstl|uc] [--harmonics K] [--depth 1]` prints the
  fitted seasonal by calendar month (mean of the seasonal over each month), the amplitude, the tests and their
  verdict; `curve-season ROOT [--basis months|fourier] [--model premium|sorensen]` prints the premium by delivery
  month with standard errors and the dates used. Exit codes as M6 (bad option 2, missing extra 2, missing data 1,
  all-NaN result 1 after the table).
- **API**: `POST /v1/deseasonalize` and `POST /v1/curve-seasonality`, bodies validated with the same limits; they
  return factors (by month), coefficients and statistics, never the adjusted series or prices.

### Notebook 08

Synthetic data with known seasonal (series with gaps and holidays; a curve with a planted s(m) and moving term
structure): harmonic recovers the planted seasonal, levels fit on a random walk versus differences (the spurious
case), expanding has no look-ahead, MSTL and UC for comparison, tests' size and power on synthetic series, the curve
premium recovers s(m) while per-contract deseasonalization gives inconsistent factors, Sørensen recovers parameters,
seasonal PCA versus raw PCA; then the seed data (ZS curve: 2 years, 23 contracts, 7 delivery months; series too short
for the annual seasonal of a series — illustrative only); CLI and API calls; degenerate inputs.

### Tests (beyond the obvious unit tests)

- Planted seasonal recovered (series and curve) within tolerance; per-column batched equals per-column loop; CPU
  equals GPU (skipped without one); chunk size does not change results.
- Gaps: dropping 20 % of rows at random leaves the coefficients within tolerance (calendar time, not rows).
- Expanding: values on date t unchanged when data after t is altered or removed.
- Invariance: a constant added to the levels (series, `on="differences"`) or to a date's log prices (curve) changes
  nothing; a stored-history append leaves earlier factors unchanged.
- Degenerate: fewer than two years of data, constant series, one contract per date, all prices on one delivery
  month → NaN with a log line.

## Decisions taken by default (autonomous period)

| # | Decision | Why | Cost if wrong |
|---|---|---|---|
| 1 | Approach B (in-house harmonic and curve premium; statsmodels MSTL / UC / MLEModel) | Each case gets the recommended method; batches on the GPU | More code to maintain |
| 2 | Harmonics in calendar time at 365.25 days, origin 2000-01-01 | Sessions are irregular; the origin only rotates phases | None for the factors |
| 3 | Default `on="differences"` for series | Levels of integrated series give spurious seasonals | For a stationary series the user passes `on="levels"` |
| 4 | K by BIC over 1..6 per column; expanding uses fixed K = 2 | BIC is parsimonious; a fixed K keeps the expanding series smooth | Under-fits a sharp seasonal (user can raise K) |
| 5 | Curve model with per-date level and slope, seasonal by delivery month, sum to zero | Controls contango/backwardation, which would otherwise leak into s(m) | Curvature of the term structure can leak; `max_tau` = 2 years limits it |
| 6 | Basis `months` default, `fourier` optional | Agriculture lists 5-7 months; dummies are exact there | Noisy for 12-month energy curves (use fourier) |
| 7 | Sørensen on statsmodels MLEModel, CPU only, ≤ 8 contracts, ≤ 2 harmonics on the API | Reference model; bounded cost | Slow on long histories |
| 8 | MSTL and UC on the session index (periods 5 and 252) | statsmodels needs a regular period | Approximate phase; documented |
| 9 | API returns factors and statistics only | Same rule as M6 for stored data | The user needs the library for the adjusted series |
| 10 | Seasonality verdict: harmonic Wald and one other test reject → "seasonal" | Confirmatory, like M6's unit-root verdict | Conservative |
| 11 | Seed data illustrative only; synthetic data carries the validation | ZS has 2 years, CL 1 year | Real-data claims wait for longer history |
| 12 | Stacked branch `feat/m7-deseasonalization` on `feat/m6-relationships` | M6 (PR #10) is not merged yet | Rebase work if M6 changes in review |
| 13 | Seasonal PCA on a constant-maturity grid (interpolated in τ within each date), raw and deseasonalized (builder check) | Constant-position returns are unchanged by a constant s(m) | Interpolation smooths the near end |
| 14 | Curve premium standard errors Driscoll-Kraay (`se_lags`, 0 = date clusters) (builder check) | Residuals persist across days | Bandwidth rule of thumb |
| 15 | Sørensen: one measurement variance per position (builder check) | Literature practice; the near contract is noisier | 8 variance parameters; slower on short histories |
| 16 | Series need `min_years = 2` of calendar span; seed series show the NaN path (builder check) | Annual harmonics are not identified in less | No real-data series demo until history grows |
| 17 | Delivery month from the contract code; τ from the stored maturity (expiry rule if missing) (builder check) | Stored maturity month differs from the delivery month (CL, SJC) | None |

## Left to the builder

Exact log texts; table layouts; the BIC formula details (Gaussian, effective n per column); the Sørensen starting
values and optimizer settings (statsmodels defaults first); the byte-budget constants; test tolerances (record any
change from this document as a ruling).

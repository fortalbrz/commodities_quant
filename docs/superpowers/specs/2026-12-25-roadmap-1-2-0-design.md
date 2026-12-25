# Roadmap to 1.2.0: design

One design for everything still open in [future_features.md](../../future_features.md), at the author's request
(2026-12-25). The author told the work to go on without further approval; each delivery gets a plan, a branch and a pull
request.

## Intent

The research code is ahead of its data. Positioning, inventory and weather signals exist but run only on files the user
brings; the stored price histories cover one to two years; regimes and the ML signal are reachable from Python only.
This program feeds the signals with real data, fixes the known inaccuracies of the backtest, and adds a simulator that
carries a signal forward day by day.

## Decided by the author

| Decision | Choice |
|---|---|
| Paid vendor | Databento |
| Spending guard | US$ 5 per download by default; the cost is asked first and a larger one is refused |
| Weather | US and Brazil by default |
| Orders | internal paper simulator only: no broker, no real orders |
| Simulator defaults | US$ 1,000,000; gross exposure at most 2x; at most 40 % per product; no new risk after a 20 % drawdown |
| Approval | this document, once |
| Merges, tag, PyPI | the author merges every PR and creates the tag `v1.2.0` |

## Facts found while designing (2026-12-25)

- **COT is published twice a week since December 2026** (CFTC release schedule): Monday positions on Wednesday and
  Wednesday positions on Friday, at 15:30 Eastern. Before that: Tuesday positions, on Friday. The API is free, needs no
  key and starts on 2006-06-13. `cot_signal` counts "weekly observations", so its window would silently halve.
- **NOAA stations do not cover Brazilian crops:** 7 Brazilian stations report temperature in 2026, none in Mato Grosso.
  NASA POWER (free, no key) returned daily temperature and rain from 1981 for Sorriso, Varginha and Des Moines, about
  two days behind. It is a reanalysis: recent days are revised later.
- **EIA** needs a free key, which must go in the URL (headers are not read), returns at most 5,000 rows per request and
  accepts the old series IDs through `/v2/seriesid/`.
- **Databento** gives US$ 125 of credit to new accounts and has a monthly limit in the portal. The daily bar close is not
  the settlement; settlements are in the `statistics` schema (type 3). Parent symbols also return spreads. The pages
  read do not say whether its data may be republished.
- The **WASDE** page refuses automated access: WASDE stays file-only.
- PyPI already has 0.1.0, 0.1.1 and 1.1.2, so the next version is 1.2.0.

## Goals, in delivery order

Each is one pull request, stacked on the previous one.

### D1. Backtest execution fixes (`fix/execution-limits`)

- **Slippage in the warm-up.** Slippage is 0 until the 60-row volatility exists. Use the volatility of the rows seen so
  far (at least 20) until then. Before 20 rows it stays 0, with one log line that counts the affected trades.
- **Limit lock and `max_gross` together.** Today the gross limit is applied first and the lock second, so a locked asset
  can push the book over the limit. One forward pass replaces both: a locked asset keeps its executed position, and the
  open assets shrink to fit the room left. Without `limit_pct` or without `max_gross` the results do not change.

### D2. Student-t GARCH (`feat/garch-t`)

- `garch_fit(returns, dist="normal" | "t")`; `GarchFit` gains `dist` and `nu`. The t likelihood is standardised to unit
  variance, `nu` between 2.1 and 100.
- The search covers `alpha` up to 0.95, which today stops near 0.41.
- `fhs_var` and `rolling_var` accept `dist`; new `garch_t_var` (parametric t tail). `tail-risk --dist t` and the API too.
- `dist="normal"` gives today's numbers whenever today's fit is inside the old grid (`alpha` below 0.35 and `beta` above
  0.40; tolerance 1e-6 on the likelihood). Other fits change when the wider search finds a higher likelihood: very
  reactive series, series with almost no clusters, and some clustered series on which the old search got stuck at `beta`
  0.30. Their VaR can move by about 27 %; the CHANGELOG lists it.
- Multivariate: constant conditional correlation (`ccc_covariance`: univariate GARCH plus the correlation of the
  residuals). DCC is left out: more parameters than one to two years of data support.

### D3. Public data store and COT (`feat/public-data`)

- `public_data.py`: `fetch_cot`, and the shared download, retry and storage code used by D4 and D5.
- **Storage** is a vintage table (the existing `observed, vintage, value` format plus `series`) in
  `<data_dir>/exogenous/<source>.parquet`. A later download appends a row only when a value changed, so revisions are
  kept from the first download on. For older dates the source only gives today's values; they are stamped with their
  scheduled release and a column `reconstructed = true`. The docs say so.
- **COT release calendar:** Tuesday to Friday before the change, Monday to Wednesday and Wednesday to Friday after it, moved for
  federal holidays, with a table of announced late releases (the 2025 shutdown). A 15:30 release is usable on the next
  session.
- `cot_signal` ranks against one observation per week, so `window` keeps meaning weeks. Weekly-only histories give the
  same result as today.
- `instruments.toml` gains `cftc` (contract market code) per root; codes match exactly, unlike names.
- `fetch-data cot` command, `services.fetch_public` and `services.public_series`; signals `hedging` and `speculative` in
  `backtest`, `sweep` excluded. The sign stays the caller's choice (`--flip`), as the literature disagrees.

### D4. Weather and ENSO (`feat/weather-data`)

- `fetch-data enso` (NOAA ONI) and `fetch-data weather` (NASA POWER: maximum and minimum temperature, rain).
- Default points, equal weights within a group, overridable under `[weather.<group>]` in `config.toml`:
  `us_grains` (Iowa, Illinois, Indiana, Nebraska, Minnesota), `us_heating` (New York, Chicago, Philadelphia, Boston,
  Detroit), `br_soy` (Sorriso, Rio Verde, Cascavel, Passo Fundo), `br_coffee` (Varginha, Patrocínio, Franca).
- `services.weather_run`: degree days, rain and their anomaly against earlier years only. Command `weather`.
- Availability: weather 3 days after the day; ONI on the 10th of the month after the season.

### D5. EIA inventories (`feat/eia-data`)

- `fetch-data eia`, key from `EIA_API_KEY`. Weekly series: crude without the strategic reserve, Cushing, gasoline,
  distillates, and working gas in storage.
- Usable one session after the scheduled release, holiday delays included.
- `services.inventory_run` and the `inventories` command: level, weekly change, five-year seasonal anomaly. Signal
  `inventory` in `backtest` for `CL RB HO NG` (low stocks positive).
- The key is never logged, stored or shown in an error: the URL is masked everywhere.

### D6. Regimes and ML in services, CLI and API (`feat/regime-ml-services`)

- `services.regime_run` (HMM and CUSUM) and `services.ml_run` (walk-forward ridge), commands `regime` and `ml`, routes
  `POST /v1/regime` and `POST /v1/ml`. The report separates in-sample from out-of-sample rows.
- `ridge_signal` accepts extra features, so D3 to D5 data can enter it. A signal `ml` in `backtest` trades only
  out-of-sample predictions.
- The library defaults (756 rows) exceed the stored histories (at most 501 dates). The services default to 756 rows when
  the history has at least 1,008, otherwise to half the history (at least 250), and the result says the window was short.
  Notebook 18 uses synthetic series with a planted answer, plus the stored data as an illustration.

### D7. Option models and command (`feat/option-command`)

- `price-option` command: Black-76, Bachelier, Barone-Adesi-Whaley, Bjerksund-Stensland 2002, tree; Greeks and implied vol.
- `bjs_price` (2002 version) and `sabr_vol`, `sabr_fit` (Hagan lognormal, `beta` fixed by the caller, plus the normal
  version for negative prices). A fit that is not arbitrage-free is reported, not hidden.
- API: `style = "european" | "american"` and the new models on `/v1/options/price`.

### D8. Databento provider (`feat/databento`)

- Provider `databento`, optional extra `databento` (the official client), key from `DATABENTO_API_KEY`. Not in the `all`
  extra and in no product's default providers: nothing is paid for unless asked.
- `fetch ZS --provider databento --start 2010-06-07 [--max-usd 5] [--dry-run]`. The cost is requested first and printed;
  above the limit nothing is downloaded. `--dry-run` only shows the cost.
- Settlement prices from `statistics`, final over preliminary; outright futures only, from `definition`.
- CBOT, NYMEX and COMEX roots first. ICE US (`KC`, `SB`) only if a first query with a real key shows settlements there.
- **A separate store.** `AGENTS.md` keeps paid data in the git-ignored `data/vendor/`. `data_source = "databento"` in
  `config.toml` (or `COMMODITIES_QUANT_SOURCE`, or `--source`) makes every reader and every derived file use
  `data/vendor/databento/` instead of `data/`. The default stays `free`. The two stores are never merged, so a result
  comes from one source and nothing derived from paid data lands in a tracked folder.
- With a paid source the API refuses the routes that return raw prices (`/v1/history`, `/v1/curves`, `/v1/continuous`,
  spread series) and still serves computed results.

### D9. Paper simulator (`feat/paper`)

- `paper.py` (pure engine) and `services.paper_*`; commands `paper init`, `paper run`, `paper status`, `paper orders`.
- **One day:** signal at the close of `t` → target in whole contracts → limits → orders → filled at the settlement of
  the next session, plus cost and slippage → positions, cash and equity. Rolls follow the roll rules already used.
- An account freezes one `backtest` signal with its products and parameters at `init`. Roots only, no spreads.
- Targets, the 2x and the 40 % are measured on current equity. After the drawdown stop only orders that reduce risk
  pass, until `paper resume`, which restarts the peak at current equity.
- A daily price limit is an account option, off by default (no dated table of exchange limits exists here). With it, a
  locked day fills nothing and the order waits.
- State in `<data_dir>/paper/<account>/` (git-ignored) as parquet: orders, fills, positions, equity. Running a day twice changes
  nothing. A missed week is replayed in order.
- `instruments.toml` gains `contract_size` and the conversion of its price unit to dollars; a root without them cannot be
  traded. BRL products need an FX series and are refused without one.
- Check: `backtest` fills at the close that produced the signal. An account option `fill = "close"` does the same; with it,
  fractional contracts, no limits and no costs, the daily returns match `backtest` within 1e-9. The default stays
  `fill = "next"`, which is what a person could trade.

### D10. Release (`release/1.2.0`)

- Version, CHANGELOG, README, `llms.txt`, `llms-full.txt`, roadmap and `future_features.md`.
- `sdk_quick_start.md` (the project's quick start) gains a chapter "Keys and accounts": every step to get the EIA and
  Databento keys, set the Databento monthly limit, store the keys as environment variables on Windows, Linux and macOS,
  and check them with `commodities-quant keys`, which says found or missing and never prints a key. D5 and D8 each write their
  part.
- `make dist-check` passes; the PR ends with the exact tag command for the author.

## Non-goals

Real orders or a broker connection; Bloomberg and LSEG; intraday data; a WASDE download; DCC GARCH; a scheduler (the
commands are safe to run from cron or the Windows Task Scheduler); API routes that start downloads or write state.

## Anti-goals

- **Look-ahead.** Every value carries the day it became usable; when a release time is uncertain, the later day wins.
- **Spending by surprise.** No test, notebook, default or other command calls Databento.
- **A leaked key.** Keys come only from environment variables; tests check that errors and logs do not contain them.
- **Silent changes.** Existing calls give the same numbers, except the two D1 fixes and the wider GARCH search of D2, all
  listed in the CHANGELOG.
- **Tests that need the network.** Tests use small recorded responses; live checks are marked and off by default.

## Approaches

1. **Data sources as separate functions writing vintage tables** (picked). Reuses the point-in-time code already tested,
   and keeps the network out of the signal code.
2. Extend the price `Provider` protocol to every source. It is built around contracts and curves; weather and COT have
   neither.
3. Download on demand inside the signals. Less to type, but a backtest would depend on the network and on today's
   revisions.

For the simulator, an engine of its own (picked) over replaying `backtest` each day: whole contracts, pending orders and
a drawdown stop depend on the path, which the vectorised backtest cannot express. The equality check ties them together.

For Databento, the official client (picked) over raw HTTP: the HTTP details are not documented on the pages read. It
adds about ten packages, so it is an optional extra.

## Working rules

- An independent reader checked this design; the seven questions raised were settled above on 2026-12-25.
- Per delivery: plan, failing test first, `ruff`, `pyrefly`, full suite with coverage at 90 % or more, an independent
  review, docs, then the PR. Notebooks: 17 (public data, D3 to D5), 18 (regimes and ML), 19 (paper simulator).
- US public data: a small COT, ENSO, weather and EIA extract is committed so the notebooks run offline, with its source
  named.
- D5 and D8 are built and tested without keys. Each stays marked "not verified live" in the docs until a run with the
  author's key succeeds.

## What only the author can do

| # | Action | Needed for |
|---|---|---|
| 1 | Register for a free EIA key at <https://www.eia.gov/opendata/register.php>; it arrives by e-mail | D5 live check |
| 2 | Create a Databento account, set a monthly limit under billing, create an API key | D8 live check |
| 3 | Store both as Windows user variables, `EIA_API_KEY` and `DATABENTO_API_KEY`; never in the chat or in git | D5, D8 |
| 4 | Approve the first paid download after seeing its cost | D8 |
| 5 | Merge the pull requests in order | all |
| 6 | Create and push the tag `v1.2.0` | PyPI release |
| 7 | Reduce the scopes of the GitHub token to `repo`, `workflow` and `read:org` | account safety |

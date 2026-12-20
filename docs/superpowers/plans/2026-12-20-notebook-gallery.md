# Notebook 09 Gallery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One executed, offline notebook (`notebooks/09_gallery.ipynb`) of 14 finished plotly figures, each a small real analysis built from public SDK calls.

**Architecture:** A generator `notebooks/_build/09_gallery.py` (the project pattern: `md`, `code`, `SETUP_CELL`, `build` from `_common.py`) adds a helpers cell and six themed sections; a new test reads each figure's plotly JSON from the saved outputs. Each figure is iterated in a scratch script first, then pasted as a cell.

**Tech Stack:** plotly>=7.2 (existing `cq` template), pandas, numpy, nbformat/nbclient, the package's public API (`llms-full.txt`).

**Spec:** `docs/superpowers/specs/2026-12-20-notebook-gallery-design.md` (including "Builder-check answers").

## Global Constraints

- Offline, seeded, deterministic; scratch writes only under `TMP`, never `data/`; no private paths in outputs.
- `COMMODITIES_QUANT_DEVICE=cpu` must run it; results independent of device.
- Only public SDK calls (as in `llms-full.txt`); no new package code, no new dependency.
- Titles end "(seed data)" or "(synthetic, seeded)"; (a) and (b) are seed data, all others synthetic; (n) says which.
- Colours: `cq` colour way, diverging blue-white-orange `SIGNED`, sequential `SEQ`; never red-green.
- Notebook < 8 MB (`tests/test_notebooks.py`); about 60 s on the CPU is a guideline.
- Renderer after the setup cell: `pio.renderers.default = "plotly_mimetype+notebook_connected"`.
- Gate: `make check` (ruff format, ruff check, pyrefly, pytest with coverage >= 90 %).

## Review Focus

- Seed gaps (NaN rows in ZM/ZL/HO, short CL/RB): a figure must not crash or draw misleading zeros; NaN is shown as a gap.
- Two runs give byte-identical figure data (seeded; no wall-clock or tmp-dir names in titles or hover).
- `COMMODITIES_QUANT_DEVICE=cpu` and the GPU give the same figure data.
- Notebook size stays under the cap with the extra JSON mimetype.
- No path or machine name leaks into a figure title, annotation or hover text.

---

### Task 1: The test and the scaffold

**Files:**
- Create: `tests/test_gallery_notebook.py`, `notebooks/_build/09_gallery.py`
- Modify: `Makefile` (`nb-09` target, the `.PHONY` list and the `notebooks` aggregate)

**Interfaces:**
- Produces: the generator with `CELLS` (setup cell, `GALLERY_HELPERS` cell defining `SIGNED`, `SEQ`, `fig_base(title, xtitle=None, ytitle=None) -> go.Figure`, then the renderer line); `make nb-09`; the test file's `_figures(nb) -> list[dict]` (plotly JSON of every figure output, in order).

- [ ] **Step 1: Write the failing tests** in `tests/test_gallery_notebook.py` (skip when nbformat is missing, as `test_notebooks.py`): `test_gallery_exists` (path exists), `test_has_fourteen_figures` (`len(_figures(nb)) >= 14`), `test_every_figure_titled` (`layout.title.text` non-empty, and a titled axis or colorbar or `scene` axis), `test_data_tags` (each title contains "seed data" or "synthetic"; the first two figures say "seed data"), `test_figure_json_is_small` (each output JSON < 1 MB). `_figures` reads `application/vnd.plotly.v1+json` outputs of code cells.
- [ ] **Step 2: Run to verify it fails** — `uv run --no-sync pytest tests/test_gallery_notebook.py -q --no-cov`; expected: FAIL (notebook missing).
- [ ] **Step 3: Write the scaffold generator and the Makefile target**, build with `make nb-09` (the notebook has zero figures yet, so `test_gallery_exists` passes and the count test still fails).
- [ ] **Step 4: Commit** — `feat(nb09): scaffold of the gallery notebook and its tests`.

### Task 2: Curves and carry — figures (a), (b)

**Files:** Modify `notebooks/_build/09_gallery.py`.
**Interfaces:** Consumes Task 1 helpers. Produces figures 1-2.

- [ ] **Step 1: Iterate in a scratch script** (scratchpad dir): (a) term structure of CL and ZS at six evenly spaced dates (`load_history`, curve columns as in notebook 01 section 6), contango/backwardation shading by the slope sign; (b) `roll_yield` heatmap of the seed roots over time on `SIGNED` centred at 0.
- [ ] **Step 2: Add a markdown cell (question, "what to see") and one code cell per figure**; titles end "(seed data)".
- [ ] **Step 3: Build** (`make nb-09`) and run the gallery test; the two seed figures must pass the title and data-tag tests.
- [ ] **Step 4: Commit** — `feat(nb09): curves and carry figures`.

### Task 3: Spreads and seasonality — figures (c), (d)

**Files:** Modify `notebooks/_build/09_gallery.py`.
**Consumes:** `expanding_seasonal` (min_years=3), seasonal profile functions from `seasonality`.

- [ ] **Step 1: Iterate in scratch:** (c) a seeded 15-year crush-like margin (annual cycle + noise + slow drift) with its expanding seasonal band (mean ± 1 sd by day of year); (d) a month x year heatmap of a seeded return series with the seasonal profile bars on the right margin (`make_subplots`, shared y).
- [ ] **Step 2: Cells; titles end "(synthetic, seeded)".**
- [ ] **Step 3: Build and test; Step 4: Commit** — `feat(nb09): spreads and seasonality figures`.

### Task 4: Signals and backtest — figures (e)-(h)

**Files:** Modify `notebooks/_build/09_gallery.py`.
**Consumes:** the notebook-04 `synthetic_book` (copy it), `momentum`, `ts_sign`, `cs_rank`, `risk_adjust`, `vol_target`, `backtest`, `performance`, `sweep`.

- [ ] **Step 1: Iterate in scratch:** (e) equity of time-series and cross-sectional momentum, gross and net of 2 bp costs; (f) one figure, two stacked rows: underwater drawdown and rolling 252-day Sharpe; (g) the sweep as a Sharpe heatmap over 8 lookbacks x 6 skips with the best cell marked; (h) per-asset pnl contribution `(positions.shift(1) * panel.pnl).sum()` as sorted bars on `SIGNED`.
- [ ] **Step 2: Cells with a one-line disclaimer ("synthetic data, no trading claim"); Step 3: build and test; Step 4: Commit** — `feat(nb09): signals and backtest figures`.

### Task 5: Relationships — figures (i), (j)

**Files:** Modify `notebooks/_build/09_gallery.py`.
**Consumes:** `lead_lag_matrix`, the notebook-07 cointegrated-triple generator, `kalman_hedge` (name per `llms-full.txt`), OLS hedge.

- [ ] **Step 1: Iterate in scratch:** (i) best-lag heatmap of 12 planted series on `SIGNED` with the p-value in the hover and a star where the Šidák p < 0.05; (j) two rows: spread with z-score bands (±2) and the Kalman hedge ratio against the fixed OLS line.
- [ ] **Step 2: Cells; Step 3: build and test; Step 4: Commit** — `feat(nb09): relationship figures`.

### Task 6: Options and risk — figures (k), (l)

**Files:** Modify `notebooks/_build/09_gallery.py`.
**Consumes:** `surface`, `options` (`black76_price`, `implied_vol`), `risk` (`historical_var`, `parametric_var`, `monte_carlo_var`).

- [ ] **Step 1: Iterate in scratch:** (k) one figure, a 3-D implied-vol surface (strike x expiry) and a 2-D smile slice subplot (`specs` scene + xy); (l) histogram of the long synthetic pnl with VaR and ES lines of the three methods, and a 20-day bootstrap fan (1,000 paths, seeded numpy, commented code, title says "bootstrap").
- [ ] **Step 2: Cells; Step 3: build and test; Step 4: Commit** — `feat(nb09): options and risk figures`.

### Task 7: Deseasonalization — figures (m), (n)

**Files:** Modify `notebooks/_build/09_gallery.py`.
**Consumes:** `harmonic_seasonal`, `seasonal_pca`, `curve_seasonality` helpers, the notebook-08 generators.

- [ ] **Step 1: Iterate in scratch:** (m) the series, its fitted seasonal and the adjusted series in three stacked rows; (n) loadings of the first three PCA factors (level, slope, curvature) raw against deseasonalized, with explained variance in the legend; use the seed ZS/CL constant-maturity set if it has enough contracts, else the notebook-08 synthetic curve (title says which).
- [ ] **Step 2: Cells; Step 3: build and test (all 14 figures now); Step 4: Commit** — `feat(nb09): deseasonalization figures`.

### Task 8: Docs, gate and review

**Files:** Modify `README.md` (Notebooks list), `llms.txt`, `llms-full.txt`, `docs/development.md`, `CHANGELOG.md`.

- [ ] **Step 1: Add `notebooks/09_gallery.ipynb` to the README notebook list, `llms.txt`, `llms-full.txt` and a CHANGELOG line; mention `make nb-09` in `docs/development.md`.**
- [ ] **Step 2: Check the Review Focus:** rebuild twice and compare figure data; run once with `COMMODITIES_QUANT_DEVICE=cpu`; confirm size < 8 MB and no private path (existing tests).
- [ ] **Step 3: `make check`** — expected: ruff and pyrefly clean, all tests pass, coverage >= 90 %.
- [ ] **Step 4: Fresh final review** (code-review at medium on the branch), fix real findings, commit and push, open the PR to `main`.

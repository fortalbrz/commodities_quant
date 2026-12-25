# Regimes and ML in services, CLI and API (D6): plan

Executed inline. **Spec:** [roadmap 1.2.0, D6](../specs/2026-12-25-roadmap-1-2-0-design.md)

**Goal:** the HMM, the CUSUM and the ridge signal on stored data, from every interface, with a clear line between the
rows the model was fitted on and the rows that test it.

## Decisions

- `model_services.py` holds the calculations on a series or a panel; `services.py` loads the data and calls it.
- Window: 756 rows when the history has at least 1,008, otherwise half the history and at least 250. The result carries a
  note when it is short, and then the ridge uses the lookbacks 5, 21 and 63.
- Extra features of the ridge are frames on the panel's dates. A row without one of them gets no prediction. By name, from
  the stores: `carry`, `hedging`, `speculative`, `inventory`.
- `ridge_signal(tail=True)` also predicts the rows after the last full step. Without it the newest days have no signal.
  The default stays as it was.
- Signal `ml` in `backtest`: the sign of the out-of-sample prediction. `lookback` is the training window (0 = automatic).
- Regime report per state: mean and volatility a year, expected length, share of the in-sample and of the out-of-sample rows.

## Review focus

- No look-ahead: changing later rows never changes an earlier probability, prediction or position.
- Histories too short for any window; an asset without a feature; a feature that nobody has.
- API limits: windows, number of assets, NaN as null.

## Tasks

- [x] 1. `ridge_signal(extra=, tail=)`.
- [x] 2. `regime_run`, `ml_run`, signal `ml`.
- [x] 3. Commands `regime` and `ml`, routes `POST /v1/regime` and `/v1/ml`.
- [x] 4. Notebook 18, documents.

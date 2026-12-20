# Deseasonalization: state-of-the-art survey (input to M7)

Author's request (2026-12-20): "1) dessazonalização de séries temporais e 2) dessazonalização de curvas de futuros de
commodities (para multiplos contratos)", then "para M7 procure metodos SOTA". This note surveys the methods; the M7
design (`docs/superpowers/specs/`) will choose among them.

## 1. Time series (daily, trading sessions)

| Method | Idea | Available | Proposed use |
|---|---|---|---|
| MSTL (Bandara, Hyndman, Bergmeir 2021; IJOR 2025) | STL iterated, one seasonal component per period (week, year); robust LOESS | statsmodels `MSTL` | default for series on a regular calendar |
| STR (Dokumentov, Hyndman) | regression decomposition: non-integer periods, covariates, intervals | R only (`stR`) | no; harmonic regression covers the case |
| DSA (Ollech, Bundesbank DP 41/2018) and JDemetra+ 3 high-frequency (fractional airline, `rjd3highfreq`) | official daily adjustment: moving holidays, outliers, fractional period 365.25 | R / Java | reference only (Java dependency) |
| Harmonic (Fourier) regression, period 365.25 calendar days | annual seasonality in calendar time, robust to holidays and missing sessions | in-house (numpy / CuPy) | **default for trading-session series**; expanding (no look-ahead) variant for signals; batched on the GPU |
| Unobserved components (stochastic trigonometric seasonal, Kalman filter and smoother) | seasonality that drifts over time; the filter has no look-ahead | statsmodels `UnobservedComponents` | time-varying seasonality, real-time use |
| Seasonality tests (QS, Kruskal-Wallis / Friedman, Canova-Hansen) | is there seasonality, and is it stable? | in-house / scipy | diagnostics before removing anything |

## 2. Futures curves (many contracts per date)

Key point (Hevia, Petrella and Sola, JAE 2018): deseasonalizing each contract in isolation does not give seasonal
factors that are consistent across maturities. In a futures curve the seasonality is a function of the **delivery
month** T, shared by every contract, not of the trade date t.

| Method | Idea | Proposed use |
|---|---|---|
| Borovkova-Geman (2006) | ln F(t,T) = ln F̄(t) + s(T) + stochastic premium; F̄ the curve's geometric mean; s(T) a deterministic seasonal premium by delivery month | **default**: seasonal factor per delivery month, deseasonalized curve F(t,T)·exp(-s(T)) |
| Sørensen (2002); Schwartz-Smith (2000) with seasonality | log price = deterministic seasonal (Fourier in T) + short-term OU factor + long-term Brownian factor; every contract in a Kalman filter, maximum likelihood | state-space model with the seasonality estimated on the whole curve |
| Dynamic Nelson-Siegel with a seasonal term (Karstanje et al. 2015; Hevia et al.) | level / slope / curvature plus Fourier in maturity | curve fit per date, deseasonalized factors |
| PCA / functional PCA of deseasonalized curves (Tolmasky-Hindanov 2002; Horváth et al. 2020) | remove s(T) first, then PCA / FPCA of constant-position log returns | principal components free of seasonal contamination |

## Proposal (default choice; spec and plan after M6)

- `deseasonalize.py`: `harmonic_fit` (Fourier at 365.25 calendar days, K by AIC/BIC, expanding variant), `mstl`
  (statsmodels, `stats` extra), `seasonality_tests`.
- `curve_seasonality.py`: `seasonal_premium` (Borovkova-Geman by delivery month, optional Fourier smoothing, robust,
  expanding window), `deseasonalize_curve`, a Sørensen-style Kalman model (seasonal + two factors, maximum
  likelihood), seasonal PCA.
- GPU: batched harmonic least squares over many series and many curve dates (`xp`).
- CLI commands and bounded API routes; notebook 08.

## Sources

- MSTL: https://arxiv.org/pdf/2107.13462 ; statsmodels MSTL docs.
- STR: https://robjhyndman.com/seminars/compstat2022/
- DSA: Bundesbank discussion paper 41/2018; `rjd3highfreq` manual; Insee working paper M2024-04.
- Sørensen (2002), J. Futures Markets, doi:10.1002/fut.10017.
- Borovkova and Geman (2006), Rev. Derivatives Research 9, 167-186, doi:10.1007/s11147-007-9008-4.
- Hevia, Petrella and Sola, Bank of England WP 2016; J. Applied Econometrics 2018.
- Karstanje, van der Wel, van Dijk (2015), "Common factors in commodity futures curves".
- Tolmasky and Hindanov (2002), J. Futures Markets.
- Horváth, Liu, Rice, Wang (2020), Int. J. Forecasting 36(2), 646-665.

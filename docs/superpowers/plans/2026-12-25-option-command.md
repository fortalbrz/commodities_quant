# Option models and command (D7): plan

Executed inline (the author asked for autonomous work without review stops).

**Goal:** a second American formula, a SABR smile, Greeks and implied vols for the American models, and one way to price
an option from the shell and the API.

**Spec:** [roadmap 1.2.0, D7](../specs/2026-12-25-roadmap-1-2-0-design.md)

## Global constraints

- NumPy only: the core has no SciPy. `norm_cdf2` (bivariate normal) goes to `special.py`.
- Existing prices do not change. A request to the API without `model` and `style` prices with Black-76, as before.
- Bad rows give NaN and one warning. Bad arguments give `ConfigError` (422 from the API, exit 2 from the command).

## Review focus

- The Bjerksund-Stensland value is that of a real exercise rule: a quadrature of the rule must give the same number.
- It never exceeds the tree by more than the tree's own error. The largest shortfall is measured and written down.
- At rates close to zero: the formula itself, not only the Black-76 branch.
- Tree Greeks: all prices of one Greek come from one lattice, otherwise gamma is noise.
- SABR fits: the density check must look beyond the quoted strikes, where the formula fails first.
- A model that does not price the asked style is refused, never replaced.

## Task 1: `bjs_price`

Files: `special.py`, `option_models.py`, `tests/test_special.py`, `tests/test_option_models_bjs.py`.

- [x] `norm_cdf2(a, b, rho, xp)` against direct integration, relative error included.
- [x] `bjs_price(f, k, t, sigma, r, is_call)`, floored at the European and the intrinsic value.

## Task 2: Greeks, implied vol and the choice of model

Files: `option_models.py`, `tests/test_option_models_greeks.py`.

- [x] `american_greeks(..., model, steps)`: central differences; the tree moves by nodes and steps of its own lattice.
- [x] `american_implied_vol(price, ..., model, steps)`: bracketed root search on the log of the vol.
- [x] `resolve_model(model, style)`, `price_option(...) -> OptionValue`, `option_vol(...)`.

## Task 3: SABR

Files: `option_models.py`, `tests/test_option_models_sabr.py`.

- [x] `sabr_vol` (Hagan 2002, lognormal) and `sabr_normal_vol` (beta 0, any sign of the forward).
- [x] `sabr_fit(f, k, t, vol, beta, normal) -> SabrFit` with `min_g`, `butterfly_ok` and the strikes that fail.

## Task 4: command and API

Files: `cli.py`, `api.py`, `tests/test_cli.py`, `tests/test_option_models_api.py`.

- [x] `price-option --forward --strike --years (--vol | --price) [--rate] [--put] [--model] [--style] [--steps]`.
- [x] `POST /v1/options/price`: models `bjs` and `tree`, `style`, `steps`; Greeks for every model; work limits.

## Task 5: notebook and documents

- [x] Notebook 14, section 6; its test.
- [x] CHANGELOG, `llms-full.txt`, `llms.txt`, README, `sdk_quick_start.md`, `future_features.md`, `roadmap.md`,
  `architecture.md`.

## Review of 2026-12-25: what changed

- [x] Shortfall of `bjs_price` measured again on a grid that reaches 20 % from the money and holds the worst rates and
  maturities. The first grid stopped at 10 % and gave numbers that were too small. The test now checks both sides.
- [x] `norm_cdf2` for `rho < 0`: one start value, symmetric in the arguments, never a difference of numbers close to 1;
  128 nodes; infinite arguments. The tests compare with `rtol=0`: the default hid an error of 2.5e-10.
- [x] `sabr_fit` with strikes close to the money: every start and every step gets the level of the quotes. A higher
  step cap alone left some smiles unsolved. A search that does not settle is reported.
- [x] Which American formula is closer is stated by expiry.
- [x] Notebook 14: the largest shortfall near the money by expiry (one figure), and a SABR fit of narrow strikes.

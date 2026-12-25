# American quotes, and two small limits: design

**Why.** CBOT grain and many energy options are American, but `iv`, `quotes_with_vols` and the surfaces read every quote as
European. With a positive rate an American premium holds an early-exercise value, so its Black-76 vol is too high. The
American solvers already exist (`option_vol`); the quote path does not reach them.

**Goals**

1. `implied_vols(quotes, rate, device, model="black76", steps=500)`, and the same two arguments in `quotes_with_vols`,
   `surface_from_quotes`, `commodities-quant iv --model/--steps` and the two API routes. Keys `model` and `steps` in
   `[parameters.iv]`.
2. `factor_attribution`: a constant factor has beta NaN, share 0 and a warning; the intercept is no longer split with it.
3. `survivorship_bias().mean_bias`: a partial first or last year weighs by its sessions, not as a full year.

**Non-goals.** `bachelier` for quotes (its vol is in price units, while `k = ln(K / F)` and the surfaces are lognormal:
refused, with a message). A `style` argument (the model says it). Any change of default: `black76` stays.

**Approaches.** (a) one `model` argument on the existing path (chosen: the least surface, the same names as `price-option`);
(b) a column `style` per quote (real chains mix products, but one file per root is the rule here); (c) convert American
premiums to European first and keep the rest (the same solve, one more object to explain).

**Limits.** The American solve takes about 15 prices a quote, on the CPU. The API counts them against the limits that
`/v1/options/price` already has.

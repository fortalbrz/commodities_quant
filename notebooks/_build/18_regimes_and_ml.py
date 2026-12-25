"""Generator of notebooks/18_regimes_and_ml.ipynb: regimes and the walk-forward ridge through the services.

Run from the repo root::

    make nb-18
    uv run --group notebooks --all-extras python notebooks/_build/18_regimes_and_ml.py [--no-exec]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import ROOT, SETUP_CELL, build, code, md  # noqa: E402

HELPERS = '''
# --- Helpers: one look for every figure --------------------------------------------------------------------------
import numpy as np

from commodities_quant import services
from commodities_quant.config import load_settings
from commodities_quant.model_services import ml_report, regime_report
from commodities_quant.panel import asset_panel

pio.renderers.default = "plotly_mimetype+notebook_connected"
BLUE, ORANGE, GREEN, RED, GREY = COLORS[0], COLORS[1], COLORS[2], "#ec4647", "#8a8f98"
pio.templates["cq"].layout.legend.update(y=-0.25, yanchor="top")
pio.templates["cq"].layout.margin.b = 100
settings = load_settings()
'''

CELLS = [
    md("""
    # Regimes and machine learning, in and out of sample

    `commodities-quant regime` and `commodities-quant ml` run the library's models on stored data. Both reports keep apart the
    rows a model was fitted on and the rows that test it. The first three sections plant an answer and check that it is
    found; the last one runs on the shipped curves.

    | # | Section | Function |
    |---|---|---|
    | 1 | Calm and stressed spells | `regime_report`, `services.regime_run` |
    | 2 | A shift in the mean | `cusum` |
    | 3 | A feature the prices do not show | `ml_report`, `services.ml_run` |
    | 4 | On the shipped soybean curve | the same services |

    Titles say what the data is: **synthetic, seeded** or **seed data**.
    """),
    code(SETUP_CELL),
    code(HELPERS),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 1. Calm and stressed spells  *(synthetic, seeded)*

    **Question.** Can the model tell, on each day, whether the market is stressed?

    **Setup.** Returns have a volatility of 1 % a day in calm spells and 3 % in stressed ones, planted in blocks. The hidden
    Markov model is fitted on the first 756 rows. Every probability uses the data up to its own day; only the rows after
    the dotted line are a fair test, because the parameters saw the others.
    """),
    code("""
    rng = np.random.default_rng(18)
    N = 1500
    DAYS = pd.bdate_range("2019-01-01", periods=N)
    STRESSED = (np.arange(N) // 100) % 3 == 2
    RET = pd.Series(rng.normal(0, np.where(STRESSED, 0.03, 0.01)), index=DAYS)
    REG = regime_report(RET, "planted")
    CALLED = REG.result.prob[1] > 0.5
    OUT = ~REG.result.in_sample.to_numpy()
    right = (CALLED.to_numpy() == STRESSED)[OUT].mean()
    print(f"RESULT fit_rows {REG.fit_rows}")
    print(f"RESULT right_out_of_sample {right:.3f}")
    print(f"RESULT stressed_volatility {REG.states.loc[1, 'volatility'] / 252**0.5:.4f}")
    display(REG.states.round(3))
    fig = go.Figure()
    fig.add_scatter(x=DAYS, y=STRESSED.astype(float), mode="lines", line=dict(width=0), fill="tozeroy",
                    fillcolor="rgba(236,70,71,0.20)", name="stressed (planted)")
    fig.add_scatter(x=DAYS, y=REG.result.prob[1], mode="lines", line=dict(color=BLUE, width=1.5), name="probability of stress")
    fig.add_vline(x=DAYS[REG.fit_rows].timestamp() * 1000, line=dict(color="#191919", width=2, dash="dot"),
                  annotation_text="out of sample from here")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="probability", tickformat=".0%")
    fig.update_layout(title="The filter follows the planted spells, also on rows it was not fitted on (synthetic, seeded)")
    show(fig, 440)
    """),
    md("""
    **What to see.** The blue line jumps up inside the shaded spells. It needs a few days at each change: a single large
    return is not yet a regime. The table gives each state's volatility a year, the expected length of a stay and its share
    of the rows in and out of sample.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 2. A shift in the mean  *(synthetic, seeded)*

    **Question.** When does the average return change?

    **Setup.** The mean moves from zero to half a standard deviation a day at row 600. CUSUM adds up the standardised returns
    beyond an allowance and raises a flag when the sum passes a threshold. The allowance is half the shift worth finding,
    here 0.25; with an allowance as large as the shift the sum would not grow.
    """),
    code("""
    SHIFTED = pd.Series(rng.normal(0, 0.01, 1000) + np.where(np.arange(1000) >= 600, 0.005, 0.0), index=DAYS[:1000])
    CUS = regime_report(SHIFTED, "shift", k=0.25, h=8.0).shifts
    FLAGS = CUS.index[CUS["signal"] != 0]
    after = [d for d in FLAGS if d >= DAYS[600]]
    print(f"RESULT false_alarms {len(FLAGS) - len(after)}")
    print(f"RESULT delay_rows {DAYS.get_loc(after[0]) - 600}")
    fig = go.Figure()
    fig.add_scatter(x=CUS.index, y=CUS["s_pos"], mode="lines", line=dict(color=BLUE, width=2), name="upward sum")
    fig.add_scatter(x=CUS.index, y=CUS["s_neg"], mode="lines", line=dict(color=ORANGE, width=2), name="downward sum")
    fig.add_vline(x=DAYS[600].timestamp() * 1000, line=dict(color="#191919", width=2, dash="dot"), annotation_text="planted shift")
    fig.add_hline(y=8, line=dict(color=GREY, width=1, dash="dash"))
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="standard deviations")
    fig.update_layout(title="The upward sum crosses the threshold soon after the shift (synthetic, seeded)")
    show(fig, 420)
    """),
    md("""
    **What to see.** Before the shift the sums wander, and twice in 600 days one of them crosses the threshold by chance.
    After the shift the upward sum climbs steadily and restarts at each flag; the first comes within about a month. A lower
    threshold is faster and gives more false alarms.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 3. A feature the prices do not show  *(synthetic, seeded)*

    **Question.** Does an outside feature, such as positioning or inventories, add to past returns?

    **Setup.** Three assets whose next return depends a little on a driver that past returns do not reveal. The ridge is
    fitted on a rolling window and scored only on later rows. The **information coefficient** is the correlation between
    prediction and outcome. On stored data, `features=["hedging"]` or `--feature inventory` adds such a driver.
    """),
    code("""
    DRIVER = pd.DataFrame(rng.normal(size=(N, 3)), index=DAYS, columns=list("ABC"))
    MOVES = 0.01 * (0.25 * DRIVER.shift(1).fillna(0.0) + rng.normal(size=(N, 3)))
    PANEL = asset_panel({a: pd.DataFrame({"base_date": DAYS, "ret": MOVES[a].to_numpy()}) for a in "ABC"})
    PLAIN = ml_report(PANEL, horizon=1)
    RICH = ml_report(PANEL, {"driver": DRIVER}, horizon=1)
    print(f"RESULT ic_returns_only {PLAIN.result.ic:.3f}")
    print(f"RESULT ic_with_driver {RICH.result.ic:.3f}")
    print(f"RESULT first_prediction_row {DAYS.get_loc(RICH.first_prediction)}")
    fig = go.Figure()
    for run, name, colour in ((PLAIN, "past returns only", GREY), (RICH, "with the driver", BLUE)):
        held = np.sign(run.pred).shift(1)
        gain = (held * MOVES).mean(axis=1).fillna(0.0).cumsum()
        fig.add_scatter(x=gain.index, y=gain, mode="lines", line=dict(color=colour, width=2.5), name=name)
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="cumulative return, no costs", tickformat=".0%")
    fig.update_layout(title="The model is flat until its first out-of-sample row (synthetic, seeded)")
    show(fig, 440)
    """),
    md("""
    **What to see.** Both lines are flat for the first 756 rows. After that the model with the driver earns steadily and the
    other goes nowhere, because there is nothing in past returns to find. A real driver is never this clean: an information
    coefficient of a few hundredths is already good.
    """),
    # ---------------------------------------------------------------------------------------------------------------
    md("""
    ---
    ## 4. On the shipped soybean curve  *(seed data)*

    **Question.** What do the services say on a real but short history?

    **Setup.** `services.regime_run(settings, "ZS")` and `services.ml_run(settings, ["ZS"])`. The shipped curve has about 400
    days, so the window falls to 250 rows and the report says so. Only soybeans have enough returns here; the other shipped
    roots get no prediction.
    """),
    code("""
    with captured_logs():
        SOY = services.regime_run(settings, "ZS")
        ML = services.ml_run(settings, ["ZS"])
    print(SOY.note)
    print(f"RESULT seed_fit_rows {SOY.fit_rows}")
    print(f"RESULT seed_predictions {ML.result.n_obs}")
    display(SOY.states.round(3))
    prob = SOY.result.prob
    fig = go.Figure()
    fig.add_scatter(x=prob.index, y=prob[1], mode="lines", line=dict(color=BLUE, width=2), name="probability of the volatile state")
    fig.add_vline(x=prob.index[SOY.fit_rows].timestamp() * 1000, line=dict(color="#191919", width=2, dash="dot"),
                  annotation_text="out of sample from here")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="probability", tickformat=".0%")
    fig.update_layout(title="Soybeans: short bursts, not spells, on one year of fitting (seed data)")
    show(fig, 420)
    """),
    md("""
    **What to see.** The volatile state lasts a couple of days, so it marks single large moves rather than a regime. With 250
    rows the model cannot learn more. This checks the plumbing; it is not a finding about soybeans.
    """),
]

if __name__ == "__main__":
    build(CELLS, ROOT / "notebooks" / "18_regimes_and_ml.ipynb")

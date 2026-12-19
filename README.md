# commodities-quant

**Commodity futures research toolkit: curves and rolls, spreads, seasonality, signals, backtests, options and risk.**

> Machine-readable docs for LLMs and agents: [`llms.txt`](llms.txt), [`llms-full.txt`](llms-full.txt),
> [`AGENTS.md`](AGENTS.md).

Status: **alpha, M1a (free data layer)**. Futures curves for any listed product from free sources (Yahoo, B3), a
generic constant-position backfill and a CLI; the research features arrive milestone by milestone
([roadmap](docs/roadmap.md)). Walkthrough: [`notebooks/01_data_layer.ipynb`](notebooks/01_data_layer.ipynb).

## Contents

1. [Why](#why)
2. [Install](#install)
3. [Quick start](#quick-start)

## Why

* **Futures mechanics you can trust.** Explicit roll schedules, contract units and multipliers, and no-look-ahead tests
  stop the silent errors that inflate commodity backtests.
* **One library from curve to risk.** Term structure, spreads, seasonality, signals, backtests, options and VaR share
  one data model, so results compose without glue code.
* **Uses your GPU when you have one.** Heavy array work runs on CuPy on an NVIDIA GPU and fall back to NumPy without code
  changes; both paths are tested against each other.

## Install

```bash
# Not on PyPI yet (published when the roadmap is complete): install from GitHub.
uv add "commodities-quant[all] @ git+https://github.com/fortalbrz/commodities_quant"   # core (numpy) + CLI
uv add "commodities-quant[gpu] @ git+https://github.com/fortalbrz/commodities_quant"   # + CuPy (CUDA 13, driver >= 580)
```

## Quick start

Products are metadata: corn, wheat, soybeans, coffee, sugar, WTI and natural gas ship built in, and any other root is a
table in `config.toml` (see [development guide](docs/development.md#adding-an-instrument)).

```bash
commodities-quant instruments                 # the configured products
commodities-quant fetch KC                    # fetch coffee curves (Yahoo) into data/curves/kc_curve_history.parquet
commodities-quant show KC                     # the latest curve, with its unit
commodities-quant backfill ZS --n-positions 18  # constant positions SB01..SB18 into data/backfill/
```

```python
import datetime as dt

from commodities_quant.backfill import backfill_history, to_wide
from commodities_quant.config import load_settings
from commodities_quant.fetch import fetch_history
from commodities_quant.storage import load_history

settings = load_settings()  # ./config.toml if present, else defaults
zs = settings.spec("ZS")
history = load_history(settings.history_path("ZS"))
wide = to_wide(backfill_history(history, zs, n_positions=18))  # base_date x SB01..SB18

result = fetch_history(settings.spec("CL"), dt.date(2026, 12, 1), dt.date(2026, 12, 7), settings)
print(result.history.tail(), result.errors)
```

GPU backend:

```python
import commodities_quant as cq

xp = cq.array_module()  # CuPy if a CUDA GPU is usable, else NumPy
settle = xp.asarray([78.4, 79.1, 80.3, 79.6])
log_returns = xp.diff(xp.log(settle))
print(cq.gpu_available(), cq.to_numpy(log_returns))
```

Force a device with `array_module("cpu")` / `array_module("gpu")` or the `COMMODITIES_QUANT_DEVICE` environment
variable. Command line (extra `cli`): `commodities-quant --help`.

## Author

- **Jorge Albuquerque** — GitHub: [fortalbrz/commodities_quant](https://github.com/fortalbrz/commodities_quant)

## License

[`MIT`](LICENSE)

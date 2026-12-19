# commodities-quant

**Commodity futures research toolkit: curves and rolls, spreads, seasonality, signals, backtests, options and risk.**

> Machine-readable docs for LLMs and agents: [`llms.txt`](llms.txt), [`llms-full.txt`](llms-full.txt),
> [`AGENTS.md`](AGENTS.md).

Status: **alpha, M0 (skeleton)**. The compute backend and CLI shell exist; the research features arrive milestone by
milestone ([roadmap](docs/roadmap.md)).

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

```python
import commodities_quant as cq

xp = cq.array_module()  # CuPy if a CUDA GPU is usable, else NumPy
settle = xp.asarray([78.4, 79.1, 80.3, 79.6])
log_returns = xp.diff(xp.log(settle))
print(cq.gpu_available(), cq.to_numpy(log_returns))
```

Force a device with `array_module("cpu")` / `array_module("gpu")` or the `COMMODITIES_QUANT_DEVICE` environment
variable. Command line (extra `cli`): `commodities-quant --version`.

## Author

- **Jorge Albuquerque** — GitHub: [fortalbrz/commodities_quant](https://github.com/fortalbrz/commodities_quant)

## License

[`MIT`](LICENSE)

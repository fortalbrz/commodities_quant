# Development guide

```bash
uv sync --all-extras         # core + dev group + extras
cp .env.example .env         # secrets; .env is git-ignored
make check                   # format → lint → typecheck → test (CI order)
make help                    # every task
```

`uv` only (never bare `pip`); commit `uv.lock`. Python ≥ 3.10.

## Conventions
- Absolute imports, Google docstrings, lazy `%` logging, no `print` outside the CLI — enforced by `ruff.toml`.
- One `logger = logging.getLogger(__name__)` per module.
- Tests: offline by default (fakes, `tmp_path`); real services behind `@pytest.mark.live`.
- Every new env var / config key goes into `.env.example` / `config.example.toml` and `llms-full.txt`.

## Adding a feature
1. Brainstorm → `docs/superpowers/specs/…-design.md` → plan in `docs/superpowers/plans/`.
2. Tests first, then code; run `make check`.
3. Update `docs/architecture.md`, `docs/roadmap.md`, `README.md`, `llms.txt`, `llms-full.txt`.

## GPU
- `uv sync --all-extras` installs CuPy (`gpu` extra, CUDA 13). Check: `uv run python -c "import commodities_quant as cq; print(cq.gpu_available())"`.
- Tests: GPU parity tests run when a device is usable and skip otherwise; the CPU fallback is always tested with fakes.
- Write kernels against `xp = array_module(device)`; benchmark GPU paths with `cupyx.profiler.benchmark` (it synchronises)
  on representative sizes and record the result in the spec before keeping a GPU path.

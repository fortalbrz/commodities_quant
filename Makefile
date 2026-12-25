# commodities-quant: common tasks. `make help` lists them. Requires uv (https://docs.astral.sh/uv/).
.DEFAULT_GOAL := help
UV ?= uv
RUN := $(UV) run

.PHONY: help sync fmt lint typecheck test check ci cov live graph build dist-check serve clean publish notebooks nb-01 nb-02 nb-03 nb-04 nb-05 nb-06 nb-07 nb-08 nb-09 nb-10 nb-11 nb-12 nb-13 nb-14 nb-15 nb-16 nb-17 nb-18 nb-19

help: ## Show this help
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

sync: ## Install dependencies (core + dev + all extras)
	$(UV) sync --all-extras

# ---- quality gate (CI failure fix order: fmt -> lint -> typecheck -> test) ----
fmt: ## Format code
	$(RUN) ruff format .

lint: ## Lint and auto-fix
	$(RUN) ruff check . --fix

typecheck: ## Static type check (pyrefly)
	$(RUN) pyrefly check

test: ## Offline tests (stop on first failure, 90 % coverage gate)
	$(RUN) pytest -x

check ci: fmt lint typecheck test ## Full CI order

cov: ## Offline tests with an HTML coverage report
	$(RUN) pytest --cov-report=html

live: ## Live tests (real services; opt-in)
	$(RUN) pytest -m live --no-cov -s

# ---- notebooks (generators execute headless and store the outputs; every feature ships one) ----
NB := $(UV) run --group notebooks --all-extras python notebooks/_build

nb-01: ## notebooks/01_data_layer.ipynb (offline, about 30 s)
	$(NB)/01_data_layer.py

nb-02: ## notebooks/02_rolls_and_carry.ipynb (offline, about 20 s)
	$(NB)/02_rolls_and_carry.py

nb-05: ## notebooks/05_options_and_risk.ipynb (offline, about 90 s on the CPU; COMMODITIES_QUANT_DEVICE=cpu skips the GPU cells)
	$(NB)/05_options_and_risk.py

nb-04: ## notebooks/04_signals_and_backtest.ipynb (offline, about 60 s)
	$(NB)/04_signals_and_backtest.py

nb-03: ## notebooks/03_spreads_and_seasonality.ipynb (offline, about 30 s)
	$(NB)/03_spreads_and_seasonality.py

nb-06: ## notebooks/06_http_api.ipynb (offline, in-process client, about 30 s)
	$(NB)/06_http_api.py

nb-07: ## notebooks/07_relationships.ipynb (offline, about 40 s; COMMODITIES_QUANT_DEVICE=cpu skips the GPU cells)
	$(NB)/07_relationships.py

nb-08: ## notebooks/08_deseasonalization.ipynb (offline, about 20 s)
	$(NB)/08_deseasonalization.py

nb-09: ## notebooks/09_gallery.ipynb (offline, about 60 s)
	$(NB)/09_gallery.py

nb-10: ## notebooks/10_validation.ipynb (offline, about 60 s)
	$(NB)/10_validation.py

nb-11: ## notebooks/11_commodity_signals.ipynb (offline, about 90 s)
	$(NB)/11_commodity_signals.py

nb-12: ## notebooks/12_portfolio.ipynb (offline, about 30 s)
	$(NB)/12_portfolio.py

nb-13: ## notebooks/13_execution.ipynb (offline, about 30 s)
	$(NB)/13_execution.py

nb-14: ## notebooks/14_option_models.ipynb (offline, about 30 s)
	$(NB)/14_option_models.py

nb-15: ## notebooks/15_risk_models.ipynb (offline, about 30 s)
	$(NB)/15_risk_models.py

nb-16: ## notebooks/16_infrastructure.ipynb (offline, about 30 s)
	$(NB)/16_infrastructure.py

nb-17: ## notebooks/17_public_data.ipynb (offline, about 30 s)
	$(NB)/17_public_data.py

nb-18: ## notebooks/18_regimes_and_ml.ipynb (offline, about 30 s)
	$(NB)/18_regimes_and_ml.py

nb-19: ## notebooks/19_paper.ipynb (offline, about 45 s)
	$(NB)/19_paper.py

notebooks: nb-01 nb-02 nb-03 nb-04 nb-05 nb-06 nb-07 nb-08 nb-09 nb-10 nb-11 nb-12 nb-13 nb-14 nb-15 nb-16 nb-17 nb-18 nb-19 ## Rebuild every notebook

# ---- knowledge graph: scope to src/ ----
graph: ## Build the graphify knowledge graph of src/
	graphify update src

# ---- packaging ----
build: ## Build sdist and wheel
	$(UV) build

dist-check: ## Build, check the metadata (twine) and smoke-test the wheel in a scratch environment
	rm -rf dist .dist-check
	$(UV) build
	uvx twine check dist/*
	$(UV) venv -q .dist-check
	$(UV) pip install -q --python .dist-check "$$(ls dist/*.whl)[cli,api]"
	$(UV) run -q --no-project --python .dist-check commodities-quant --version
	$(UV) run -q --no-project --python .dist-check commodities-quant serve --help > /dev/null

serve: ## Serve the HTTP API on http://127.0.0.1:8765 (Ctrl+C stops)
	$(RUN) commodities-quant serve

clean: ## Remove caches and build output
	rm -rf build dist .dist-check .pytest_cache .ruff_cache htmlcov .coverage *.egg-info src/*.egg-info
	find . -name __pycache__ -type d -not -path "./.venv/*" -prune -exec rm -rf {} +

publish: build ## Publish to PyPI using the UV_PUBLISH_TOKEN environment variable
	$(UV) publish

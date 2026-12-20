# CLAUDE.md

All collaboration guidelines live in **[AGENTS.md](AGENTS.md)**. Project overview for LLMs: [llms.txt](llms.txt).

CI fix order: `make check` (= `uv run ruff format .` → `uv run ruff check . --fix` → `uv run pyrefly check` → `uv run pytest -x`).

**Always use the superpowers skills** (brainstorming → writing-plans → test-driven-development → verification) for every change.

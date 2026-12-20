# CLI output with Rich Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Readable Rich output for the `commodities-quant` CLI that stays plain and complete when piped.

**Architecture:** `src/commodities_quant/_ui.py` owns every Rich object (console, tables, message styles, spinner);
`cli.py` calls it instead of `typer.echo` / `DataFrame.to_string`.

**Tech Stack:** Typer 0.29 (Rich help), Rich >= 13.8.

**Spec:** `docs/superpowers/specs/2026-12-20-cli-rich-output-design.md`

## Global Constraints

- Message text, stream and exit codes unchanged; `tests/test_cli.py` passes unmodified.
- Not a terminal: no ANSI escapes, width 200, `soft_wrap` for messages.
- Data text printed as `rich.text.Text` (no markup); ASCII only.
- `pretty_exceptions_show_locals=False`.

## Review Focus

1. A cell or message holding `[...]` prints literally (Task 1, `test_markup_is_not_interpreted`).
2. Piped output has no escape codes and long lines are not wrapped (Task 2, `test_piped_output_is_plain`).
3. A wide table (spreads' legs) is not truncated when piped (Task 1, `test_wide_table_not_truncated`).
4. NaN, NaT, None and floats render sensibly in tables (Task 1, `test_table_cells`).
5. Help shows the panels and every command (Task 2, `test_help_panels`).

---

### Task 1: `_ui.py`

**Interfaces — Produces:** `console(stderr=False) -> Console`; `table(frame, title=None, floatfmt="{:.4g}") ->
Table`; `kv_table(mapping, title=None) -> Table`; `show(renderable) -> None`; `ok/warn/problem/info(msg) -> None`
(stdout); `error(msg) -> None` (stderr, `error: ` prefix); `status(msg)` context manager (spinner on a terminal
only).

- [ ] Tests `tests/test_ui.py`: `test_table_cells` (NaN -> `nan`, midnight Timestamp -> date, floats with floatfmt,
  ints plain, right-justified numeric columns), `test_markup_is_not_interpreted`, `test_wide_table_not_truncated`,
  `test_console_width_when_not_a_terminal` (200), `test_messages_plain_when_piped` (no `\x1b`), `test_status_noop_when_not_a_terminal`.
- [ ] RED, implement, GREEN; gate; commit `feat(cli): rich output helpers`.

### Task 2: `cli.py` on `_ui`

- [ ] Tests in `tests/test_cli.py` (added, none changed): `test_help_panels`, `test_piped_output_is_plain`
  (instruments, show, backtest, risk: no `\x1b`), `test_no_locals_in_tracebacks`, `test_risk_table_and_notes`.
- [ ] RED, implement (panels, `rich_markup_mode="rich"`, `pretty_exceptions_show_locals=False`, RichHandler logging,
  every echo/table through `_ui`, spinner on fetch/backtest/sweep/iv/risk, `rich` in the `cli` extra), GREEN; gate;
  commit `feat(cli): rich tables, colours and help panels`.

### Task 3: notebooks and docs

- [ ] Rebuild notebooks that print CLI output (01-05) CPU-only; read the CLI cells; README / llms-full / development
  note on the output; `make check`; commit `docs(cli): rich output`.

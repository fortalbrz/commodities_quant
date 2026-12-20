# CLI output with Rich — design (short)

**Request (author, 2026-12-20):** "make cli interface prety using typer and rich".

**Intent.** The `commodities-quant` command line is read by people in a terminal: tables, results and problems
should be easy to scan, while the same commands stay safe to pipe and script (plain text, nothing truncated, same
exit codes, same message text).

**Goals.**
- Help grouped into panels (Data, Curves and spreads, Research, Options and risk, Server).
- Every table printed today (`instruments`, `spreads`, `show`, `seasonal`, `sweep`, backtest statistics, risk
  results, ATM vols of `iv`) becomes a Rich table: bold header, numbers right-aligned, NaN shown as `nan`.
- Messages coloured by kind: success green (`wrote`, `fetched`, `saved`), warnings yellow (`warning:`, skipped
  assets, notes), problems red (`nothing ...`, `no data ...`, `could not save ...`, errors), other lines plain.
- A spinner on stderr while long work runs (fetch, backtest, sweep, iv, risk), only on a terminal.
- Log records rendered by Rich's handler (levels coloured), on stderr.

**Constraints.**
- Message text, stream (stdout / stderr) and exit codes unchanged; scripts and the tests keep working.
- Not a terminal (pipe, file, test runner): no colour or escape codes, a 200-column width so tables and lines are
  never wrapped or truncated; `NO_COLOR` is honoured (Rich).
- Data and user text is printed as plain `Text`, never parsed as Rich markup (a name like `[api]` stays literal).
- ASCII only in what we print (Windows consoles in cp1252); Rich's safe box drawing handles legacy encodings.
- Typer's pretty tracebacks never show local variables (`pretty_exceptions_show_locals=False`): locals can hold
  configuration and credentials, which are never printed (AGENTS.md).
- `rich` is declared in the `cli` extra (imported directly now; it already comes with `typer`).

**Non-goals.** A TUI, interactive prompts, a JSON output mode, themes.

## Approaches

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | A small private module `_ui.py` (console factory, frame → table, message helpers, spinner) used by `cli.py` | One place decides styling and the pipe-safe width; commands stay thin |
| B | `rich-click` | Another dependency for help styling Typer already does |
| C | Rich calls inline in every command | Styling rules repeated in 15 commands; the pipe-safe width easy to forget |

Calls made (autonomous period, recommended option): approach A; panel names above; `nan` for missing values (what
pandas printed before); risk notes printed under the table as warning lines rather than in a cell, so a long note is
never wrapped inside a column.

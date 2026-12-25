# Every parameter in the configuration file: plan

Executed inline. **Request of the author, 2026-12-25:** every parameter, cost limits included, belongs in the TOML
configuration file.

**Goal:** the defaults of every service, command and API route live in `parameters.toml` and can be overridden in
`config.toml` under `[parameters.<section>]`. Precedence: argument > `config.toml` > package.

## Decisions

- One section per service. `@configured(section)` fills what the caller leaves out, so SDK, CLI and API agree.
- CLI: a command class puts the section in click's `default_map` before parsing. `--help` then shows the configured value.
- API: request bodies are completed before validation, so the size limits also apply to configured values.
- A test compares `parameters.toml` with the signatures: a new default outside the file fails.
- `parameters` lists every value and where it comes from.
- Not parameters: API keys (environment only), numerical tolerances and iteration limits, facts about a source (publication
  delays, exchange calendars), and the size limits that protect the API server.

## Review focus

- "none" (not set) against null, zero and false; integers where a fraction makes no sense.
- A wrong value stops with one line and exit 2, in every command.
- Two applications with different settings in one process.

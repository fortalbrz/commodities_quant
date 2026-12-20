"""Command line ``commodities-quant`` (extra ``cli``): a thin shell, no business logic. The library never imports it.

Every command is a non-stop batch: data problems are logged and reported through the exit code (``0`` success,
``1`` nothing fetched / file missing / save failed, ``2`` bad arguments or configuration), never as a traceback.
Any root defined in ``instruments.toml`` or in the ``[instruments]`` table of ``config.toml`` works.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Annotated, Any, NoReturn

import pandas as pd
import typer

from commodities_quant import __version__
from commodities_quant.backfill import backfill_files
from commodities_quant.carry import roll_yield
from commodities_quant.config import Settings, load_settings
from commodities_quant.continuous import continuous_series
from commodities_quant.contracts import MONTH_CODES, ContractSpec
from commodities_quant.errors import ConfigError, ContractError
from commodities_quant.fetch import fetch_history
from commodities_quant.providers import PROVIDERS
from commodities_quant.storage import load_frame, load_history, merge_history, save_frame, save_history

#: Calendar days fetched back from ``--end`` when no history is stored yet and ``--start`` is omitted.
DEFAULT_SPAN_DAYS = 30
#: Default number of constant positions kept by ``backfill``.
DEFAULT_N_POSITIONS = 18

app = typer.Typer(add_completion=False, help="Commodity futures research toolkit.")

Root = Annotated[str, typer.Argument(help="Product root, e.g. ZS, KC, CL (case-insensitive).")]
Config = Annotated[Path | None, typer.Option("--config", help="config.toml (default: discovery, see the docs).")]
Input = Annotated[Path | None, typer.Option("--input", help="History parquet (default: the stored history).")]
Output = Annotated[Path | None, typer.Option(help="Parquet to write (default: under data_dir).")]


def _today() -> dt.date:
    """Today's date (the only clock of the CLI; tests monkeypatch it).

    Returns:
        The local calendar date.
    """
    return dt.date.today()


def _factories() -> Mapping[str, Callable[..., Any]]:
    """Provider factories (tests monkeypatch it).

    Returns:
        The provider registry.
    """
    return PROVIDERS


def _fail(message: str, code: int = 2) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code)


def _settings(config: Path | None) -> Settings:
    """Load the settings; a configuration problem exits with code 2.

    Args:
        config: ``--config`` as given.

    Returns:
        The settings.
    """
    try:
        return load_settings(config)
    except ConfigError as exc:
        _fail(str(exc))


def _load(config: Path | None, root: str) -> tuple[Settings, ContractSpec]:
    """Settings and the spec of ``root``; an unknown root or bad configuration exits with code 2.

    Args:
        config: ``--config`` as given.
        root: Product root.

    Returns:
        ``(settings, spec)``.
    """
    settings = _settings(config)
    try:
        return settings, settings.spec(root)
    except ContractError as exc:
        _fail(str(exc))


def _parse_date(value: str | None, name: str) -> dt.date | None:
    if value is None:
        return None
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        _fail(f"{name} must be an ISO date (YYYY-MM-DD), got {value!r}")


def _sessions(spec: ContractSpec, first: dt.date, last: dt.date) -> list[dt.date]:
    """Trading sessions of ``spec`` in ``[first, last]``.

    Args:
        spec: The product (its calendar).
        first: First day.
        last: Last day.

    Returns:
        The session days, ascending (empty when ``first > last``).
    """
    days = (first + dt.timedelta(days=i) for i in range((last - first).days + 1))
    return [d for d in days if spec.is_session(d)]


def _months(spec: ContractSpec) -> str:
    return "".join(MONTH_CODES[m] for m in spec.months)


@app.callback(invoke_without_command=True)
def root(
    ctx: typer.Context,
    version: Annotated[bool, typer.Option("--version", help="Show the version and exit.")] = False,
    verbose: Annotated[bool, typer.Option("-v", "--verbose", help="Debug logging.")] = False,
) -> None:
    """Commodity futures research toolkit: fetch curves, backfill constant positions, show curves."""
    if version:
        typer.echo(f"commodities-quant {__version__}")
        raise typer.Exit
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        return
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.command()
def fetch(
    product: Root,
    start: Annotated[str | None, typer.Option(help="First date (default: day after the last stored date).")] = None,
    end: Annotated[str | None, typer.Option(help="Last date (default: today).")] = None,
    config: Config = None,
    out: Annotated[Path | None, typer.Option(help="History parquet (default: <data_dir>/curves/...).")] = None,
) -> None:
    """Fetch a curve history from the root's providers (first provider wins) and merge it into the parquet."""
    settings, spec = _load(config, product)
    target = out if out is not None else settings.history_path(spec.root)
    last = _parse_date(end, "--end") or _today()
    first = _parse_date(start, "--start")
    stored = load_history(target)
    incremental = first is None
    if first is None:
        if stored.empty:
            first = last - dt.timedelta(days=DEFAULT_SPAN_DAYS)
        else:
            first = stored["base_date"].max().date() + dt.timedelta(days=1)
            if not _sessions(spec, first, last):
                typer.echo(f"{spec.root}: already up to date ({target} ends on {first - dt.timedelta(days=1)})")
                return
    if first > last:
        _fail(f"--start {first} is after --end {last}")
    try:
        result = fetch_history(spec, first, last, settings, _factories())
    except ConfigError as exc:
        _fail(str(exc))
    if result.failed_dates:
        days = ", ".join(d.isoformat() for d in result.failed_dates)
        typer.echo(f"warning: {len(result.failed_dates)} session(s) failed and should be re-fetched: {days}")
    for line in result.errors:
        typer.echo(f"warning: provider error: {line}")
    if result.history.empty:
        if incremental and _sessions(spec, first, last) == [_today()]:
            typer.echo(f"{spec.root}: no settled data yet for {_today()}; {target} left unchanged (re-run later)")
            return
        typer.echo(f"nothing fetched for {spec.root} {first}..{last}; {target} left unchanged")
        raise typer.Exit(1)
    merged = merge_history(stored, result.history)
    if not save_history(merged, target):
        typer.echo(f"could not save {target} (see the log); file left unchanged")
        raise typer.Exit(1)
    typer.echo(f"fetched {len(result.history)} rows; saved {len(merged)} rows to {target}")


@app.command()
def backfill(
    product: Root,
    n_positions: Annotated[int, typer.Option("--n-positions", help="Keep positions 01..n.")] = DEFAULT_N_POSITIONS,
    config: Config = None,
    input_path: Annotated[Path | None, typer.Option("--input", help="History parquet.")] = None,
    output: Annotated[Path | None, typer.Option(help="Backfilled parquet.")] = None,
) -> None:
    """Proxy backfill of a stored history into constant positions (<prefix>01..<prefix>nn)."""
    settings, spec = _load(config, product)
    source = input_path if input_path is not None else settings.history_path(spec.root)
    target = output if output is not None else settings.backfill_path(spec.root)
    try:
        result = backfill_files(source, target, spec, n_positions=n_positions)
    except ContractError as exc:
        _fail(str(exc))
    if result.empty:
        typer.echo(f"nothing written: no usable {spec.root} history in {source} (see the log)")
        raise typer.Exit(1)
    counts = result["source"].value_counts()
    typer.echo(
        f"wrote {len(result)} rows to {target}: {counts.get('actual', 0)} actual, "
        f"{counts.get('backfilled', 0)} backfilled; positions {result['position'].min()}..{result['position'].max()}, "
        f"{result['base_date'].min().date()}..{result['base_date'].max().date()}"
    )
    typer.echo(f"proxy rule: same delivery month one year earlier, {len(spec.months)} positions closer")


def _span(frame: pd.DataFrame) -> str:
    return f"{frame['base_date'].min().date()}..{frame['base_date'].max().date()}"


def _actual_input(source: Path) -> pd.DataFrame:
    frame = load_frame(source)
    if frame.empty:
        typer.echo(f"no data in {source} (missing or unreadable file)")
        raise typer.Exit(1)
    return frame


def _write(frame: pd.DataFrame, target: Path, spec: ContractSpec, source: Path, value: str) -> None:
    if frame.empty or frame[value].isna().all():
        typer.echo(f"nothing written: no usable {spec.root} {value} from {source} (see the log)")
        raise typer.Exit(1)
    if not save_frame(frame, target):
        typer.echo(f"could not save {target} (see the log)")
        raise typer.Exit(1)


@app.command()
def continuous(
    product: Root,
    depth: Annotated[int, typer.Option(help="Roll-cycle depth: 1 = front, 2 = next, ...")] = 1,
    config: Config = None,
    input_path: Input = None,
    output: Output = None,
) -> None:
    """Tradable continuous series: the held contract per date, its price, its own return and chart-only levels."""
    settings, spec = _load(config, product)
    source = input_path if input_path is not None else settings.history_path(spec.root)
    target = output if output is not None else settings.continuous_path(spec.root, depth)
    frame = _actual_input(source)
    try:
        result = continuous_series(frame, spec, depth=depth)
    except ContractError as exc:
        _fail(str(exc))
    _write(result, target, spec, source, "price")
    last = result.iloc[-1]
    gaps = int(result["ret"].iloc[1:].isna().sum())
    typer.echo(
        f"wrote {len(result)} rows to {target}: {_span(result)}, "
        f"{int(result['rolled'].sum())} roll(s), {gaps} NaN return(s)"
    )
    typer.echo(
        f"last: {last['contract']} at {last['price']:g} {spec.unit} [{spec.currency}] on {last['base_date'].date()}"
    )


@app.command()
def carry(
    product: Root,
    near: Annotated[int, typer.Option(help="Near contract's roll-cycle depth.")] = 1,
    far: Annotated[int, typer.Option(help="Far contract's roll-cycle depth (> near).")] = 2,
    config: Config = None,
    input_path: Input = None,
    output: Output = None,
) -> None:
    """Annualised roll yield ln(F_near / F_far) * 365.25 / days per date (positive = backwardation)."""
    settings, spec = _load(config, product)
    source = input_path if input_path is not None else settings.history_path(spec.root)
    target = output if output is not None else settings.carry_path(spec.root)
    frame = _actual_input(source)
    try:
        result = roll_yield(frame, spec, near=near, far=far)
    except ContractError as exc:
        _fail(str(exc))
    _write(result, target, spec, source, "roll_yield")
    last = result.iloc[-1]
    typer.echo(
        f"wrote {len(result)} rows to {target}: {_span(result)}, {int(result['roll_yield'].isna().sum())} NaN row(s)"
    )
    typer.echo(
        f"last: {last['near']}/{last['far']} roll yield {last['roll_yield']:+.2%} a year on {last['base_date'].date()}"
    )


@app.command()
def show(
    product: Root,
    date: Annotated[str | None, typer.Option(help="Curve date (default: the latest).")] = None,
    backfilled: Annotated[bool, typer.Option("--backfilled", help="Show the backfilled positions.")] = False,
    config: Config = None,
    input_path: Annotated[Path | None, typer.Option("--input", help="Parquet to read instead of the default.")] = None,
) -> None:
    """Print the curve of one date from the stored history (or backfill) of a root."""
    settings, spec = _load(config, product)
    default = settings.backfill_path(spec.root) if backfilled else settings.history_path(spec.root)
    source = input_path if input_path is not None else default
    frame = load_frame(source)
    if frame.empty or "base_date" not in frame.columns:
        typer.echo(f"no data in {source} (missing or unreadable file)")
        raise typer.Exit(1)
    day = _parse_date(date, "--date")
    stamp = pd.Timestamp(day) if day is not None else frame["base_date"].max()
    rows = frame.loc[frame["base_date"] == stamp]
    if rows.empty:
        typer.echo(f"no rows on {stamp.date()} in {source}")
        raise typer.Exit(1)
    if "position" in rows.columns:
        cols = ["position", "contract", "maturity", "price", "source"]
        rows = rows.sort_values("position")
    else:
        cols = ["contract", "maturity", "last_price"]
        rows = rows.sort_values(["maturity", "contract"])
    table = rows.loc[:, cols].assign(maturity=lambda df: pd.to_datetime(df["maturity"]).dt.date)
    typer.echo(
        f"{spec.root} ({spec.name}, {spec.exchange}) on {stamp.date()}, prices in {spec.unit} [{spec.currency}]:"
    )
    typer.echo(table.to_string(index=False))


@app.command()
def instruments(config: Config = None) -> None:
    """List the configured instruments (built-ins plus config.toml)."""
    settings = _settings(config)
    table = pd.DataFrame(
        [
            {
                "root": s.root,
                "name": s.name,
                "exchange": s.exchange,
                "months": _months(s),
                "unit": s.unit,
                "currency": s.currency,
                "providers": ", ".join(s.providers),
                "backfill": s.backfill,
            }
            for s in sorted(settings.instruments.values(), key=lambda s: s.root)
        ]
    )
    typer.echo(table.to_string(index=False))


def main() -> None:
    """Entry point of the ``commodities-quant`` console script."""
    app()

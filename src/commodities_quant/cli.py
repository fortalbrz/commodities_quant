"""Command line ``commodities-quant`` (extra ``cli``): a thin shell, no business logic. The library never imports it.

Every command is a non-stop batch: data problems are logged and reported through the exit code (``0`` success,
``1`` nothing fetched / file missing / save failed, ``2`` bad arguments or configuration), never as a traceback.
Any root defined in ``instruments.toml`` or in the ``[instruments]`` table of ``config.toml`` works.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import importlib
import logging
import math
from collections.abc import Callable, Generator, Mapping
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, NoReturn

import pandas as pd
import typer
from typer.core import TyperCommand

from commodities_quant import __version__, _ui, services
from commodities_quant.backfill import backfill_files
from commodities_quant.config import SOURCES, Settings, load_settings
from commodities_quant.contracts import ContractSpec
from commodities_quant.errors import BackendError, ConfigError, ContractError, DataNotFoundError, DependencyError
from commodities_quant.fetch import PAID_PROVIDERS, fetch_history
from commodities_quant.option_models import TREE_STEPS, option_vol, price_option, resolve_model
from commodities_quant.options import load_option_quotes
from commodities_quant.parameters import builtin_parameters, defaults_for, parameters_table
from commodities_quant.providers import PROVIDERS
from commodities_quant.providers.databento import DatabentoProvider
from commodities_quant.public_data import HttpClient
from commodities_quant.risk import load_portfolio
from commodities_quant.seasonality import BUCKETS
from commodities_quant.spreads import SpreadSpec
from commodities_quant.storage import load_frame, load_history, merge_history, save_frame, save_history

logger = logging.getLogger(__name__)

#: ``--source`` of the running command.
_SOURCE: ContextVar[str | None] = ContextVar("source", default=None)

#: Command -> section of the parameters, where the names differ.
_SECTIONS = {"curve-season": "curve_season", "tail-risk": "tail_risk", "init": "paper", "price-option": "price_option"}


class _Command(TyperCommand):
    """A command whose options default to ``[parameters.<command>]`` of the configuration."""

    def make_context(self, info_name: str | None, args: list[str], parent: Any = None, **extra: Any) -> Any:
        """Read ``--config`` before the options are parsed, and use its values as their defaults."""
        section = _SECTIONS.get(info_name or "", info_name or "")
        if section in builtin_parameters() and "default_map" not in extra:
            given = next((a.partition("=")[2] or b for a, b in zip(args, [*args[1:], ""], strict=True)
                          if a.split("=")[0] == "--config"), None)  # fmt: skip
            with contextlib.suppress(ConfigError):  # the command reads the file again and reports the problem
                keys = load_settings(given, _SOURCE.get()).parameters
                found = defaults_for(keys, section, [p.name for p in self.params if p.name])
                joined = {p.name for p in self.params if not getattr(p, "multiple", False)}
                extra["default_map"] = {
                    k: ",".join(map(str, v)) if isinstance(v, list) and k in joined else v for k, v in found.items()
                }
        return super().make_context(info_name, args, parent, **extra)


class _App(typer.Typer):
    def command(self, name: str | None = None, **options: Any) -> Any:
        """Register a command as a :class:`_Command`."""
        return super().command(name, cls=_Command, **options)


app = _App(
    add_completion=False,
    help="Commodity futures research toolkit.",
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,  # locals can hold configuration and credentials: never printed
)

#: Help panels.
DATA, CURVES, RESEARCH, RISK, SERVER = "Data", "Curves and spreads", "Research", "Options and risk", "Server"
STATS = "Statistics"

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


def _paid_provider(settings: Settings) -> DatabentoProvider:
    """The paid provider (tests monkeypatch it)."""
    return services.paid_provider(settings)


def _factories() -> Mapping[str, Callable[..., Any]]:
    """Provider factories (tests monkeypatch it).

    Returns:
        The provider registry.
    """
    return PROVIDERS


def _http() -> HttpClient:
    """The HTTP client of the public data commands (tests monkeypatch it).

    Returns:
        A new client.
    """
    return HttpClient()


def _fail(message: str, code: int = 2) -> NoReturn:
    _ui.error(message)
    raise typer.Exit(code)


def _settings(config: Path | None) -> Settings:
    """Load the settings; a configuration problem exits with code 2.

    Args:
        config: ``--config`` as given.

    Returns:
        The settings.
    """
    try:
        return load_settings(config, _SOURCE.get())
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


@app.callback(invoke_without_command=True)
def root(
    ctx: typer.Context,
    version: Annotated[bool, typer.Option("--version", help="Show the version and exit.")] = False,
    verbose: Annotated[bool, typer.Option("-v", "--verbose", help="Debug logging.")] = False,
    source: Annotated[
        str | None, typer.Option(help=f"Price store: {' | '.join(SOURCES)} (default: the configuration, else free).")
    ] = None,
) -> None:
    """Commodity futures research toolkit: fetch curves, backfill constant positions, show curves."""
    _SOURCE.set(source)
    if version:
        _ui.info(f"commodities-quant {__version__}")
        raise typer.Exit
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        return
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO, format="%(name)s: %(message)s", handlers=[_ui.log_handler()]
    )


@app.command(rich_help_panel=DATA)
def fetch(
    product: Root,
    start: Annotated[str | None, typer.Option(help="First date (default: day after the last stored date).")] = None,
    end: Annotated[str | None, typer.Option(help="Last date (default: today).")] = None,
    config: Config = None,
    out: Annotated[Path | None, typer.Option(help="History parquet (default: <data_dir>/curves/...).")] = None,
    provider: Annotated[
        str | None, typer.Option(help="Use only this provider; databento is PAID and has its own store.")
    ] = None,
    max_usd: Annotated[
        float | None, typer.Option(help="Paid provider: buy nothing above this price (default: config.toml, else 5).")
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Paid provider: only show the price.")] = False,
) -> None:
    """Fetch a curve history from the root's providers (first provider wins) and merge it into the parquet."""
    settings, spec = _load(config, product)
    chosen = provider.strip().lower() if provider else None
    if chosen is None and settings.data_source != "free":
        chosen = settings.data_source
        if not dry_run:  # choosing a store to read is not an order to buy
            _fail(f"the price store is {chosen}, which is PAID: buy with --provider {chosen}, see the price with "
                  "--dry-run, or fetch free prices with `--source free fetch`")  # fmt: skip
    if chosen in PAID_PROVIDERS:
        if out is not None:
            _fail("--out is not for paid data: it stays in its own git-ignored store")
        _fetch_paid(settings, spec.root, _parse_date(start, "--start"), _parse_date(end, "--end"), max_usd, dry_run)
        return
    if settings.data_source != "free":
        _fail(f"{chosen} is free and cannot write into the paid store {settings.data_source}")
    if dry_run:
        _fail("--dry-run is for a paid provider (--provider databento)")
    if chosen is not None:
        spec = replace(spec, providers=(chosen,))
    _fetch_free(settings, spec, _parse_date(start, "--start"), _parse_date(end, "--end") or _today(), out)


def _fetch_free(settings: Settings, spec: ContractSpec, first: dt.date | None, last: dt.date, out: Path | None) -> None:
    target = out if out is not None else settings.history_path(spec.root)
    stored = load_history(target)
    incremental = first is None
    if first is None:
        if stored.empty:
            first = last - dt.timedelta(days=settings.parameters["fetch"]["days"])
        else:
            first = stored["base_date"].max().date() + dt.timedelta(days=1)
            if not _sessions(spec, first, last):
                _ui.ok(f"{spec.root}: already up to date ({target} ends on {first - dt.timedelta(days=1)})")
                return
    if first > last:
        _fail(f"--start {first} is after --end {last}")
    try:
        with _ui.status(f"fetching {spec.root} {first}..{last}"):
            result = fetch_history(spec, first, last, settings, _factories())
    except ConfigError as exc:
        _fail(str(exc))
    if result.failed_dates:
        days = ", ".join(d.isoformat() for d in result.failed_dates)
        _ui.warn(f"warning: {len(result.failed_dates)} session(s) failed and should be re-fetched: {days}")
    for line in result.errors:
        _ui.warn(f"warning: provider error: {line}")
    if result.history.empty:
        if incremental and _sessions(spec, first, last) == [_today()]:
            _ui.warn(f"{spec.root}: no settled data yet for {_today()}; {target} left unchanged (re-run later)")
            return
        _ui.problem(f"nothing fetched for {spec.root} {first}..{last}; {target} left unchanged")
        raise typer.Exit(1)
    merged = merge_history(stored, result.history)
    if not save_history(merged, target):
        _ui.problem(f"could not save {target} (see the log); file left unchanged")
        raise typer.Exit(1)
    _ui.ok(f"fetched {len(result.history)} rows; saved {len(merged)} rows to {target}")


def _fetch_paid(
    settings: Settings, root: str, start: dt.date | None, end: dt.date | None, max_usd: float | None, dry_run: bool
) -> None:
    try:
        with _ui.status(f"asking Databento the price of {root}"):
            run = services.fetch_paid(
                settings, root, start, end, max_usd, dry_run=dry_run, provider=_paid_provider(settings), today=_today()
            )
    except (ConfigError, DependencyError) as exc:
        _fail(str(exc))
    except Exception as exc:
        logger.debug("databento failed", exc_info=True)
        _ui.problem(f"databento: {' '.join(str(exc).split())}")
        raise typer.Exit(1) from None
    _ui.info(f"{run.root} {run.first}..{run.last}: US$ {run.usd:.2f} (limit US$ {run.limit:.2f})")
    if run.status == "quoted":
        _ui.info("dry run: nothing was bought")
        return
    if run.status == "refused":
        _ui.problem(
            "above the limit, nothing was bought; raise --max-usd (or max_usd in config.toml) or ask for fewer days"
        )
        raise typer.Exit(1)
    if run.status != "saved":
        what = "no settlement came back" if run.status == "empty" else f"could not save {run.path}"
        _ui.problem(f"{what}; the files received are kept in {run.path.parents[1] / 'raw'}")
        raise typer.Exit(1)
    if run.unit_doubt:
        _ui.warn(f"prices are {run.versus_free:.4g} times the free ones on common dates: check the unit before use")
    _ui.ok(f"saved {run.rows} rows to {run.path}; use them with `--source {services.PAID_SOURCE}`")


@app.command("fetch-data", rich_help_panel=DATA)
def fetch_data(
    source: Annotated[str, typer.Argument(help=" | ".join(services.PUBLIC_SOURCES))],
    start: Annotated[
        str | None, typer.Option(help="First observation (default: shortly before the last stored, or all).")
    ] = None,
    end: Annotated[str | None, typer.Option(help="Last observation (default: today).")] = None,
    config: Config = None,
) -> None:
    """Download free public data (CFTC positioning, weather, ENSO, EIA stocks) and keep every published value."""
    settings = _settings(config)
    first, last = _parse_date(start, "--start"), _parse_date(end, "--end")
    try:
        with _ui.status(f"downloading {source}"):
            run = services.fetch_public(settings, source, first, last, client=_http(), today=_today())
    except ConfigError as exc:
        _fail(str(exc))
    if run.errors:
        for line in run.errors:
            _ui.problem(line)
        saved = f"the rest was saved: {run.added} new, {run.revised} revised ->"
        _ui.info(f"{saved} {run.path}" if run.added or run.revised else f"{run.path} left unchanged")
        raise typer.Exit(1)
    until = run.last.date() if run.last is not None else "none"
    _ui.ok(f"{run.source}: {run.added} new, {run.revised} revised; last observation {until} -> {run.path}")


@app.command("weather", rich_help_panel=DATA)
def weather_command(
    group: Annotated[
        str, typer.Argument(help="Weather group (us_grains, us_heating, br_soy, br_coffee, ...) or enso.")
    ],
    window: Annotated[int, typer.Option(help="Days summed in the anomalies.")] = 30,
    years: Annotated[int, typer.Option(help="Earlier years compared.")] = 10,
    rows: Annotated[int, typer.Option(min=1, help="Latest rows shown.")] = 10,
    config: Config = None,
) -> None:
    """Show rain, degree days and their anomaly for a region, or the ENSO index, from the stored data."""
    settings = _settings(config)
    try:
        if group.strip().lower() == "enso":
            frame = services.enso_frame(settings)
            title = "Oceanic Nino Index; regime +1 El Nino, -1 La Nina, after five seasons in a row"
            shown = frame.assign(**{c: frame[c].dt.date for c in ("season_end", "available")})
        else:
            run = services.weather_run(settings, group, window, years)
            title = f"{run.group.title}: Celsius, mm; anomalies of {window}-day sums against {years} earlier years"
            numbers = run.frame.drop(columns="available").round(1)
            shown = numbers.assign(available=run.frame["available"]).reset_index()
            shown = shown.assign(**{c: shown[c].dt.date for c in ("date", "available")})
    except ConfigError as exc:
        _fail(str(exc))
    except DataNotFoundError as exc:
        _ui.problem(str(exc))
        raise typer.Exit(1) from None
    _ui.show(_ui.table(shown.tail(rows), title=title))


@app.command(rich_help_panel=DATA)
def inventories(
    years: Annotated[int, typer.Option(help="Earlier years compared.")] = 5,
    config: Config = None,
) -> None:
    """Show US stocks of crude, products and gas against the same week in earlier years, from the stored data."""
    try:
        run = services.inventory_run(_settings(config), years)
    except ConfigError as exc:
        _fail(str(exc))
    except DataNotFoundError as exc:
        _ui.problem(str(exc))
        raise typer.Exit(1) from None
    table = run.table.drop(columns="series").round({"level": 0, "change": 0, "anomaly": 0, "anomaly_pct": 1})
    table = table.assign(**{c: table[c].dt.date for c in ("week", "available")})
    _ui.show(_ui.table(table, title=f"US stocks; anomaly against the same week in the {years} years before"))


@app.command(rich_help_panel=DATA)
def parameters(
    section: Annotated[str | None, typer.Argument(help="Only this section, e.g. backtest.")] = None,
    config: Config = None,
) -> None:
    """Show every parameter in force and whether it comes from the package or from config.toml."""
    try:
        table = parameters_table(_settings(config).parameters, section)
    except ConfigError as exc:
        _fail(str(exc))
    shown = table.assign(value=[", ".join(map(str, v)) if isinstance(v, list) else str(v) for v in table["value"]])
    _ui.show(_ui.table(shown, title="Parameters (change them in config.toml, tables parameters.<section>)"))


@app.command(rich_help_panel=DATA)
def keys() -> None:
    """Show which API keys are set in the environment (never their values) and where to get them."""
    _ui.show(_ui.table(services.key_status(), title="API keys"))


@app.command(rich_help_panel=DATA)
def backfill(
    product: Root,
    n_positions: Annotated[int, typer.Option("--n-positions", help="Keep positions 01..n.")] = 18,
    config: Config = None,
    input_path: Annotated[Path | None, typer.Option("--input", help="History parquet.")] = None,
    output: Annotated[Path | None, typer.Option(help="Backfilled parquet.")] = None,
) -> None:
    """Proxy backfill of a stored history into constant positions (<prefix>01..<prefix>nn)."""
    settings, spec = _load(config, product)
    source = input_path if input_path is not None else settings.history_path(spec.root)
    target = output if output is not None else settings.backfill_path(spec.root)
    try:
        result = backfill_files(source, target, spec, n_positions, settings.parameters["backfill"]["tolerance_bdays"])
    except ContractError as exc:
        _fail(str(exc))
    if result.empty:
        _ui.problem(f"nothing written: no usable {spec.root} history in {source} (see the log)")
        raise typer.Exit(1)
    counts = result["source"].value_counts()
    _ui.ok(
        f"wrote {len(result)} rows to {target}: {counts.get('actual', 0)} actual, "
        f"{counts.get('backfilled', 0)} backfilled; positions {result['position'].min()}..{result['position'].max()}, "
        f"{result['base_date'].min().date()}..{result['base_date'].max().date()}"
    )
    _ui.info(f"proxy rule: same delivery month one year earlier, {len(spec.months)} positions closer")


def _span(frame: pd.DataFrame) -> str:
    return f"{frame['base_date'].min().date()}..{frame['base_date'].max().date()}"


@contextlib.contextmanager
def _data(source: Path | str) -> Generator[None, None, None]:
    """Report a :class:`DataNotFoundError` as ``no data in <source>: ...`` and exit 1."""
    try:
        yield
    except DataNotFoundError as exc:
        _ui.problem(f"no data in {source}: {exc}")
        raise typer.Exit(1) from None


def _input(path: Path | None) -> pd.DataFrame | None:
    """The ``--input`` file's frame (None without one; an unreadable file gives an empty frame)."""
    return load_frame(path) if path is not None else None


def _write(frame: pd.DataFrame, target: Path, label: str, source: Path | str, value: str) -> None:
    if frame.empty or frame[value].isna().all():
        _ui.problem(f"nothing written: no usable {label} {value} from {source} (see the log)")
        raise typer.Exit(1)
    if not save_frame(frame, target):
        _ui.problem(f"could not save {target} (see the log)")
        raise typer.Exit(1)


@app.command(rich_help_panel=CURVES)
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
    try:
        with _data(source):
            result = services.continuous(settings, spec.root, depth=depth, frame=_input(input_path))
    except ContractError as exc:
        _fail(str(exc))
    _write(result, target, spec.root, source, "price")
    last = result.iloc[-1]
    gaps = int(result["ret"].iloc[1:].isna().sum())
    _ui.ok(
        f"wrote {len(result)} rows to {target}: {_span(result)}, "
        f"{int(result['rolled'].sum())} roll(s), {gaps} NaN return(s)"
    )
    _ui.info(
        f"last: {last['contract']} at {last['price']:g} {spec.unit} [{spec.currency}] on {last['base_date'].date()}"
    )


@app.command(rich_help_panel=CURVES)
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
    try:
        with _data(source):
            result = services.carry(settings, spec.root, near=near, far=far, frame=_input(input_path))
    except ContractError as exc:
        _fail(str(exc))
    _write(result, target, spec.root, source, "roll_yield")
    last = result.iloc[-1]
    _ui.ok(
        f"wrote {len(result)} rows to {target}: {_span(result)}, {int(result['roll_yield'].isna().sum())} NaN row(s)"
    )
    _ui.info(
        f"last: {last['near']}/{last['far']} roll yield {last['roll_yield']:+.2%} a year on {last['base_date'].date()}"
    )


def _get_spread(settings: Settings, name: str) -> SpreadSpec:
    try:
        return settings.spread(name)
    except ConfigError as exc:
        _fail(str(exc))


@app.command(rich_help_panel=CURVES)
def spread(
    name: Annotated[str, typer.Argument(help="Spread name (see `spreads`), e.g. crush.")],
    depth: Annotated[int, typer.Option(help="Driver roll-cycle depth: 1 = front, 2 = next, ...")] = 1,
    config: Config = None,
    output: Output = None,
) -> None:
    """Spread series: booked package per date, value in the spread's unit, tradable pnl (legs' stored histories)."""
    settings = _settings(config)
    spec = _get_spread(settings, name)
    if depth < 1:
        _fail(f"depth must be >= 1 (1 = front of the roll cycle), got {depth}")
    target = output if output is not None else settings.spread_path(spec.name, depth)
    with _data(settings.data_dir / "curves"):
        result = services.spread(settings, spec.name, depth=depth)
    _write(result, target, spec.name, "the legs' histories", "value")
    last = result.iloc[-1]
    package = "/".join(str(last[f"contract_{i + 1}"]) for i in range(len(spec.legs)))
    _ui.ok(
        f"wrote {len(result)} rows to {target}: {_span(result)}, {int(result['rolled'].sum())} roll(s), "
        f"{int(result['pnl'].iloc[1:].isna().sum())} NaN pnl row(s)"
    )
    _ui.info(f"last: {package} = {last['value']:.4g} {spec.unit} on {last['base_date'].date()}")


@app.command(rich_help_panel=CURVES)
def spreads(config: Config = None) -> None:
    """List the configured spreads (built-ins plus config.toml)."""
    _ui.show(_ui.table(services.spreads_table(_settings(config)), title="Spreads"))


@app.command(rich_help_panel=CURVES)
def seasonal(
    target: Annotated[str, typer.Argument(help="A spread name (its pnl) or a root (front log returns).")],
    by: Annotated[str, typer.Option(help="month | week | dayofyear")] = "month",
    depth: Annotated[int, typer.Option(help="Roll-cycle depth of the series.")] = 1,
    config: Config = None,
    input_path: Input = None,
) -> None:
    """Seasonal profile of a spread's pnl or of a root's front continuous log returns."""
    settings = _settings(config)
    if by not in BUCKETS:
        _fail(f"--by must be one of {', '.join(BUCKETS)}, got {by!r}")
    if depth < 1:
        _fail(f"depth must be >= 1, got {depth}")
    if target.strip().lower() not in settings.spreads:
        _load(config, target)  # unknown root -> exit 2
    with _data(input_path if input_path is not None else settings.data_dir / "curves"):
        view = services.seasonal(settings, target, by=by, depth=depth, frame=_input(input_path))
    if view.profile.empty:
        _ui.problem(f"nothing to profile for {target} (see the log)")
        raise typer.Exit(1)
    profile, what, unit = view.profile, view.label, view.unit
    _ui.info(f"{what} by {by} ({unit}; per-year sums, then across years):")
    _ui.show(_ui.table(profile.reset_index()))


SIGNALS = services.SIGNALS


@app.command("backtest", rich_help_panel=RESEARCH)
def backtest_command(
    signal: Annotated[str, typer.Argument(help=" | ".join(SIGNALS))],
    assets: Annotated[list[str], typer.Argument(help="Roots and/or spread names.")],
    lookback: Annotated[
        int | None,
        typer.Option(
            help="Window (default: 252; value 1260; carry 1; COT 156 weeks; inventory 5 years; ml: automatic)."
        ),
    ] = None,
    skip: Annotated[int, typer.Option(help="Momentum: most recent rows left out.")] = 21,
    target: Annotated[float, typer.Option(help="Annual volatility per asset.")] = 0.10,
    vol_window: Annotated[int, typer.Option(help="Volatility window (rows).")] = 60,
    cost_bps: Annotated[float, typer.Option(help="Cost per unit of notional traded, roots (bp).")] = 2.0,
    by: Annotated[str, typer.Option(help="Seasonal bucket: month | week | dayofyear.")] = "month",
    min_years: Annotated[int, typer.Option(help="Seasonal: earlier years required.")] = 3,
    depth: Annotated[int, typer.Option(help="Roll-cycle depth of every series.")] = 1,
    sizing: Annotated[
        str, typer.Option(help="per_asset | equal | inverse_vol | risk_parity | hrp (all but per_asset size the book).")
    ] = "per_asset",
    cov_window: Annotated[int, typer.Option(help="Covariance window (rows) of the portfolio sizings.")] = 252,
    buffer: Annotated[float, typer.Option(help="No-trade band, relative to the target position (0 = off).")] = 0.0,
    max_gross: Annotated[float | None, typer.Option(help="Largest sum |position| (multiple of capital).")] = None,
    roll_days: Annotated[int, typer.Option(help="Rows over which each roll trade is spread (1 = at once).")] = 1,
    roll_cost: Annotated[float, typer.Option(help="Factor on the cost of the roll leg (calendar spread < 1).")] = 1.0,
    limit_pct: Annotated[
        float | None, typer.Option(help="Daily limit of the roots (return): no fills on limit days.")
    ] = None,
    slip_sigma: Annotated[float, typer.Option(help="Slippage per unit traded, in daily volatilities.")] = 0.0,
    flip: Annotated[bool, typer.Option("--flip", help="Trade the opposite sign of the signal.")] = False,
    config: Config = None,
    output: Output = None,
) -> None:
    """Backtest vol-targeted sign positions of a signal over roots and spreads; prints the statistics."""
    name = signal.strip().lower()
    if name not in SIGNALS:
        _fail(f"unknown signal {signal!r}; expected one of {', '.join(SIGNALS)}")
    if depth < 1:
        _fail(f"depth must be >= 1, got {depth}")
    settings = _settings(config)
    try:
        with _ui.status(f"backtesting {name} on {', '.join(assets)}"):
            run = services.backtest_run(
                settings, name, assets, lookback=lookback, skip=skip, target=target, vol_window=vol_window,
                cost_bps=cost_bps, by=by, min_years=min_years, depth=depth, sizing=sizing, cov_window=cov_window,
                buffer=buffer, max_gross=max_gross, roll_days=roll_days, roll_cost=roll_cost,
                limit_pct=limit_pct, slip_sigma=slip_sigma, flip=flip,
            )  # fmt: skip
    except DataNotFoundError as exc:
        _ui.problem(str(exc))
        raise typer.Exit(1) from None
    except ContractError as exc:
        _fail(f"unknown asset: {exc} (see `spreads`, `instruments`)")
    except ConfigError as exc:
        _fail(str(exc))
    _report_skipped(run.skipped)
    if run.result is None or run.stats is None:
        _ui.problem("no data for any asset (fetch the roots first)")
        raise typer.Exit(1)
    result, stats = run.result, run.stats
    target_path = output if output is not None else settings.backtest_path(name)
    if not save_frame(result.frame, target_path):
        _ui.problem(f"could not save {target_path} (see the log)")
        raise typer.Exit(1)
    _ui.ok(f"{name} on {', '.join(run.assets)}: {_span(result.frame)} -> {target_path}")
    _ui.show(_ui.kv_table(stats.__dict__, title="Performance"))


def _report_skipped(skipped: Mapping[str, str]) -> None:
    for asset, reason in skipped.items():
        _ui.warn(f"{asset}: {reason}; skipped")


def _ints(text: str, option: str) -> list[int]:
    try:
        return [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        _fail(f"{option} must be comma-separated integers, got {text!r}")


@app.command(rich_help_panel=RESEARCH)
def sweep(
    family: Annotated[str, typer.Argument(help="Signal family: momentum.")],
    assets: Annotated[list[str], typer.Argument(help="Roots and/or spread names.")],
    lookbacks: Annotated[str, typer.Option(help="Comma-separated lookbacks.")] = "63,126,252",
    skips: Annotated[str, typer.Option(help="Comma-separated skips.")] = "21",
    vol_windows: Annotated[str, typer.Option(help="Comma-separated volatility windows.")] = "60",
    target: Annotated[float, typer.Option(help="Annual volatility per asset.")] = 0.10,
    cost_bps: Annotated[float, typer.Option(help="Cost per unit of notional traded, roots (bp).")] = 2.0,
    device: Annotated[str | None, typer.Option(help="cpu | gpu | auto (default: the benchmarked choice).")] = None,
    depth: Annotated[int, typer.Option(help="Roll-cycle depth of every series.")] = 1,
    config: Config = None,
    output: Output = None,
) -> None:
    """Momentum parameter sweep (batched on the GPU when it pays); prints the table sorted by Sharpe."""
    if family.strip().lower() != "momentum":
        _fail(f"only the momentum family can be swept, got {family!r}")
    grid = (_ints(lookbacks, "--lookbacks"), _ints(skips, "--skips"), _ints(vol_windows, "--vol-windows"))
    if not any(0 <= s < lb for lb in grid[0] for s in grid[1]):
        _fail("no valid combination: every skip must be < its lookback")
    if depth < 1:
        _fail(f"depth must be >= 1, got {depth}")
    settings = _settings(config)
    try:
        with _ui.status(f"sweeping {len(grid[0]) * len(grid[1]) * len(grid[2])} combination(s)"):
            run = services.sweep_run(
                settings, assets, *grid, target=target, cost_bps=cost_bps, device=device, depth=depth
            )
    except ContractError as exc:
        _fail(f"unknown asset: {exc} (see `spreads`, `instruments`)")
    except (ConfigError, BackendError) as exc:
        _fail(str(exc))
    _report_skipped(run.skipped)
    if not run.assets:
        _ui.problem("no data for any asset (fetch the roots first)")
        raise typer.Exit(1)
    table = run.table
    target_path = output if output is not None else settings.backtest_path("momentum_sweep")
    if not save_frame(table, target_path):
        _ui.problem(f"could not save {target_path} (see the log)")
        raise typer.Exit(1)
    _ui.ok(f"{len(table)} combination(s) on {', '.join(run.assets)} -> {target_path}")
    _ui.show(_ui.table(table.sort_values("sharpe", ascending=False), title="Sorted by Sharpe"))


@app.command(rich_help_panel=RESEARCH)
def validate(
    family: Annotated[str, typer.Argument(help="Signal family: momentum.")],
    assets: Annotated[list[str], typer.Argument(help="Roots and/or spread names.")],
    lookbacks: Annotated[str, typer.Option(help="Comma-separated lookbacks.")] = "63,126,252",
    skips: Annotated[str, typer.Option(help="Comma-separated skips.")] = "21",
    vol_windows: Annotated[str, typer.Option(help="Comma-separated volatility windows.")] = "60",
    target: Annotated[float, typer.Option(help="Annual volatility per asset.")] = 0.10,
    cost_bps: Annotated[float, typer.Option(help="Cost per unit of notional traded, roots (bp).")] = 2.0,
    n_boot: Annotated[int, typer.Option(help="Bootstrap replicates (Reality Check / SPA and the interval).")] = 1000,
    block: Annotated[
        float | None, typer.Option(help="Mean block length of the bootstrap (default: from the size).")
    ] = None,
    blocks: Annotated[int, typer.Option(help="Blocks of the cross-validation of the PBO (even, 4 to 20).")] = 16,
    seed: Annotated[int, typer.Option(help="Seed of the bootstrap.")] = 0,
    device: Annotated[str | None, typer.Option(help="cpu | gpu | auto (default: the benchmarked choice).")] = None,
    depth: Annotated[int, typer.Option(help="Roll-cycle depth of every series.")] = 1,
    config: Config = None,
    output: Output = None,
) -> None:
    """Is the best momentum combination more than luck? Deflated Sharpe, PBO, SPA, adjusted p-values, bootstrap CI."""
    if family.strip().lower() != "momentum":
        _fail(f"only the momentum family can be validated, got {family!r}")
    grid = (_ints(lookbacks, "--lookbacks"), _ints(skips, "--skips"), _ints(vol_windows, "--vol-windows"))
    if not any(0 <= s < lb for lb in grid[0] for s in grid[1]):
        _fail("no valid combination: every skip must be < its lookback")
    if n_boot < 2 or (block is not None and block <= 0):
        _fail(f"--n-boot must be >= 2 and --block > 0, got {n_boot} and {block}")
    settings = _settings(config)
    try:
        with _ui.status("validating the grid"):
            run = services.validate_run(
                settings, assets, *grid, target=target, cost_bps=cost_bps, depth=depth, n_boot=n_boot,
                mean_block=block, n_blocks=blocks, seed=seed, device=device,
            )  # fmt: skip
    except ContractError as exc:
        _fail(f"unknown asset: {exc} (see `spreads`, `instruments`)")
    except (ConfigError, BackendError) as exc:
        _fail(str(exc))
    _report_skipped(run.skipped)
    report = run.report
    if report is None:
        _ui.problem("no data for any asset (fetch the roots first)")
        raise typer.Exit(1)
    target_path = output if output is not None else settings.backtest_path("validation")
    if not save_frame(report.table.reset_index(), target_path):
        _ui.problem(f"could not save {target_path} (see the log)")
        raise typer.Exit(1)
    best = report.table.sort_values("annual_sharpe", ascending=False).head(10).reset_index()
    _ui.show(_ui.table(best, title=f"Top 10 of {report.n_trials} combinations (common sample, {report.n_obs} rows)"))
    _ui.show(
        _ui.kv_table(
            {
                "best": report.best,
                "annual Sharpe": report.dsr.annual_sharpe,
                "deflated Sharpe (prob.)": report.dsr.dsr,
                "PBO": report.pbo.pbo,
                "SPA p-value": report.spa.p_consistent,
                "Sharpe 95% CI": f"[{_num(report.ci.sharpe_lo)}, {_num(report.ci.sharpe_hi)}]",
                "max drawdown 95% CI": f"[{_num(report.ci.dd_lo)}, {_num(report.ci.dd_hi)}]",
            },
            title="Best combination",
        )
    )
    say = {"robust": _ui.ok, "overfit": _ui.problem, "inconclusive": _ui.warn}[report.verdict]
    say(f"verdict: {report.verdict} -> {target_path}")


@app.command(rich_help_panel=DATA)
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
    day = _parse_date(date, "--date")
    with _data(source):
        view = services.curve(settings, spec.root, date=day, backfilled=backfilled, frame=_input(input_path))
    stamp, rows, cols = view.base_date, view.rows, list(view.rows.columns)
    table = rows.loc[:, cols].assign(maturity=lambda df: pd.to_datetime(df["maturity"]).dt.date)
    _ui.info(f"{spec.root} ({spec.name}, {spec.exchange}) on {stamp.date()}, prices in {spec.unit} [{spec.currency}]:")
    _ui.show(_ui.table(table))


@app.command(rich_help_panel=DATA)
def instruments(config: Config = None) -> None:
    """List the configured instruments (built-ins plus config.toml)."""
    _ui.show(_ui.table(services.instruments_table(_settings(config)), title="Instruments"))


@app.command("iv", rich_help_panel=RISK)
def iv_command(
    quotes: Annotated[Path, typer.Argument(help="Option quotes, CSV or Parquet (see the docs for the columns).")],
    rate: Annotated[float, typer.Option(help="Continuously compounded rate where the quotes have none.")] = 0.0,
    model: Annotated[str, typer.Option(help="black76 (European), or baw | bjs | tree (American quotes).")] = "black76",
    steps: Annotated[int, typer.Option(min=1, help="Steps of the tree model.")] = TREE_STEPS,
    config: Config = None,
    output: Output = None,
) -> None:
    """Implied vols of option quotes, European (Black-76) or American; prints the ATM vol of each expiry."""
    settings = _settings(config)
    try:
        frame = load_option_quotes(quotes)
    except ConfigError as exc:
        _fail(str(exc))
    if frame.empty:
        _ui.problem(f"no usable quote in {quotes} (see the log)")
        raise typer.Exit(1)
    try:
        with _ui.status(f"implied vols of {len(frame)} quote(s)"):
            out = services.quotes_with_vols(settings, frame, rate=rate, model=model, steps=steps)
    except ConfigError as exc:
        _fail(str(exc))
    if out["iv"].isna().all():
        _ui.problem("no implied vol could be computed (prices outside the no-arbitrage bounds? see the log)")
        raise typer.Exit(1)
    target = output if output is not None else settings.options_path(quotes.stem)
    if not save_frame(out, target):
        _ui.problem(f"could not save {target} (see the log)")
        raise typer.Exit(1)
    _ui.ok(f"{len(out)} quote(s), {int(out['iv'].isna().sum())} without a vol -> {target}")
    rows = []
    for (date, root, expiry), group in out.groupby(["base_date", "underlying", "expiry"], sort=True):
        usable = group[group["iv"].notna()]
        atm = usable.loc[usable["k"].abs().idxmin()] if not usable.empty else None
        rows.append({
            "date": str(pd.Timestamp(date).date()), "root": root, "expiry": str(pd.Timestamp(expiry).date()),
            "ATM vol": f"{atm['iv']:.4f}" if atm is not None else "no vol",
            "k": f"{atm['k']:+.3f}" if atm is not None else "", "quotes": len(group),
        })  # fmt: skip
    _ui.show(_ui.table(pd.DataFrame(rows), title=f"At-the-money vols ({model})"))


@app.command("price-option", rich_help_panel=RISK)
def price_option_command(
    forward: Annotated[float, typer.Option(help="Futures price (negative only with bachelier).")],
    strike: Annotated[float, typer.Option(help="Strike.")],
    years: Annotated[float, typer.Option(min=0.0, help="Years to expiry (calendar days / 365).")],
    vol: Annotated[
        float | None, typer.Option(min=0.0, help="Volatility: 0.2 = 20 %; price units per sqrt(year) for bachelier.")
    ] = None,
    price: Annotated[float | None, typer.Option(help="Premium: solve for its implied vol instead of --vol.")] = None,
    rate: Annotated[float, typer.Option(help="Continuously compounded rate, 0.04 = 4 %.")] = 0.0,
    call: Annotated[bool, typer.Option("--call/--put", help="Option kind.")] = True,
    model: Annotated[
        str | None, typer.Option(help="black76 | bachelier (European), baw | bjs | tree (American).")
    ] = None,
    style: Annotated[
        str | None, typer.Option(help="european | american: picks the model when --model is omitted (black76, baw).")
    ] = None,
    steps: Annotated[int, typer.Option(min=1, help="Steps of the tree model.")] = TREE_STEPS,
    config: Config = None,
) -> None:
    """Price and Greeks of one option on a future, or its implied vol when --price is given."""
    if (vol is None) == (price is None):
        _fail("give --vol or --price" + ("" if vol is None else ", not both"))
    option = (forward, strike, years)
    try:
        name, exercise = resolve_model(model, style, _settings(config).parameters["price_option"])
        if price is not None:
            vol = float(option_vol(price, *option, rate, call, model=name, steps=steps))
            if math.isnan(vol):
                _ui.problem(
                    f"no implied vol: no {name} vol gives a premium of {price:g} (at or below the intrinsic value, "
                    "above every model price, expired, or a price at or below zero in a lognormal model)"
                )
                raise typer.Exit(1)
        value = price_option(*option, vol, rate, call, model=name, greeks=True, steps=steps)
    except ConfigError as exc:
        _fail(str(exc))
    if math.isnan(float(value.price)) or value.greeks is None:
        _ui.problem(f"no price from {name}: it needs a positive forward and strike (--model bachelier takes any)")
        raise typer.Exit(1)
    rows = {
        "model": f"{name} ({exercise})",
        "price": float(value.price),
        "vol" if price is None else "implied vol": vol,
    }
    kind = "Call" if call else "Put"
    _ui.info(f"{kind} {strike:g} on a future at {forward:g}, {years:g} years, rate {rate:g}")
    _ui.show(_ui.kv_table(rows | {k: float(v) for k, v in value.greeks.items()}, floatfmt="{:.6g}"))
    _ui.info("vega per 1.00 of vol, theta per year, rho per 1.00 of rate")


def _relationship(call: Callable[[], Any], label: str) -> Any:
    """Run a relationship service: unknown asset, bad option or device -> 2, missing extra -> 2, missing data -> 1."""
    try:
        with _ui.status(label):
            return call()
    except ContractError as exc:
        _fail(f"unknown asset: {exc} (see `spreads`, `instruments`)")
    except (ConfigError, BackendError) as exc:
        _fail(str(exc))
    except DependencyError as exc:
        _ui.error(str(exc), prefix=False)  # the message already says what to install
        raise typer.Exit(2) from None
    except DataNotFoundError as exc:
        _ui.problem(f"{exc} (fetch the roots first)")
        raise typer.Exit(1) from None


def _num(value: float, fmt: str = "{:.4g}") -> str:
    return "nan" if value is None or math.isnan(value) else fmt.format(value)


@app.command("leadlag", rich_help_panel=STATS)
def leadlag_command(
    x: Annotated[str, typer.Argument(help="Candidate leader: root or spread.")],
    y: Annotated[str, typer.Argument(help="The other root or spread.")],
    max_lag: Annotated[int, typer.Option(help="Lags -max_lag..max_lag in rows (1..60).")] = 10,
    depth: Annotated[int, typer.Option(help="Roll-cycle depth of both series.")] = 1,
    config: Config = None,
) -> None:
    """Lead-lag of two assets: prewhitened cross-correlation, Hayashi-Yoshida and Granger (positive lag: X leads)."""
    settings = _settings(config)
    run = _relationship(lambda: services.leadlag_run(settings, x, y, max_lag=max_lag, depth=depth), "lead-lag")
    a, b = run.assets
    _ui.info(f"{a} vs {b}: {run.n} common returns; a positive lag means {a} leads {b} by that many rows")
    ccf, hy = run.ccf, run.hy
    table = pd.DataFrame({
        "method": ["CCF (prewhitened)", "Hayashi-Yoshida"],
        "best lag": [ccf.best_lag, hy.best_lag],
        "corr": [_num(ccf.best_corr), _num(hy.best_corr)],
        "p-value (Sidak)": [_num(ccf.pvalue), "nan"],
        "lead-lag ratio": [_num(ccf.llr), "nan"],
    })  # fmt: skip
    _ui.show(_ui.table(table, title=f"Lead-lag {a} -> {b}"))
    if run.granger is None:
        _ui.warn("Granger: needs the stats extra (pip install 'commodities-quant[stats]')")
    else:
        g = run.granger
        tests = pd.DataFrame({
            "null": [f"{a} does not cause {b}", f"{b} does not cause {a}"],
            "F": [_num(g.f_xy), _num(g.f_yx)],
            "p-value": [_num(g.p_xy), _num(g.p_yx)],
        })  # fmt: skip
        _ui.show(_ui.table(tests, title=f"Granger (VAR order {g.lag} by BIC, {g.n} rows)"))
    if math.isnan(ccf.best_corr) and math.isnan(hy.best_corr):
        _ui.problem("not enough common data for a lead-lag estimate")
        raise typer.Exit(1)


@app.command("coint", rich_help_panel=STATS)
def coint_command(
    assets: Annotated[list[str], typer.Argument(help="2..12 roots and/or spreads; the first is hedged.")],
    det_order: Annotated[int, typer.Option(help="0 a constant, 1 a linear trend.")] = 0,
    lags: Annotated[int | None, typer.Option(help="Lagged differences in the VECM (default: BIC).")] = None,
    bootstrap: Annotated[int, typer.Option(help="Johansen wild-bootstrap replications (0: asymptotic only).")] = 399,
    seed: Annotated[int, typer.Option(help="Bootstrap seed.")] = 0,
    hedge: Annotated[str, typer.Option(help="Hedge ratio: dols | fmols | ccr | ols | johansen.")] = "dols",
    depth: Annotated[int, typer.Option(help="Roll-cycle depth of every series.")] = 1,
    device: Annotated[str | None, typer.Option(help="cpu | gpu | auto (bootstrap).")] = None,
    config: Config = None,
) -> None:
    """Cointegration of stored levels: Johansen (bootstrap p-values), hedge ratio, spread half-life."""
    settings = _settings(config)

    def call() -> services.CointRun:
        return services.coint_run(
            settings, assets, det_order=det_order, k_ar_diff=lags, bootstrap=bootstrap, seed=seed, hedge=hedge,
            depth=depth, device=device,
        )  # fmt: skip

    run = _relationship(call, f"testing cointegration of {', '.join(assets)}")
    jo, ratio = run.johansen, run.hedge
    _ui.info(
        f"{', '.join(run.assets)}: {run.n} common rows, {jo.k_ar_diff} lagged difference(s), det_order {jo.det_order}, "
        f"{jo.bootstrap} bootstrap replications"
    )
    table = pd.DataFrame({
        "H0: rank <=": range(len(jo.trace)),
        "trace": [_num(v, "{:.3f}") for v in jo.trace],
        "trace 95%": [_num(v, "{:.3f}") for v in jo.crit_trace[:, 1]],
        "p-value (bootstrap)": [_num(v, "{:.3f}") for v in jo.pvalue_trace],
        "max-eig": [_num(v, "{:.3f}") for v in jo.max_eig],
        "max-eig 95%": [_num(v, "{:.3f}") for v in jo.crit_max[:, 1]],
    })  # fmt: skip
    _ui.show(_ui.table(table, title="Johansen"))
    if math.isnan(jo.trace[0]):
        _ui.problem("not enough common data (or collinear series) for the Johansen test")
        raise typer.Exit(1)
    how = "bootstrap p-values" if jo.bootstrap else "asymptotic critical values"
    _ui.ok(f"rank {jo.rank} at 5 % ({how}; asymptotic rank {jo.rank_asymptotic})")
    betas = pd.DataFrame({"asset": ratio.beta.index, "beta": ratio.beta.to_numpy(), "se": ratio.se.to_numpy()})
    _ui.show(_ui.table(betas, title=f"Hedge ratio ({ratio.method}) of {run.assets[0]}"))
    terms = {"alpha": ratio.alpha, "trend (per row)": ratio.trend} if jo.det_order == 1 else {"alpha": ratio.alpha}
    _ui.show(_ui.kv_table({**terms, "half-life (rows)": ratio.half_life, "spread std": ratio.sigma_eq}, title="Spread"))
    if run.eg is not None and run.po is not None:
        residual = pd.DataFrame({
            "test": ["Engle-Granger", f"Phillips-Ouliaris ({run.po.test})"],
            "stat": [_num(run.eg.stat), _num(run.po.stat)],
            "p-value": [_num(run.eg.pvalue), _num(run.po.pvalue)],
        })  # fmt: skip
        _ui.show(_ui.table(residual, title="Residual tests (H0: no cointegration)"))


@app.command("unitroot", rich_help_panel=STATS)
def unitroot_command(
    asset: Annotated[str, typer.Argument(help="Root or spread.")],
    on: Annotated[str, typer.Option(help="levels | returns.")] = "levels",
    trend: Annotated[str, typer.Option(help="c (constant) | ct (constant and trend).")] = "c",
    depth: Annotated[int, typer.Option(help="Roll-cycle depth.")] = 1,
    config: Config = None,
) -> None:
    """Unit-root tests (ADF and DF-GLS by MAIC, PP, KPSS, Zivot-Andrews) and a confirmatory verdict."""
    settings = _settings(config)
    run = _relationship(lambda: services.unitroot_run(settings, asset, on=on, trend=trend, depth=depth), "unit roots")
    frame = run.table.reset_index(names="test")
    table = pd.DataFrame({
        "test": frame["test"],
        "H0": frame["null"],
        "stat": [_num(v) for v in frame["stat"]],
        "p-value": [_num(v) for v in frame["pvalue"]],
        "lags": [_num(v, "{:.0f}") for v in frame["lags"]],
        "reject at 5%": ["yes" if r else "no" for r in frame["reject_5"]],
    })  # fmt: skip
    _ui.show(_ui.table(table, title=f"Unit-root tests: {run.asset} {run.on} ({run.n} rows, trend {trend})"))
    if run.table["stat"].isna().all():
        _ui.problem("not enough data for the unit-root tests")
        raise typer.Exit(1)
    _ui.ok(f"verdict: {run.verdict}")


_MONTH_NAMES = ("", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@app.command("deseason", rich_help_panel=STATS)
def deseason_command(
    asset: Annotated[str, typer.Argument(help="Root or spread.")],
    method: Annotated[str, typer.Option(help="harmonic | mstl | uc.")] = "harmonic",
    harmonics: Annotated[
        int | None, typer.Option(help="Harmonics 1..12 (default: BIC for harmonic, 2 otherwise).")
    ] = None,
    depth: Annotated[int, typer.Option(help="Roll-cycle depth.")] = 1,
    config: Config = None,
) -> None:
    """Seasonal component of an asset's levels by calendar month, with seasonality tests."""
    settings = _settings(config)
    run = _relationship(
        lambda: services.deseason_run(settings, asset, method=method, harmonics=harmonics, depth=depth),
        "deseasonalization",
    )
    monthly = pd.DataFrame({
        "month": [_MONTH_NAMES[m] for m in run.by_month["month"]],
        "seasonal (log)": [_num(v) for v in run.by_month["seasonal"]],
    })  # fmt: skip
    used = "" if run.harmonics is None else f", {run.harmonics} harmonic(s)"
    _ui.show(_ui.table(monthly, title=f"Seasonal by month: {run.asset} ({run.method}{used}, {run.n} rows)"))
    frame = run.tests.reset_index(names="test")
    tests = pd.DataFrame({
        "test": frame["test"],
        "stat": [_num(v) for v in frame["stat"]],
        "p-value": [_num(v) for v in frame["pvalue"]],
        "df": [_num(v, "{:.0f}") for v in frame["df"]],
        "reject at 5%": ["yes" if r else "no" for r in frame["reject_5"]],
    })  # fmt: skip
    _ui.show(_ui.table(tests, title="Seasonality tests"))
    if run.by_month["seasonal"].isna().all():
        _ui.problem("not enough data for a seasonal (two years or more)")
        raise typer.Exit(1)
    _ui.ok(f"amplitude {_num(run.amplitude)} (log), r2 {_num(run.r2)}; verdict: {run.verdict}")


@app.command("curve-season", rich_help_panel=STATS)
def curve_season_command(
    root: Annotated[str, typer.Argument(help="Product root.")],
    basis: Annotated[str, typer.Option(help="months (one premium per delivery month) | fourier.")] = "months",
    harmonics: Annotated[int, typer.Option(help="Fourier pairs 1..6.")] = 2,
    model: Annotated[
        str, typer.Option(help="premium (cross-section) | sorensen (two-factor state space).")
    ] = "premium",
    max_tau: Annotated[float, typer.Option(help="Longest time to maturity in years.")] = 2.0,
    config: Config = None,
) -> None:
    """Seasonal premium by delivery month from every contract of the stored curve."""
    settings = _settings(config)
    run = _relationship(
        lambda: services.curve_season_run(
            settings, root, basis=basis, harmonics=harmonics, model=model, max_tau=max_tau
        ),
        "curve seasonality",
    )
    table = pd.DataFrame({
        "delivery month": [_MONTH_NAMES[m] for m in run.premium["month"]],
        "premium (log)": [_num(v) for v in run.premium["premium"]],
        "se": [_num(v) for v in run.premium["se"]],
    })  # fmt: skip
    title = f"Seasonal premium by delivery month: {run.root} ({run.model}, {run.basis})"
    _ui.show(_ui.table(table, title=title))
    _ui.info(f"dates used {run.dates_used}, skipped {run.dates_skipped}")
    if run.params is not None:
        params = pd.DataFrame({"parameter": list(run.params), "value": [_num(v) for v in run.params.values()]})
        _ui.show(_ui.table(params, title=f"Sorensen parameters (log-likelihood {_num(run.loglike)})"))
    if run.premium["premium"].isna().all():
        _ui.problem("not enough contracts per date for a seasonal premium")
        raise typer.Exit(1)
    _ui.ok("premium: log price of a contract delivering in that month relative to the curve's level and slope")


RISK_METHODS = services.RISK_METHODS


@app.command("risk", rich_help_panel=RISK)
def risk_command(
    portfolio: Annotated[Path, typer.Argument(help="Portfolio, CSV or Parquet (see the docs for the columns).")],
    method: Annotated[str, typer.Option(help="all | historical | parametric | mc")] = "all",
    level: Annotated[float, typer.Option(help="Confidence level.")] = 0.99,
    horizon: Annotated[int, typer.Option(help="Days.")] = 1,
    window: Annotated[int, typer.Option(help="Return dates used.")] = 500,
    paths: Annotated[int, typer.Option(help="Monte Carlo paths.")] = 100_000,
    seed: Annotated[int, typer.Option(help="Monte Carlo seed.")] = 0,
    as_of: Annotated[str | None, typer.Option(help="Valuation date (default: last common return date).")] = None,
    device: Annotated[str | None, typer.Option(help="cpu | gpu | auto (Monte Carlo).")] = None,
    config: Config = None,
) -> None:
    """VaR and ES of a book of futures and options on the stored front continuous returns of its roots."""
    choice = method.strip().lower()
    if choice not in RISK_METHODS:
        _fail(f"unknown method {method!r}; expected one of {', '.join(RISK_METHODS)}")
    if not 0.0 < level < 1.0:
        _fail(f"level must be in (0, 1), got {level}")
    if horizon < 1 or window < 2:
        _fail(f"horizon must be >= 1 and window >= 2, got {horizon}, {window}")
    settings = _settings(config)
    try:
        frame = load_portfolio(portfolio)
    except ConfigError as exc:
        _fail(str(exc))
    for root in dict.fromkeys(frame["underlying"]):
        if root.strip().upper() not in settings.instruments:
            _fail(f"unknown root {root!r} in the portfolio (see `instruments`)")
    try:
        with _data(settings.data_dir / "curves"), _ui.status("revaluing the book"):
            run = services.risk_run(
                settings, frame, methods=choice, level=level, horizon=horizon, window=window, paths=paths,
                seed=seed, as_of=_parse_date(as_of, "--as-of"), device=device,
            )  # fmt: skip
    except (ConfigError, BackendError) as exc:
        _fail(str(exc))
    if run.book is None or run.as_of is None:
        _ui.problem(run.results[0].note)
        raise typer.Exit(1)
    the_book, when, results = run.book, run.as_of, run.results
    _ui.info(
        f"{len(frame)} position(s) on {', '.join(the_book.roots)}, as of {when.date()}, level {level}, "
        f"horizon {horizon} day(s), {the_book.currency}"
    )
    table = pd.DataFrame({
        "method": [r.method for r in results],
        "VaR": ["nan" if r.note else f"{r.var:,.2f}" for r in results],
        "ES": ["nan" if r.note else f"{r.es:,.2f}" for r in results],
        "scenarios": [r.n_scenarios for r in results],
    })  # fmt: skip
    _ui.show(_ui.table(table, title=f"VaR and ES ({the_book.currency})"))
    for res in results:
        if res.note:  # under the table, so a long note is never wrapped inside a cell
            _ui.warn(f"{res.method}: {res.note}")
    if all(res.note for res in results):
        raise typer.Exit(1)


def _weights(text: str | None) -> dict[str, float] | None:
    """``ZS=0.7,ZC=0.3`` -> ``{"ZS": 0.7, "ZC": 0.3}`` (None for no text)."""
    if text is None:
        return None
    try:
        return {k.strip().upper(): float(v) for k, v in (item.split("=") for item in text.split(",") if item.strip())}
    except ValueError:
        _fail(f"--weights must look like ZS=0.7,ZC=0.3, got {text!r}")


def _known(settings: Settings, assets: list[str]) -> None:
    for asset in assets:
        if asset.strip().upper() not in settings.instruments and asset.strip().lower() not in settings.spreads:
            _fail(f"unknown asset {asset!r} (see `instruments` and `spreads`)")


@app.command("regime", rich_help_panel=RESEARCH)
def regime_command(
    asset: Annotated[str, typer.Argument(help="Root or spread name.")],
    states: Annotated[int, typer.Option(help="Hidden states (2 to 4).")] = 2,
    fit_rows: Annotated[int | None, typer.Option(help="Rows the model is fitted on (default: 756, or half).")] = None,
    depth: Annotated[int, typer.Option(help="Roll-cycle depth.")] = 1,
    config: Config = None,
) -> None:
    """Volatility regimes (hidden Markov model) and mean shifts (CUSUM) of a stored series."""
    settings = _settings(config)
    _known(settings, [asset])
    try:
        with _data(settings.data_dir), _ui.status("fitting the regimes"):
            run = services.regime_run(settings, asset, states, fit_rows, depth=depth)
    except ConfigError as exc:
        _fail(str(exc))
    if run.note:
        _ui.warn(run.note)
    now = run.result.prob.iloc[-1] if len(run.result.prob) else pd.Series(dtype=float)
    if run.as_of is None or now.isna().all():
        _ui.problem(f"no regime for {run.asset}: the history is shorter than the {run.fit_rows}-row window")
        raise typer.Exit(1)
    table = pd.DataFrame({
        "state": run.states.index,
        "mean a year": [f"{v:+.1%}" for v in run.states["mean"]],
        "volatility a year": [f"{v:.1%}" for v in run.states["volatility"]],
        "expected days": [f"{v:.0f}" for v in run.states["expected_days"]],
        "in sample": [f"{v:.0%}" for v in run.states["in_sample"]],
        "out of sample": [f"{v:.0%}" for v in run.states["out_of_sample"]],
        f"on {run.as_of.date()}": [f"{v:.0%}" for v in now],
    })  # fmt: skip
    _ui.show(_ui.table(table, title=f"{run.asset}: states by volatility, fitted on the first {run.fit_rows} rows"))
    shifts = run.shifts["signal"][run.shifts["signal"] != 0]
    days = pd.DatetimeIndex(shifts.index).strftime("%Y-%m-%d")
    listed = ", ".join(f"{d} ({'up' if v > 0 else 'down'})" for d, v in list(zip(days, shifts, strict=True))[-5:])
    _ui.info(f"mean shifts (CUSUM): {len(shifts)}{'; latest ' + listed if listed else ''}")


@app.command("ml", rich_help_panel=RESEARCH)
def ml_command(
    assets: Annotated[list[str], typer.Argument(help="Roots and/or spread names, modelled together.")],
    feature: Annotated[
        list[str] | None, typer.Option(help=f"Add a stored feature (repeatable): {' | '.join(services.ML_FEATURES)}.")
    ] = None,
    horizon: Annotated[int, typer.Option(help="Days predicted ahead.")] = 5,
    train_rows: Annotated[int | None, typer.Option(help="Training window (default: 756, or half).")] = None,
    step: Annotated[int, typer.Option(help="Rows between refits.")] = 63,
    alpha: Annotated[float, typer.Option(help="Ridge penalty per sample.")] = 10.0,
    depth: Annotated[int, typer.Option(help="Roll-cycle depth.")] = 1,
    config: Config = None,
) -> None:
    """Walk-forward ridge prediction of the next days' returns, scored on rows the model never saw."""
    settings = _settings(config)
    _known(settings, assets)
    try:
        with _ui.status("fitting the ridge walk-forward"):
            run = services.ml_run(settings, assets, feature, horizon, train_rows, step, alpha, depth)
    except ConfigError as exc:
        _fail(str(exc))
    except DataNotFoundError as exc:
        _ui.problem(str(exc))
        raise typer.Exit(1) from None
    for name, reason in run.skipped.items():
        _ui.warn(f"skipped {name}: {reason}")
    if run.note:
        _ui.warn(run.note)
    if run.result is None or run.first_prediction is None:
        _ui.problem("no prediction: no asset has enough stored data")
        raise typer.Exit(1)
    res = run.result
    table = pd.DataFrame({
        "out-of-sample measure": [
            "information coefficient", "rank IC", "hit rate", "R2 against zero", "predictions scored",
        ],
        "value": [f"{res.ic:.3f}", f"{res.rank_ic:.3f}", f"{res.hit_rate:.1%}", f"{res.r2_oos:.4f}", f"{res.n_obs}"],
    })  # fmt: skip
    title = f"{', '.join(run.assets)}: from {run.first_prediction.date()}, trained on {run.train_rows} rows"
    _ui.show(_ui.table(table, title=title))
    weights = res.coef.tail(1).T.set_axis(["last coefficient"], axis=1).round(4).rename_axis("feature").reset_index()
    _ui.show(_ui.table(weights))
    silent = [str(a) for a in run.latest[run.latest.isna()].index]
    if silent:
        _ui.warn(f"no current prediction for {', '.join(silent)}: too few recent returns or a missing feature")
    latest = run.latest.dropna().rename("prediction (sigma)").round(3).rename_axis("asset").reset_index()
    _ui.show(_ui.table(latest, title="Latest prediction"))


@app.command("tail-risk", rich_help_panel=RISK)
def tail_risk_command(
    roots: Annotated[list[str], typer.Argument(help="Roots of the portfolio (e.g. ZS ZC CL).")],
    method: Annotated[str, typer.Option(help="all | historical | normal | fhs | evt | garch_t")] = "all",
    dist: Annotated[
        str, typer.Option(help="GARCH shocks: normal | t (with t, `all` adds the parametric garch_t).")
    ] = "normal",
    level: Annotated[float, typer.Option(help="Confidence level.")] = 0.99,
    horizon: Annotated[int, typer.Option(help="Days.")] = 1,
    window: Annotated[int, typer.Option(help="Latest common return dates used.")] = 1000,
    weights: Annotated[
        str | None, typer.Option(help="Fractions of capital, e.g. ZS=0.7,ZC=0.3 (default: equal).")
    ] = None,
    sims: Annotated[int, typer.Option(help="Simulated paths (fhs; garch_t beyond one day).")] = 10_000,
    seed: Annotated[int, typer.Option(help="Seed of the simulations.")] = 0,
    backtest: Annotated[bool, typer.Option("--backtest/--no-backtest", help="Test the rolling VaR.")] = True,
    config: Config = None,
) -> None:
    """Tail-risk VaR and ES (historical, normal, filtered simulation, extreme value) of a weighted portfolio."""
    settings = _settings(config)
    for root in roots:
        if root.strip().upper() not in settings.instruments:
            _fail(f"unknown root {root!r} (see `instruments`)")
    try:
        with _data(settings.data_dir / "curves"), _ui.status("fitting the tail models"):
            run = services.tail_risk_run(
                settings, roots, _weights(weights), methods=method, level=level, horizon=horizon, window=window,
                sims=sims, seed=seed, backtest=backtest, dist=dist,
            )  # fmt: skip
    except ConfigError as exc:
        _fail(str(exc))
    if run.as_of is None:
        _ui.problem(run.results[0].note)
        raise typer.Exit(1)
    _ui.info(
        f"{', '.join(run.weights)} as of {run.as_of.date()}, {run.n_returns} return dates, "
        f"level {level}, horizon {horizon}"
    )
    table = pd.DataFrame({
        "method": [r.method for r in run.results],
        "VaR": ["nan" if r.note else f"{r.var:.2%}" for r in run.results],
        "ES": ["nan" if r.note or r.es != r.es else f"{r.es:.2%}" for r in run.results],
        "n": [r.n for r in run.results],
    })  # fmt: skip
    _ui.show(_ui.table(table, title="Tail risk (fraction of capital)"))
    for res in run.results:
        if res.note:
            _ui.warn(f"{res.method}: {res.note}")
    if run.backtests:
        bt = pd.DataFrame({
            "method": list(run.backtests),
            "exceptions": [
                f"{v['exceptions']:.0f} of {v['n']:.0f} (expected {v['expected']:.1f})" for v in run.backtests.values()
            ],
            "Kupiec p": [f"{v['kupiec_p']:.3f}" for v in run.backtests.values()],
            "independence p": [f"{v['independence_p']:.3f}" for v in run.backtests.values()],
        })  # fmt: skip
        _ui.show(_ui.table(bt, title="One-day rolling VaR backtest (a small p rejects the model)"))
    if all(res.note for res in run.results):
        raise typer.Exit(1)


@app.command("vintages", rich_help_panel=DATA)
def vintages_command(
    file: Annotated[Path, typer.Argument(help="CSV with observed, vintage, value (one row per publication).")],
    as_of: Annotated[str | None, typer.Option("--as-of", help="Read as known on this day (default: latest).")] = None,
) -> None:
    """Read a revised series point in time and measure how much it is revised after the first release."""
    try:
        run = services.vintage_run(file, when=as_of)
    except (ConfigError, ValueError) as exc:
        _fail(str(exc))
    if run.when is None:
        _ui.problem("the file has no usable row")
        raise typer.Exit(1)
    known = run.known.rename("value").rename_axis("observed").reset_index()
    _ui.show(_ui.table(known.tail(12), title=f"Latest observations known on {run.when.date()}"))
    s = run.stats
    if s.n:
        _ui.info(
            f"revisions: {s.n} observation(s) re-published; mean {s.mean:+.4g}, up {s.up_share:.0%}, "
            f"t = {s.t_stat:.2f} (a large |t| means the first estimates are biased)"
        )
    else:
        _ui.info("no observation was re-published: nothing is revised")


@app.command("universe", rich_help_panel=DATA)
def universe_command(
    file: Annotated[Path, typer.Argument(help="CSV with root, listed, delisted (one row per listing spell).")],
    as_of: Annotated[str | None, typer.Option("--as-of", help="Day (default: latest date in the file).")] = None,
    roots: Annotated[list[str] | None, typer.Option("--roots", help="Stored roots to measure the bias on.")] = None,
    lag: Annotated[int, typer.Option(help="Sessions between a listing and the first tradable day.")] = 1,
    config: Config = None,
) -> None:
    """List who was tradable on a day and, with --roots, how much a survivors-only study overstates returns."""
    settings = _settings(config) if roots else None
    try:
        with _data(settings.data_dir / "curves") if settings else contextlib.nullcontext():
            run = services.universe_run(file, settings, roots, when=as_of, lag=lag)
    except (ConfigError, ValueError) as exc:
        _fail(str(exc))
    _ui.info(
        f"{run.when.date()}: {len(run.members)} tradable ({', '.join(run.members)}); "
        f"still listed: {', '.join(run.survivors)}"
    )
    if run.bias is not None:
        _ui.show(
            _ui.table(
                run.bias.table.rename_axis("year").reset_index(), title="Equal-weight return by year (sum of daily)"
            )
        )
        _ui.info(
            f"mean survivorship bias {run.bias.mean_bias:+.2%} a year"
            + (f" ({run.bias.note})" if run.bias.note else "")
        )


@app.command("serve", rich_help_panel=SERVER)
def serve_command(
    port: Annotated[
        int, typer.Option(min=1, max=65535, help="Port on 127.0.0.1 (the server never binds another address).")
    ] = 8765,
    config: Config = None,
) -> None:
    """Serve the HTTP API on 127.0.0.1 (needs the ``api`` extra); Ctrl+C stops it."""
    settings = _settings(config)
    try:
        api = importlib.import_module("commodities_quant.api")
    except DependencyError as exc:
        _ui.error(str(exc), prefix=False)  # the message already says what to install
        raise typer.Exit(2) from None
    _ui.ok(f"serving http://{api.HOST}:{port} (docs at /docs); Ctrl+C stops")
    try:
        api.serve(port=port, settings=settings)
    except (OSError, SystemExit) as exc:
        if isinstance(exc, SystemExit) and not exc.code:
            return
        _ui.problem(f"could not serve on {api.HOST}:{port} (port in use? see the log)")
        raise typer.Exit(1) from None


# --- paper accounts ---------------------------------------------------------------------------------------------------

paper = _App(help="Paper accounts: follow a backtest signal with whole contracts, limits and costs. No real orders.")
app.add_typer(paper, name="paper", rich_help_panel=RESEARCH)

Account = Annotated[str, typer.Argument(help="Account name.")]


def _paper(call: Callable[[], Any]) -> Any:
    """Run a paper service; missing data exits with 1, a bad argument or account with 2."""
    try:
        return call()
    except DataNotFoundError as exc:
        _ui.problem(str(exc))
        raise typer.Exit(1) from None
    except (ConfigError, ContractError) as exc:
        _fail(str(exc))


@paper.command("init")
def paper_init_command(
    account: Account,
    signal: Annotated[str, typer.Argument(help=" | ".join(SIGNALS))],
    roots: Annotated[list[str], typer.Argument(help="Roots to trade (no spreads).")],
    start: Annotated[str | None, typer.Option(help="First deciding day (default: the last stored day).")] = None,
    lookback: Annotated[int | None, typer.Option(help="Signal window (default: [parameters.lookback]).")] = None,
    target: Annotated[float | None, typer.Option(help="Annual volatility (default: [parameters.backtest]).")] = None,
    sizing: Annotated[str | None, typer.Option(help="Sizing (default: [parameters.backtest]).")] = None,
    buffer: Annotated[float | None, typer.Option(help="No-trade band (default: [parameters.backtest]).")] = None,
    flip: Annotated[bool | None, typer.Option("--flip/--no-flip", help="Trade the opposite sign.")] = None,
    capital: Annotated[float, typer.Option(help="Starting equity, US$.")] = 1_000_000.0,
    max_gross: Annotated[float, typer.Option(help="Largest sum of notionals, multiple of equity.")] = 2.0,
    max_product: Annotated[float, typer.Option(help="Largest notional of one root, fraction of equity.")] = 0.40,
    max_drawdown: Annotated[float, typer.Option(help="Fall from the peak after which no order adds risk.")] = 0.20,
    fill: Annotated[str, typer.Option(help="next | close: the settlement that fills an order.")] = "next",
    cost_bps: Annotated[float, typer.Option(help="Cost, bp of the notional traded.")] = 2.0,
    slip_bps: Annotated[float, typer.Option(help="Slippage, bp of the notional traded.")] = 1.0,
    fractional: Annotated[bool, typer.Option("--fractional/--whole", help="Allow fractions of a contract.")] = False,
    limit_pct: Annotated[float | None, typer.Option(help="Daily price limit (return): orders wait.")] = None,
    config: Config = None,
) -> None:
    """Open an account. Its signal, roots and every parameter are frozen, those of config.toml included."""
    given = {"lookback": lookback, "target": target, "sizing": sizing, "buffer": buffer, "flip": flip}
    settings = _settings(config)
    opened = _paper(
        lambda: services.paper_init(
            settings, account, signal, roots, _parse_date(start, "--start"),
            {k: v for k, v in given.items() if v is not None}, capital, max_gross, max_product, max_drawdown, fill,
            cost_bps, slip_bps, fractional, limit_pct, _today(),
        )
    )  # fmt: skip
    _ui.ok(
        f"opened {opened.name}: {opened.signal} on {', '.join(opened.roots)}, US$ {opened.rules.capital:,.0f}, "
        f"from {opened.start}"
    )


@paper.command("run")
def paper_run_command(
    account: Account,
    end: Annotated[str | None, typer.Option(help="Last day (default: the last day every root has).")] = None,
    config: Config = None,
) -> None:
    """Add the stored sessions the account has not seen, in order. Safe to run again."""
    settings = _settings(config)
    run = _paper(lambda: services.paper_run(settings, account, _parse_date(end, "--end")))
    for root, last in run.waiting.items():
        _ui.warn(f"{root}: last stored day is {last}; the account waits for it (fetch {root})")
    if not run.saved:
        _ui.problem(f"could not save {run.account.name} (see the log); nothing changed")
        raise typer.Exit(1)
    if not run.days:
        _ui.ok(f"{run.account.name}: up to date ({run.account.through or 'no day yet'})")
        return
    if len(run.fills):
        _ui.show(_ui.table(run.fills, title="Fills", floatfmt="{:,.2f}"))
    state = run.account.state
    _ui.ok(
        f"{run.account.name}: {run.days} day(s) to {run.account.through}, equity US$ {state.equity:,.0f}, "
        f"{len(state.orders)} order(s) for the next session"
    )
    if run.missing:
        _ui.warn(f"{run.missing} position-day(s) without a price: not marked until a price comes (fetch the roots)")
    if run.silent:
        _ui.warn(f"the signal has no value for {', '.join(run.silent)} on {run.account.through} (too little history?)")
    _halted(run.account)


def _halted(account: services.PaperAccount) -> None:
    if account.state.halted:
        limit = account.rules.max_drawdown
        _ui.warn(f"stopped: the drawdown passed {limit:.0%}; orders only reduce positions until `paper resume`")


@paper.command("status")
def paper_status_command(account: Account, config: Config = None) -> None:
    """Equity, limits, positions and performance of an account."""
    settings = _settings(config)
    status = _paper(lambda: services.paper_status(settings, account))
    now = status.account
    rows: dict[str, Any] = {
        "signal": now.signal,
        "roots": ", ".join(now.roots),
        "through": now.through,
        "equity": f"{now.state.equity:,.2f}",
        "capital": f"{now.rules.capital:,.2f}",
        "drawdown": f"{1 - now.state.equity / now.state.peak:.2%}",
        "stopped": now.state.halted,
        "fill": now.rules.fill,
    }
    if len(status.ledgers["equity"]):
        rows["days without a price"] = int((status.ledgers["equity"]["n_missing"] > 0).sum())
        gross = float(status.ledgers["equity"]["gross"].iloc[-1])
        rows["gross"] = (
            f"{gross / now.state.equity:.2f}x of {now.rules.max_gross:g}x" if now.state.equity > 0 else "n/a"
        )
    _ui.show(_ui.kv_table(rows, title=f"Paper account {now.name}"))
    positions = status.ledgers["positions"]
    held = positions[positions["base_date"] == pd.Timestamp(now.through)] if now.through else positions
    if len(held):
        _ui.show(_ui.table(held.drop(columns="base_date"), title="Positions", floatfmt="{:,.2f}"))
    if status.stats is not None:
        _ui.show(_ui.kv_table(status.stats.__dict__, title="Performance"))
    _halted(now)


@paper.command("orders")
def paper_orders_command(account: Account, config: Config = None) -> None:
    """Orders waiting for the next session."""
    settings = _settings(config)
    now = _paper(lambda: services.paper_account(settings, account))
    if not now.state.orders:
        _ui.ok(f"{now.name}: no order waiting ({now.through or 'no day yet'})")
        return
    rows = [
        (o.decided, o.root, o.contract, "buy" if o.quantity > 0 else "sell", abs(o.quantity)) for o in now.state.orders
    ]
    frame = pd.DataFrame(rows, columns=["decided", "root", "contract", "side", "contracts"])
    _ui.show(_ui.table(frame, title="Orders", floatfmt="{:,.2f}"))


@paper.command("resume")
def paper_resume_command(account: Account, config: Config = None) -> None:
    """Lift the drawdown stop; the peak restarts at the current equity."""
    settings = _settings(config)
    now = _paper(lambda: services.paper_resume(settings, account))
    _ui.ok(f"{now.name}: resumed at US$ {now.state.equity:,.2f}")


def main() -> None:
    """Entry point of the ``commodities-quant`` console script."""
    app()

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

import numpy as np
import pandas as pd
import typer

from commodities_quant import __version__
from commodities_quant.backfill import backfill_files
from commodities_quant.backtest import backtest as run_backtest
from commodities_quant.carry import roll_yield
from commodities_quant.config import Settings, load_settings
from commodities_quant.continuous import continuous_series
from commodities_quant.contracts import MONTH_CODES, ContractSpec
from commodities_quant.errors import BackendError, ConfigError, ContractError
from commodities_quant.fetch import fetch_history
from commodities_quant.options import attach_forwards, implied_vols, load_option_quotes
from commodities_quant.panel import AssetPanel, asset_panel
from commodities_quant.performance import performance
from commodities_quant.providers import PROVIDERS
from commodities_quant.risk import book, historical_var, load_portfolio, monte_carlo_var, parametric_var, risk_returns
from commodities_quant.seasonality import BUCKETS, seasonal_profile
from commodities_quant.signals import carry_signal, momentum, seasonal_signal, ts_sign, value, vol_target
from commodities_quant.spreads import SpreadSpec, spread_series
from commodities_quant.storage import load_frame, load_history, merge_history, save_frame, save_history
from commodities_quant.sweep import momentum_sweep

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


def _write(frame: pd.DataFrame, target: Path, label: str, source: Path | str, value: str) -> None:
    if frame.empty or frame[value].isna().all():
        typer.echo(f"nothing written: no usable {label} {value} from {source} (see the log)")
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
    _write(result, target, spec.root, source, "price")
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
    _write(result, target, spec.root, source, "roll_yield")
    last = result.iloc[-1]
    typer.echo(
        f"wrote {len(result)} rows to {target}: {_span(result)}, {int(result['roll_yield'].isna().sum())} NaN row(s)"
    )
    typer.echo(
        f"last: {last['near']}/{last['far']} roll yield {last['roll_yield']:+.2%} a year on {last['base_date'].date()}"
    )


def _spread_inputs(settings: Settings, spread: SpreadSpec) -> dict[str, pd.DataFrame]:
    histories = {}
    for root in dict.fromkeys(leg.root for leg in spread.legs):
        path = settings.history_path(root)
        frame = load_history(path)
        if frame.empty:
            typer.echo(f"no data in {path} (missing or unreadable file; fetch {root} first)")
            raise typer.Exit(1)
        histories[root] = frame
    return histories


def _get_spread(settings: Settings, name: str) -> SpreadSpec:
    try:
        return settings.spread(name)
    except ConfigError as exc:
        _fail(str(exc))


@app.command()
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
    result = spread_series(_spread_inputs(settings, spec), spec, depth=depth)
    _write(result, target, spec.name, "the legs' histories", "value")
    last = result.iloc[-1]
    package = "/".join(str(last[f"contract_{i + 1}"]) for i in range(len(spec.legs)))
    typer.echo(
        f"wrote {len(result)} rows to {target}: {_span(result)}, {int(result['rolled'].sum())} roll(s), "
        f"{int(result['pnl'].iloc[1:].isna().sum())} NaN pnl row(s)"
    )
    typer.echo(f"last: {package} = {last['value']:.4g} {spec.unit} on {last['base_date'].date()}")


@app.command()
def spreads(config: Config = None) -> None:
    """List the configured spreads (built-ins plus config.toml)."""
    settings = _settings(config)

    def legs(s: SpreadSpec) -> str:
        return ", ".join(
            f"{leg.qty:+g} {leg.unit} {leg.root}" + (f" (+{leg.offset})" if leg.offset else "") for leg in s.legs
        )

    table = pd.DataFrame(
        [
            {
                "name": s.name,
                "title": s.title,
                "unit": s.unit,
                "legs": legs(s),
                "driver cycle": "".join(MONTH_CODES[m] for m in s.driver.roll_cycle),
            }
            for s in sorted(settings.spreads.values(), key=lambda s: s.name)
        ]
    )
    with pd.option_context("display.max_colwidth", None):
        typer.echo(table.to_string(index=False))


@app.command()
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
    if target.strip().lower() in settings.spreads:
        spec = settings.spread(target)
        frame = spread_series(_spread_inputs(settings, spec), spec, depth=depth)
        series, what, unit = frame.set_index("base_date")["pnl"], f"spread {spec.name} pnl", spec.unit
    else:
        _, root_spec = _load(config, target)
        source = input_path if input_path is not None else settings.history_path(root_spec.root)
        frame = continuous_series(_actual_input(source), root_spec, depth=depth)
        rets = frame.set_index("base_date")["ret"]
        series, what, unit = (
            pd.Series(np.log1p(rets.to_numpy(dtype=float)), index=rets.index),
            f"{root_spec.root} log returns",
            "log",
        )
    if frame.empty or series.isna().all():
        typer.echo(f"nothing to profile for {target} (see the log)")
        raise typer.Exit(1)
    profile = seasonal_profile(series, by=by)
    typer.echo(f"{what} by {by} ({unit}; per-year sums, then across years):")
    typer.echo(profile.to_string(float_format=lambda v: f"{v:.4g}"))


SIGNALS = ("momentum", "carry", "value", "seasonal")
_DEFAULT_LOOKBACK = {"momentum": 252, "value": 1260, "carry": 1, "seasonal": 0}


def _asset_frames(
    settings: Settings, assets: list[str], depth: int
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], set[str]]:
    """Series, roll yields and spread names of the requested assets; unknown -> exit 2, missing data skipped."""
    frames: dict[str, pd.DataFrame] = {}
    yields: dict[str, pd.DataFrame] = {}
    spread_names: set[str] = set()
    for asset in assets:
        key = asset.strip().lower()
        if key in settings.spreads:
            spec = settings.spreads[key]
            legs = {leg.root: load_history(settings.history_path(leg.root)) for leg in spec.legs}
            empty = [r for r, h in legs.items() if h.empty]
            if empty:
                typer.echo(f"{spec.name}: no data for leg(s) {', '.join(empty)}; skipped")
                continue
            frames[spec.name] = spread_series(legs, spec, depth=depth)
            spread_names.add(spec.name)
            continue
        try:
            root_spec = settings.spec(asset)
        except ContractError:
            _fail(f"unknown asset {asset!r}: neither a spread nor a root (see `spreads`, `instruments`)")
        history = load_history(settings.history_path(root_spec.root))
        if history.empty:
            typer.echo(f"{root_spec.root}: no data in {settings.history_path(root_spec.root)}; skipped")
            continue
        frames[root_spec.root] = continuous_series(history, root_spec, depth=depth)
        yields[root_spec.root] = roll_yield(history, root_spec)
    return frames, yields, spread_names


def _score(
    name: str, panel: AssetPanel, yields: dict[str, pd.DataFrame], lookback: int, skip: int, by: str, min_years: int
) -> pd.DataFrame:
    if name == "momentum":
        return momentum(panel, lookback, skip)
    if name == "value":
        return value(panel, lookback)
    if name == "carry":
        return carry_signal(yields, panel, window=lookback)
    return seasonal_signal(panel, by=by, min_years=min_years)


@app.command("backtest")
def backtest_command(
    signal: Annotated[str, typer.Argument(help="momentum | carry | value | seasonal")],
    assets: Annotated[list[str], typer.Argument(help="Roots and/or spread names.")],
    lookback: Annotated[int | None, typer.Option(help="Window (default: momentum 252, value 1260, carry 1).")] = None,
    skip: Annotated[int, typer.Option(help="Momentum: most recent rows left out.")] = 21,
    target: Annotated[float, typer.Option(help="Annual volatility per asset.")] = 0.10,
    vol_window: Annotated[int, typer.Option(help="Volatility window (rows).")] = 60,
    cost_bps: Annotated[float, typer.Option(help="Cost per unit of notional traded, roots (bp).")] = 2.0,
    by: Annotated[str, typer.Option(help="Seasonal bucket: month | week | dayofyear.")] = "month",
    min_years: Annotated[int, typer.Option(help="Seasonal: earlier years required.")] = 3,
    depth: Annotated[int, typer.Option(help="Roll-cycle depth of every series.")] = 1,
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
    frames, yields, spread_names = _asset_frames(settings, assets, depth)
    panel = asset_panel(frames)
    if panel.pnl.empty:
        typer.echo("no data for any asset (fetch the roots first)")
        raise typer.Exit(1)
    try:
        window = lookback if lookback is not None else _DEFAULT_LOOKBACK[name]
        score = _score(name, panel, yields, window, skip, by, min_years)
        positions = vol_target(ts_sign(score), panel, target=target, window=vol_window)
        costs = {a: 0.0 if a in spread_names else cost_bps * 1e-4 for a in panel.pnl.columns}
        result = run_backtest(positions, panel, costs)
    except ConfigError as exc:
        _fail(str(exc))
    target_path = output if output is not None else settings.backtest_path(name)
    if not save_frame(result.frame, target_path):
        typer.echo(f"could not save {target_path} (see the log)")
        raise typer.Exit(1)
    stats = performance(result)
    typer.echo(f"{name} on {', '.join(map(str, panel.pnl.columns))}: {_span(result.frame)} -> {target_path}")
    for key, val in stats.__dict__.items():
        typer.echo(f"  {key:13s} {val:.4g}" if isinstance(val, float) else f"  {key:13s} {val}")


def _ints(text: str, option: str) -> list[int]:
    try:
        return [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        _fail(f"{option} must be comma-separated integers, got {text!r}")


@app.command()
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
    frames, _, spread_names = _asset_frames(settings, assets, depth)
    panel = asset_panel(frames)
    if panel.pnl.empty:
        typer.echo("no data for any asset (fetch the roots first)")
        raise typer.Exit(1)
    costs = {a: 0.0 if a in spread_names else cost_bps * 1e-4 for a in panel.pnl.columns}
    try:
        table = momentum_sweep(panel, *grid, target=target, costs=costs, device=device)
    except (ConfigError, BackendError) as exc:
        _fail(str(exc))
    target_path = output if output is not None else settings.backtest_path("momentum_sweep")
    if not save_frame(table, target_path):
        typer.echo(f"could not save {target_path} (see the log)")
        raise typer.Exit(1)
    typer.echo(f"{len(table)} combination(s) on {', '.join(map(str, panel.pnl.columns))} -> {target_path}")
    typer.echo(table.sort_values("sharpe", ascending=False).to_string(index=False, float_format=lambda v: f"{v:.4g}"))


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


@app.command("iv")
def iv_command(
    quotes: Annotated[Path, typer.Argument(help="Option quotes, CSV or Parquet (see the docs for the columns).")],
    rate: Annotated[float, typer.Option(help="Continuously compounded rate where the quotes have none.")] = 0.0,
    config: Config = None,
    output: Output = None,
) -> None:
    """Implied vols of option quotes (Black-76); prints the ATM vol of each expiry."""
    settings = _settings(config)
    try:
        frame = load_option_quotes(quotes)
    except ConfigError as exc:
        _fail(str(exc))
    if frame.empty:
        typer.echo(f"no usable quote in {quotes} (see the log)")
        raise typer.Exit(1)
    if frame["forward"].isna().any():
        roots = sorted(set(frame.loc[frame["forward"].isna(), "underlying"]))
        frame = attach_forwards(frame, {r: load_history(settings.history_path(r)) for r in roots})
    out = implied_vols(frame, rate=rate)
    if out["iv"].isna().all():
        typer.echo("no implied vol could be computed (prices outside the no-arbitrage bounds? see the log)")
        raise typer.Exit(1)
    target = output if output is not None else settings.options_path(quotes.stem)
    if not save_frame(out, target):
        typer.echo(f"could not save {target} (see the log)")
        raise typer.Exit(1)
    typer.echo(f"{len(out)} quote(s), {int(out['iv'].isna().sum())} without a vol -> {target}")
    for (date, root, expiry), group in out.groupby(["base_date", "underlying", "expiry"], sort=True):
        usable = group[group["iv"].notna()]
        if usable.empty:
            typer.echo(f"  {pd.Timestamp(date).date()} {root} {pd.Timestamp(expiry).date()}: no vol")
            continue
        atm = usable.loc[usable["k"].abs().idxmin()]
        typer.echo(
            f"  {pd.Timestamp(date).date()} {root} {pd.Timestamp(expiry).date()}: ATM vol {atm['iv']:.4f} "
            f"(k {atm['k']:+.3f}), {len(group)} quote(s)"
        )


RISK_METHODS: dict[str, tuple[str, ...]] = {
    "all": ("historical", "parametric", "mc"),
    "historical": ("historical",),
    "parametric": ("parametric",),
    "mc": ("mc",),
}


def _risk_inputs(settings: Settings, roots: list[str]) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Front continuous series and price unit of each root; exit 2 on an unknown root, 1 on a missing history."""
    frames, units = {}, {}
    for root in roots:
        try:
            spec = settings.spec(root)
        except ContractError:
            _fail(f"unknown root {root!r} in the portfolio (see `instruments`)")
        history = load_history(settings.history_path(spec.root))
        if history.empty:
            typer.echo(f"{root}: no stored history in {settings.history_path(spec.root)} (fetch it first)")
            raise typer.Exit(1)
        frames[root] = continuous_series(history, spec)
        units[root] = spec.unit
    return frames, units


def _risk_date(frames: dict[str, pd.DataFrame], parsed: dt.date | None) -> pd.Timestamp:
    """``--as-of``, or the last date on which every root has a return (exit 1 if there is none)."""
    if parsed is not None:
        return pd.Timestamp(parsed)
    common = risk_returns(frames, pd.Timestamp.max.normalize(), window=10**9)
    if common.empty:
        typer.echo("no date on which every root has a return")
        raise typer.Exit(1)
    return pd.Timestamp(common.index.max())


@app.command("risk")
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
    frames, units = _risk_inputs(settings, list(dict.fromkeys(frame["underlying"])))
    when = _risk_date(frames, _parse_date(as_of, "--as-of"))
    returns = risk_returns(frames, when, window=window)
    run = {
        "historical": lambda b: historical_var(b, returns, level, horizon, window),
        "parametric": lambda b: parametric_var(b, returns, level, horizon, window),
        "mc": lambda b: monte_carlo_var(b, returns, level, horizon, window, n_paths=paths, seed=seed, device=device),
    }
    try:
        the_book = book(frame, when, units)
        results = [run[m](the_book) for m in RISK_METHODS[choice]]
    except (ConfigError, BackendError) as exc:
        _fail(str(exc))
    typer.echo(
        f"{len(frame)} position(s) on {', '.join(the_book.roots)}, as of {when.date()}, level {level}, "
        f"horizon {horizon} day(s), {the_book.currency}"
    )
    for res in results:
        if res.note:
            typer.echo(f"  {res.method:12s} VaR nan  ES nan  ({res.note})")
        else:
            typer.echo(f"  {res.method:12s} VaR {res.var:,.2f}  ES {res.es:,.2f}  ({res.n_scenarios} scenarios)")
    if all(res.note for res in results):
        raise typer.Exit(1)


def main() -> None:
    """Entry point of the ``commodities-quant`` console script."""
    app()

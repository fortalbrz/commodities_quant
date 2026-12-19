"""Command line ``commodities-quant`` (extra ``cli``): a thin shell, no business logic. The library never imports it."""

from __future__ import annotations

from typing import Annotated

import typer

from commodities_quant import __version__

app = typer.Typer(add_completion=False, help="Commodity futures research toolkit.")


@app.callback(invoke_without_command=True)
def root(
    ctx: typer.Context,
    version: Annotated[bool, typer.Option("--version", help="Show the version and exit.")] = False,
) -> None:
    """Commodity futures research toolkit."""
    if version:
        typer.echo(f"commodities-quant {__version__}")
    elif ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


def main() -> None:
    """Entry point of the ``commodities-quant`` console script."""
    app()

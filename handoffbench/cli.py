"""HandoffBench command-line interface (`hb`)."""

from __future__ import annotations

import typer

app = typer.Typer(help="HandoffBench: blind obedience to handoff notes on real ICU charts.", no_args_is_help=True)
data_app = typer.Typer(help="Data download and ingestion.", no_args_is_help=True)
app.add_typer(data_app, name="data")


@app.command()
def version() -> None:
    """Print the package version."""
    from handoffbench import __version__

    typer.echo(__version__)


@data_app.command("build")
def data_build() -> None:
    """Ingest raw MIMIC-IV Demo + eICU Demo into normalised Parquet."""
    raise typer.Exit("Not implemented yet (Phase 1).")


if __name__ == "__main__":
    app()

"""Typer-based CLI for gpu-mt5-bt.

Subcommands:

* ``run`` — load a YAML config, build the param grid, dispatch shards.
* ``report`` — generate the HTML report from a finished run directory.
* ``validate`` — diff a finished run vs an MT5 strategy-tester .htm export.
* ``cluster`` — convenience wrappers around ``ray start``.
* ``strategies`` — list registered strategy names.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from gpu_mt5_bt import __version__

app = typer.Typer(
    name="gpu-mt5-bt",
    help="Distributed GPU-accelerated MetaTrader 5 strategy backtester.",
    add_completion=False,
)
cluster_app = typer.Typer(help="Convenience wrappers around `ray start`.")
app.add_typer(cluster_app, name="cluster")

console = Console()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


@app.callback()
def _root(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
    version: bool = typer.Option(False, "--version", help="Print version and exit."),
) -> None:
    _setup_logging(verbose)
    if version:
        typer.echo(f"gpu-mt5-bt {__version__}")
        raise typer.Exit(0)


@app.command()
def run(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    resume: bool = typer.Option(False, "--resume", help="Resume a crashed run by re-using the latest matching directory."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the resolved config and grid size, then exit."),
    local: bool = typer.Option(False, "--local", help="Force in-process execution (skip Ray)."),
    device: Optional[str] = typer.Option(None, help="Force 'gpu' or 'cpu'."),
) -> None:
    """Run a backtest or parameter optimization sweep."""
    from gpu_mt5_bt.config import load_config
    from gpu_mt5_bt.distributed.coordinator import (
        prepare_run,
        run_distributed,
        run_local,
    )

    cfg = load_config(config)

    state = prepare_run(cfg, resume=resume)
    n_combos = state.param_matrix.shape[0]
    n_shards = len(state.shards)
    bars_n = state.bars.n_bars
    typer.secho(
        f"Strategy: {cfg.strategy} · Symbol: {cfg.data.symbol} {cfg.data.timeframe}",
        fg=typer.colors.CYAN,
    )
    typer.echo(f"Bars: {bars_n}  Combos: {n_combos}  Shards: {n_shards}  Output: {state.artifacts.run_dir}")

    if dry_run:
        typer.secho("Dry run — exiting before execution.", fg=typer.colors.YELLOW)
        return

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total} shards"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )
    task_id = progress.add_task("Running", total=n_shards)
    if state.completed_shards:
        progress.update(task_id, advance=len(state.completed_shards))

    def cb(done: int, total: int) -> None:
        progress.update(task_id, completed=done)

    started = time.monotonic()
    with progress:
        try:
            if local or cfg.distributed.ray_address == "local":
                run_local(state, progress_cb=cb, device=device)
            else:
                run_distributed(state, progress_cb=cb)
        except KeyboardInterrupt:
            typer.secho("\nInterrupted — partial results have been streamed to disk.", fg=typer.colors.YELLOW)
            raise typer.Exit(130)
    elapsed = time.monotonic() - started
    typer.secho(
        f"Done in {elapsed:.1f}s. Results: {state.artifacts.results_parquet}",
        fg=typer.colors.GREEN,
    )


@app.command()
def report(run_dir: Path = typer.Argument(..., exists=True, file_okay=False)) -> None:
    """Generate ``report.html`` for a finished run directory."""
    from gpu_mt5_bt.reporting.html import build_report

    out = build_report(run_dir)
    typer.secho(f"Report: {out}", fg=typer.colors.GREEN)


@app.command()
def validate(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    mt5_report: Path = typer.Argument(..., exists=True, dir_okay=False),
    tolerance: float = typer.Option(0.1, help="Allowed final-equity drift, in percent."),
    json_out: bool = typer.Option(False, "--json", help="Emit a machine-readable JSON diff."),
) -> None:
    """Diff GPU results against an MT5 strategy-tester HTML export."""
    from gpu_mt5_bt.validation.mt5_compare import compare_with_mt5_report

    diff = compare_with_mt5_report(run_dir, mt5_report, tolerance_pct=tolerance)
    if json_out:
        typer.echo(json.dumps(diff, indent=2, default=str))
        raise typer.Exit(0 if diff["passed"] else 1)
    table = Table(title="MT5 vs GPU")
    table.add_column("Metric")
    table.add_column("MT5", justify="right")
    table.add_column("GPU", justify="right")
    table.add_column("Δ", justify="right")
    fe_delta = diff["deltas"]["final_equity_pct"]
    table.add_row(
        "Final equity",
        f"{diff['mt5']['final_equity']:,.2f}",
        f"{diff['gpu']['final_equity']:,.2f}",
        f"{fe_delta:+.4f}%",
    )
    table.add_row(
        "Profit factor",
        str(diff["mt5"]["profit_factor"]),
        f"{diff['gpu']['profit_factor']:.2f}",
        "—",
    )
    table.add_row(
        "Max drawdown",
        str(diff["mt5"]["max_drawdown"]),
        f"{diff['gpu']['max_drawdown']:.2f}",
        "—",
    )
    table.add_row(
        "Total trades",
        str(diff["mt5"]["total_trades"]),
        str(diff["gpu"]["total_trades"]),
        "—",
    )
    console.print(table)
    if diff["passed"]:
        typer.secho(f"PASS — within {tolerance}% tolerance.", fg=typer.colors.GREEN)
        raise typer.Exit(0)
    typer.secho(f"FAIL — diff {fe_delta:.4f}% exceeds {tolerance}%.", fg=typer.colors.RED)
    raise typer.Exit(1)


@app.command()
def strategies() -> None:
    """List the strategies registered in this build."""
    from gpu_mt5_bt.strategies import REGISTRY, list_strategies

    table = Table(title="Registered strategies")
    table.add_column("name")
    table.add_column("parameters")
    table.add_column("defaults")
    for n in list_strategies():
        s = REGISTRY[n]
        table.add_row(n, ", ".join(s.param_names), str(s.default_params))
    console.print(table)


@cluster_app.command("start")
def cluster_start(
    head: bool = typer.Option(False, "--head", help="Start as the head node of a new cluster."),
    address: Optional[str] = typer.Option(None, "--address", help="Address of the head to attach to."),
    num_gpus: Optional[int] = typer.Option(None, help="Number of GPUs to advertise."),
    num_cpus: Optional[int] = typer.Option(None, help="Number of CPUs to advertise."),
    port: int = typer.Option(6379, help="Head node Redis/GCS port."),
) -> None:
    """Convenience wrapper around `ray start`."""
    if not shutil.which("ray"):
        typer.secho(
            "ray executable not found — install with `pip install 'ray[default]'`.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(2)
    cmd: list[str] = ["ray", "start"]
    if head:
        cmd += ["--head", f"--port={port}"]
    if address:
        cmd += [f"--address={address}"]
    if num_gpus is not None:
        cmd += [f"--num-gpus={num_gpus}"]
    if num_cpus is not None:
        cmd += [f"--num-cpus={num_cpus}"]
    typer.echo("$ " + " ".join(cmd))
    sys.exit(subprocess.call(cmd))


@cluster_app.command("stop")
def cluster_stop() -> None:
    """Convenience wrapper around `ray stop`."""
    if not shutil.which("ray"):
        typer.secho("ray executable not found.", fg=typer.colors.RED)
        raise typer.Exit(2)
    sys.exit(subprocess.call(["ray", "stop"]))


if __name__ == "__main__":
    app()

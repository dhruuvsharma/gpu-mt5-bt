"""Render the HTML report from a finished run directory."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape

from gpu_mt5_bt.reporting.plots import (
    drawdown_figure,
    equity_curve_figure,
    heatmap_figure,
    metric_histogram,
)


_TEMPLATES_DIR = Path(__file__).parent / "templates"


def _make_env() -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=select_autoescape(["html"]),
    )

    def _fmt(v: Any, places: int = 2) -> str:
        try:
            f = float(v)
            if f != f:  # NaN
                return "—"
            if f == float("inf") or f == float("-inf"):
                return "∞" if f > 0 else "-∞"
            return f"{f:,.{places}f}"
        except (TypeError, ValueError):
            return str(v)

    env.filters["fmt"] = _fmt
    return env


def _human_runtime(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {int(sec)}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes)}m"


def build_report(run_dir: str | Path, *, output: Path | None = None) -> Path:
    """Generate ``report.html`` for a finished run directory."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    metadata_path = run_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.json missing in {run_dir}")
    config_path = run_dir / "config.yaml"
    results_path = run_dir / "results.parquet"
    trades_path = run_dir / "trades_top.parquet"

    meta_raw = json.loads(metadata_path.read_text())
    config_raw = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
    starting_balance = float(
        ((config_raw.get("execution") or {}).get("starting_balance") or 10_000.0)
    )

    results = pl.read_parquet(results_path) if results_path.exists() else pl.DataFrame()
    trades = pl.read_parquet(trades_path) if trades_path.exists() else pl.DataFrame()

    # Pick best combo by configured metric.
    metric = meta_raw.get("metric_to_optimize", "final_equity")
    best_row: dict[str, Any] = {}
    if not results.is_empty() and metric in results.columns:
        sort_desc = pl.col(metric).is_finite()  # ignore NaN/inf
        ranked = results.filter(sort_desc).sort(metric, descending=True)
        if ranked.is_empty():
            ranked = results
        best_row = ranked.row(0, named=True)

    best_combo_id = int(best_row.get("combo_id", -1)) if best_row else -1
    best_trades = (
        trades.filter(pl.col("combo_id") == best_combo_id) if not trades.is_empty() else trades
    )

    # Plotly assets — load via CDN for offline-capable rendering.
    plotly_script = '<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>'
    eq_div = equity_curve_figure(best_trades, starting_balance).to_html(
        full_html=False, include_plotlyjs=False, div_id="eq"
    )
    dd_div = drawdown_figure(best_trades, starting_balance).to_html(
        full_html=False, include_plotlyjs=False, div_id="dd"
    )

    param_cols = [c for c in results.columns if c.startswith("param_")]
    param_names_clean = [c.removeprefix("param_") for c in param_cols]
    histograms: list[str] = []
    for m in ("final_equity", "sharpe", "profit_factor", "max_drawdown_pct"):
        if m in results.columns:
            histograms.append(
                metric_histogram(results, m).to_html(
                    full_html=False, include_plotlyjs=False, div_id=f"hist_{m}"
                )
            )

    heatmaps: list[str] = []
    if len(param_cols) >= 2 and metric in results.columns:
        # Pair every param with every other (limit to first 4 to keep the report small).
        max_params = min(4, len(param_cols))
        for i in range(max_params):
            for j in range(i + 1, max_params):
                fig = heatmap_figure(results, param_cols[i], param_cols[j], metric)
                if fig is not None:
                    heatmaps.append(
                        fig.to_html(
                            full_html=False, include_plotlyjs=False,
                            div_id=f"heat_{i}_{j}",
                        )
                    )

    top_n = min(20, results.height)
    top_rows: list[dict[str, Any]] = []
    if top_n > 0 and metric in results.columns:
        top = results.filter(pl.col(metric).is_finite()).sort(metric, descending=True).head(top_n)
        top_rows = list(top.iter_rows(named=True))

    trade_rows: list[dict[str, Any]] = []
    for r in best_trades.head(100).iter_rows(named=True):
        r2 = dict(r)
        try:
            r2["open_time_str"] = datetime.fromtimestamp(
                float(r["open_time"]), tz=timezone.utc
            ).strftime("%Y-%m-%d %H:%M")
            r2["close_time_str"] = datetime.fromtimestamp(
                float(r["close_time"]), tz=timezone.utc
            ).strftime("%Y-%m-%d %H:%M")
        except (OSError, ValueError):
            r2["open_time_str"] = str(r["open_time"])
            r2["close_time_str"] = str(r["close_time"])
        trade_rows.append(r2)

    win_rate = 0.0
    if best_row.get("total_trades", 0) > 0:
        win_rate = 100.0 * best_row.get("winning_trades", 0) / best_row["total_trades"]

    best_summary = {
        "final_equity": best_row.get("final_equity", starting_balance),
        "profit_factor": best_row.get("profit_factor", 0.0),
        "sharpe": best_row.get("sharpe", 0.0),
        "sortino": best_row.get("sortino", 0.0),
        "max_drawdown_pct": best_row.get("max_drawdown_pct", 0.0),
        "calmar": best_row.get("calmar", 0.0),
        "total_trades": int(best_row.get("total_trades", 0)),
        "win_rate_pct": win_rate,
        "params": {p: best_row.get(f"param_{p}", "—") for p in param_names_clean},
    }

    started_at_iso = meta_raw.get("started_at", datetime.now(timezone.utc).isoformat())
    try:
        started_at = datetime.fromisoformat(started_at_iso.replace("Z", "+00:00"))
        runtime_secs = max(0.0, (datetime.now(timezone.utc) - started_at).total_seconds())
    except Exception:
        runtime_secs = 0.0

    meta = {
        "strategy": meta_raw.get("strategy", "?"),
        "symbol": meta_raw.get("symbol", "?"),
        "timeframe": meta_raw.get("timeframe", "?"),
        "n_bars": meta_raw.get("n_bars", 0),
        "n_combos": meta_raw.get("n_combos", results.height),
        "metric_to_optimize": metric,
        "starting_balance": starting_balance,
        "start": (config_raw.get("data") or {}).get("start"),
        "end": (config_raw.get("data") or {}).get("end"),
        "runtime_human": _human_runtime(runtime_secs),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }

    env = _make_env()
    template = env.get_template("report.html.j2")
    html = template.render(
        meta=meta,
        best=best_summary,
        equity_div=eq_div,
        drawdown_div=dd_div,
        heatmaps=heatmaps,
        histograms=histograms,
        top_n=top_n,
        param_columns=param_cols,
        top_rows=top_rows,
        trade_rows=trade_rows,
        plotly_script=plotly_script,
    )

    out_path = output or run_dir / "report.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path


__all__ = ["build_report"]

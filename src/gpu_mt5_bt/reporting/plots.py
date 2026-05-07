"""Plotly figures used in the HTML report."""

from __future__ import annotations

from typing import Optional

import numpy as np
import plotly.graph_objects as go
import polars as pl


def equity_curve_figure(trades: pl.DataFrame, starting_balance: float) -> go.Figure:
    """Cumulative equity reconstructed from a chronological list of closed trades."""
    if trades.is_empty():
        fig = go.Figure()
        fig.add_annotation(text="No trades", x=0.5, y=0.5, showarrow=False)
        return fig
    sorted_trades = trades.sort("close_time")
    cumulative = starting_balance + sorted_trades["profit"].cum_sum().to_numpy()
    times = sorted_trades["close_time"].to_numpy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=times,
            y=cumulative,
            mode="lines",
            name="Equity",
            line={"width": 2},
        )
    )
    fig.update_layout(
        title="Equity curve (best run)",
        xaxis_title="Time (epoch seconds)",
        yaxis_title="Account currency",
        height=380,
    )
    return fig


def drawdown_figure(trades: pl.DataFrame, starting_balance: float) -> go.Figure:
    if trades.is_empty():
        return go.Figure()
    sorted_trades = trades.sort("close_time")
    eq = starting_balance + sorted_trades["profit"].cum_sum().to_numpy()
    peak = np.maximum.accumulate(eq)
    dd_pct = np.where(peak > 0, (peak - eq) / peak, 0.0)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sorted_trades["close_time"].to_numpy(),
            y=-dd_pct * 100,
            mode="lines",
            name="Drawdown %",
            line={"color": "crimson"},
            fill="tozeroy",
        )
    )
    fig.update_layout(
        title="Drawdown (best run)",
        xaxis_title="Time (epoch seconds)",
        yaxis_title="Drawdown (%)",
        height=300,
    )
    return fig


def metric_histogram(results: pl.DataFrame, metric: str) -> go.Figure:
    if results.is_empty() or metric not in results.columns:
        return go.Figure()
    vals = results[metric].drop_nulls().to_numpy()
    if vals.size == 0:
        return go.Figure()
    finite = vals[np.isfinite(vals)]
    fig = go.Figure(go.Histogram(x=finite, nbinsx=40))
    fig.update_layout(title=f"{metric} distribution",
                      xaxis_title=metric, yaxis_title="combos", height=260)
    return fig


def heatmap_figure(
    results: pl.DataFrame,
    x_param: str,
    y_param: str,
    z_metric: str,
) -> Optional[go.Figure]:
    """2D heatmap of mean ``z_metric`` over (x_param, y_param) with all other
    parameters averaged out. Returns ``None`` if either column is missing."""
    if x_param not in results.columns or y_param not in results.columns:
        return None
    if z_metric not in results.columns:
        return None
    pivot = (
        results.group_by([x_param, y_param])
        .agg(pl.col(z_metric).mean().alias(z_metric))
        .sort([y_param, x_param])
    )
    xs = sorted(pivot[x_param].unique().to_list())
    ys = sorted(pivot[y_param].unique().to_list())
    grid = np.full((len(ys), len(xs)), np.nan)
    x_index = {v: i for i, v in enumerate(xs)}
    y_index = {v: i for i, v in enumerate(ys)}
    for x_v, y_v, z_v in pivot.iter_rows():
        grid[y_index[y_v], x_index[x_v]] = z_v
    fig = go.Figure(
        go.Heatmap(
            z=grid, x=xs, y=ys, colorscale="Viridis", colorbar={"title": z_metric}
        )
    )
    fig.update_layout(
        title=f"{z_metric} by {x_param} × {y_param}",
        xaxis_title=x_param,
        yaxis_title=y_param,
        height=380,
    )
    return fig


__all__ = [
    "equity_curve_figure",
    "drawdown_figure",
    "metric_histogram",
    "heatmap_figure",
]

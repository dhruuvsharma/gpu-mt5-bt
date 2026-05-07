"""Performance metrics: CPU references and (where useful) device helpers.

Strategy kernels accumulate running statistics in registers and write final
values to ``out_metrics`` at the end of the bar loop. The CPU functions in
this module are the reference implementation used to (a) verify the kernel
on a synthetic series and (b) re-derive metrics from the per-trade table
when generating reports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# Layout of the per-combo ``out_metrics`` row. Strategy kernels MUST write to
# every slot (use 0.0 / NaN as a sentinel where the metric is undefined).

M_FINAL_EQUITY = 0
M_PEAK_EQUITY = 1
M_MAX_DRAWDOWN = 2  # absolute, in account currency
M_MAX_DRAWDOWN_PCT = 3
M_TOTAL_TRADES = 4
M_WINNING_TRADES = 5
M_LOSING_TRADES = 6
M_GROSS_PROFIT = 7
M_GROSS_LOSS = 8  # positive number
M_LARGEST_WIN = 9
M_LARGEST_LOSS = 10  # positive number
M_TOTAL_COMMISSION = 11
M_TOTAL_SWAP = 12
M_SHARPE = 13
M_SORTINO = 14
M_PROFIT_FACTOR = 15
M_CALMAR = 16
M_STOPPED_OUT = 17  # 0.0 or 1.0
M_BARS_PROCESSED = 18
M_TRADES_OVERFLOW = 19  # number of trades dropped because the buffer was full

METRICS_SIZE = 20


METRIC_NAMES: dict[int, str] = {
    M_FINAL_EQUITY: "final_equity",
    M_PEAK_EQUITY: "peak_equity",
    M_MAX_DRAWDOWN: "max_drawdown",
    M_MAX_DRAWDOWN_PCT: "max_drawdown_pct",
    M_TOTAL_TRADES: "total_trades",
    M_WINNING_TRADES: "winning_trades",
    M_LOSING_TRADES: "losing_trades",
    M_GROSS_PROFIT: "gross_profit",
    M_GROSS_LOSS: "gross_loss",
    M_LARGEST_WIN: "largest_win",
    M_LARGEST_LOSS: "largest_loss",
    M_TOTAL_COMMISSION: "total_commission",
    M_TOTAL_SWAP: "total_swap",
    M_SHARPE: "sharpe",
    M_SORTINO: "sortino",
    M_PROFIT_FACTOR: "profit_factor",
    M_CALMAR: "calmar",
    M_STOPPED_OUT: "stopped_out",
    M_BARS_PROCESSED: "bars_processed",
    M_TRADES_OVERFLOW: "trades_overflow",
}


# Annualization factors per timeframe (bars per year). Used by Sharpe/Sortino/Calmar.
ANNUALIZATION: dict[str, float] = {
    "M1": 60 * 24 * 252,
    "M5": 12 * 24 * 252,
    "M15": 4 * 24 * 252,
    "M30": 2 * 24 * 252,
    "H1": 24 * 252,
    "H4": 6 * 252,
    "D1": 252,
    "W1": 52,
    "MN1": 12,
}


@dataclass
class MetricSummary:
    """Convenience view over a single metrics row."""

    final_equity: float
    max_drawdown: float
    max_drawdown_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    gross_profit: float
    gross_loss: float
    sharpe: float
    sortino: float
    profit_factor: float
    calmar: float
    stopped_out: bool
    bars_processed: int

    @classmethod
    def from_row(cls, row: np.ndarray) -> "MetricSummary":
        return cls(
            final_equity=float(row[M_FINAL_EQUITY]),
            max_drawdown=float(row[M_MAX_DRAWDOWN]),
            max_drawdown_pct=float(row[M_MAX_DRAWDOWN_PCT]),
            total_trades=int(row[M_TOTAL_TRADES]),
            winning_trades=int(row[M_WINNING_TRADES]),
            losing_trades=int(row[M_LOSING_TRADES]),
            gross_profit=float(row[M_GROSS_PROFIT]),
            gross_loss=float(row[M_GROSS_LOSS]),
            sharpe=float(row[M_SHARPE]),
            sortino=float(row[M_SORTINO]),
            profit_factor=float(row[M_PROFIT_FACTOR]),
            calmar=float(row[M_CALMAR]),
            stopped_out=bool(row[M_STOPPED_OUT]),
            bars_processed=int(row[M_BARS_PROCESSED]),
        )


# ---------------------------------------------------------------------------
# CPU reference implementations
# ---------------------------------------------------------------------------


def max_drawdown_cpu(equity: np.ndarray) -> tuple[float, float]:
    """Return (absolute drawdown, drawdown as a fraction of running peak)."""
    if equity.size == 0:
        return 0.0, 0.0
    peak = np.maximum.accumulate(equity)
    dd = peak - equity
    if peak.max() <= 0.0:
        return float(dd.max()), 0.0
    dd_pct = np.divide(dd, peak, out=np.zeros_like(dd), where=peak > 0)
    return float(dd.max()), float(dd_pct.max())


def sharpe_cpu(returns: np.ndarray, periods_per_year: float = 24 * 252) -> float:
    """Annualised Sharpe ratio from per-bar fractional returns."""
    if returns.size < 2:
        return 0.0
    std = float(returns.std(ddof=1))
    if std == 0.0 or not math.isfinite(std):
        return 0.0
    return float(returns.mean() / std * math.sqrt(periods_per_year))


def sortino_cpu(returns: np.ndarray, periods_per_year: float = 24 * 252) -> float:
    if returns.size < 2:
        return 0.0
    downside = returns[returns < 0.0]
    if downside.size == 0:
        return 0.0
    std = float(downside.std(ddof=1)) if downside.size > 1 else float(abs(downside.mean()))
    if std == 0.0 or not math.isfinite(std):
        return 0.0
    return float(returns.mean() / std * math.sqrt(periods_per_year))


def profit_factor_cpu(trade_pnls: np.ndarray) -> float:
    if trade_pnls.size == 0:
        return 0.0
    gross_profit = float(trade_pnls[trade_pnls > 0].sum())
    gross_loss = float(-trade_pnls[trade_pnls < 0].sum())
    if gross_loss == 0.0:
        return float("inf") if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def calmar_cpu(
    equity: np.ndarray, periods_per_year: float = 24 * 252
) -> float:
    if equity.size < 2 or equity[0] <= 0:
        return 0.0
    n_years = (equity.size - 1) / periods_per_year
    if n_years <= 0:
        return 0.0
    total_ret = (equity[-1] / equity[0]) - 1.0
    annual_ret = (1.0 + total_ret) ** (1.0 / n_years) - 1.0 if total_ret > -1.0 else -1.0
    _, dd_pct = max_drawdown_cpu(equity)
    if dd_pct <= 0:
        return 0.0
    return annual_ret / dd_pct


def annualization_for(timeframe: str) -> float:
    return ANNUALIZATION.get(timeframe.upper(), 24 * 252)


__all__ = [
    "M_FINAL_EQUITY",
    "M_PEAK_EQUITY",
    "M_MAX_DRAWDOWN",
    "M_MAX_DRAWDOWN_PCT",
    "M_TOTAL_TRADES",
    "M_WINNING_TRADES",
    "M_LOSING_TRADES",
    "M_GROSS_PROFIT",
    "M_GROSS_LOSS",
    "M_LARGEST_WIN",
    "M_LARGEST_LOSS",
    "M_TOTAL_COMMISSION",
    "M_TOTAL_SWAP",
    "M_SHARPE",
    "M_SORTINO",
    "M_PROFIT_FACTOR",
    "M_CALMAR",
    "M_STOPPED_OUT",
    "M_BARS_PROCESSED",
    "M_TRADES_OVERFLOW",
    "METRICS_SIZE",
    "METRIC_NAMES",
    "ANNUALIZATION",
    "MetricSummary",
    "max_drawdown_cpu",
    "sharpe_cpu",
    "sortino_cpu",
    "profit_factor_cpu",
    "calmar_cpu",
    "annualization_for",
]

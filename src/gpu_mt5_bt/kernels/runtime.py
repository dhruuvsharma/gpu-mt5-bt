"""Generic backtest runtime: trade-record layout and shared helpers.

Strategy kernels handle their own loop body (different signal logic per
strategy), but they all share the same trade-record schema and the same
metrics finalisation. The CPU reference path uses the helpers in
:mod:`gpu_mt5_bt.kernels.metrics` and :mod:`gpu_mt5_bt.execution.costs`
directly.
"""

from __future__ import annotations

import math

import numpy as np

try:
    from numba import cuda

    _HAVE_CUDA = True
except Exception:  # pragma: no cover
    cuda = None  # type: ignore[assignment]
    _HAVE_CUDA = False


# ---------------------------------------------------------------------------
# Trade record layout (one row per executed trade)
# ---------------------------------------------------------------------------

T_OPEN_TIME = 0       # epoch seconds
T_CLOSE_TIME = 1
T_SIDE = 2            # +1 long, -1 short
T_OPEN_PRICE = 3
T_CLOSE_PRICE = 4
T_LOTS = 5
T_PROFIT = 6          # net P&L (after spread, commission, swap)
T_COMMISSION = 7
T_SWAP = 8
T_OPEN_BAR = 9
T_CLOSE_BAR = 10
T_REASON = 11         # 0=signal, 1=SL, 2=TP, 3=trail, 4=stop_out, 5=end_of_data

TRADE_FIELDS = 12

REASON_SIGNAL = 0
REASON_SL = 1
REASON_TP = 2
REASON_TRAIL = 3
REASON_STOP_OUT = 4
REASON_END_OF_DATA = 5


def empty_trade_buffer(n_combos: int, max_trades: int) -> np.ndarray:
    """Allocate an ``out_trades`` buffer filled with NaN."""
    arr = np.full((n_combos, max_trades, TRADE_FIELDS), np.nan, dtype=np.float64)
    return arr


# ---------------------------------------------------------------------------
# CPU helpers
# ---------------------------------------------------------------------------


def trades_to_records(trades: np.ndarray) -> list[dict]:
    """Convert a (max_trades, TRADE_FIELDS) slice into a list of dicts.

    NaN-padded rows (i.e. unused slots) are skipped.
    """
    out: list[dict] = []
    for row in trades:
        if math.isnan(row[T_OPEN_TIME]):
            continue
        out.append(
            {
                "open_time": float(row[T_OPEN_TIME]),
                "close_time": float(row[T_CLOSE_TIME]),
                "side": int(row[T_SIDE]),
                "open_price": float(row[T_OPEN_PRICE]),
                "close_price": float(row[T_CLOSE_PRICE]),
                "lots": float(row[T_LOTS]),
                "profit": float(row[T_PROFIT]),
                "commission": float(row[T_COMMISSION]),
                "swap": float(row[T_SWAP]),
                "open_bar": int(row[T_OPEN_BAR]),
                "close_bar": int(row[T_CLOSE_BAR]),
                "reason": int(row[T_REASON]),
            }
        )
    return out


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------


if _HAVE_CUDA:  # pragma: no cover - GPU-only branch

    @cuda.jit(device=True, inline=True)
    def record_trade_device(
        out_trades,
        combo_idx,
        slot,
        open_time,
        close_time,
        side,
        open_price,
        close_price,
        lots,
        profit,
        commission,
        swap,
        open_bar,
        close_bar,
        reason,
    ):
        """Write a trade row at ``out_trades[combo_idx, slot]``.

        Returns the next slot index (capped at trade-buffer width). Caller is
        responsible for tracking overflow.
        """
        if slot < out_trades.shape[1]:
            out_trades[combo_idx, slot, T_OPEN_TIME] = open_time
            out_trades[combo_idx, slot, T_CLOSE_TIME] = close_time
            out_trades[combo_idx, slot, T_SIDE] = side
            out_trades[combo_idx, slot, T_OPEN_PRICE] = open_price
            out_trades[combo_idx, slot, T_CLOSE_PRICE] = close_price
            out_trades[combo_idx, slot, T_LOTS] = lots
            out_trades[combo_idx, slot, T_PROFIT] = profit
            out_trades[combo_idx, slot, T_COMMISSION] = commission
            out_trades[combo_idx, slot, T_SWAP] = swap
            out_trades[combo_idx, slot, T_OPEN_BAR] = open_bar
            out_trades[combo_idx, slot, T_CLOSE_BAR] = close_bar
            out_trades[combo_idx, slot, T_REASON] = reason
            return slot + 1
        return slot

else:  # pragma: no cover
    record_trade_device = None


__all__ = [
    "T_OPEN_TIME",
    "T_CLOSE_TIME",
    "T_SIDE",
    "T_OPEN_PRICE",
    "T_CLOSE_PRICE",
    "T_LOTS",
    "T_PROFIT",
    "T_COMMISSION",
    "T_SWAP",
    "T_OPEN_BAR",
    "T_CLOSE_BAR",
    "T_REASON",
    "TRADE_FIELDS",
    "REASON_SIGNAL",
    "REASON_SL",
    "REASON_TP",
    "REASON_TRAIL",
    "REASON_STOP_OUT",
    "REASON_END_OF_DATA",
    "empty_trade_buffer",
    "trades_to_records",
    "record_trade_device",
]

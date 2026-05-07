"""Execution-cost device functions and CPU references.

The MT5 strategy tester applies the following adjustments to every simulated
trade. Each is exposed both as a pure-Python function (used by tests and the
CPU reference path) and as a ``@cuda.jit(device=True)`` device function
(called from strategy kernels at hot path).

The ``ExecutionConfig`` Pydantic model is packed into a flat float64 array
when crossing into kernel land — the index constants below define the layout.
"""

from __future__ import annotations

import math

import numpy as np

from gpu_mt5_bt.config import ExecutionConfig, PositionSizingConfig

try:
    from numba import cuda

    _HAVE_CUDA = True
except Exception:  # pragma: no cover
    cuda = None  # type: ignore[assignment]
    _HAVE_CUDA = False


# Layout of the flat float64 ``exec_cfg`` array passed to kernels.
EXEC_STARTING_BALANCE = 0
EXEC_LEVERAGE = 1
EXEC_COMMISSION_PER_LOT = 2
EXEC_SLIPPAGE_POINTS = 3
EXEC_SLIPPAGE_MODEL = 4  # 0 fixed, 1 normal
EXEC_SPREAD_MODE = 5  # -1 from_bars, else fixed (in points)
EXEC_STOP_OUT_PCT = 6
EXEC_TRIPLE_SWAP_WED = 7
EXEC_SWAP_LONG = 8
EXEC_SWAP_SHORT = 9
EXEC_POINT_SIZE = 10
EXEC_CONTRACT_SIZE = 11
EXEC_POSITION_MODE = 12  # 0 fixed, 1 percent_risk, 2 martingale
EXEC_POS_LOT = 13
EXEC_POS_RISK_PCT = 14
EXEC_POS_MARTINGALE_MULT = 15
EXEC_POS_MAX_LOT = 16
EXEC_MAX_TRADES = 17
EXEC_SEED = 18

EXEC_CFG_SIZE = 19


def pack_exec_cfg(
    execution: ExecutionConfig,
    sizing: PositionSizingConfig,
    *,
    max_trades: int,
    seed: int,
) -> np.ndarray:
    """Pack runtime config into a flat float64 array for GPU upload."""
    out = np.zeros(EXEC_CFG_SIZE, dtype=np.float64)
    out[EXEC_STARTING_BALANCE] = execution.starting_balance
    out[EXEC_LEVERAGE] = execution.leverage
    out[EXEC_COMMISSION_PER_LOT] = execution.commission_per_lot
    out[EXEC_SLIPPAGE_POINTS] = execution.slippage_points
    out[EXEC_SLIPPAGE_MODEL] = 0.0 if execution.slippage_model == "fixed" else 1.0
    if execution.spread_mode == "from_bars":
        out[EXEC_SPREAD_MODE] = -1.0
    else:
        out[EXEC_SPREAD_MODE] = float(execution.spread_mode)
    out[EXEC_STOP_OUT_PCT] = execution.stop_out_pct
    out[EXEC_TRIPLE_SWAP_WED] = 1.0 if execution.triple_swap_wednesday else 0.0
    out[EXEC_SWAP_LONG] = execution.swap_long_per_lot
    out[EXEC_SWAP_SHORT] = execution.swap_short_per_lot
    out[EXEC_POINT_SIZE] = execution.point_size
    out[EXEC_CONTRACT_SIZE] = execution.contract_size
    out[EXEC_POSITION_MODE] = {"fixed_lot": 0.0, "percent_risk": 1.0, "martingale": 2.0}[
        sizing.mode
    ]
    out[EXEC_POS_LOT] = sizing.lot
    out[EXEC_POS_RISK_PCT] = sizing.risk_pct
    out[EXEC_POS_MARTINGALE_MULT] = sizing.martingale_multiplier
    out[EXEC_POS_MAX_LOT] = sizing.max_lot
    out[EXEC_MAX_TRADES] = float(max_trades)
    out[EXEC_SEED] = float(seed)
    return out


# ---------------------------------------------------------------------------
# CPU reference helpers — same arithmetic as the device functions below.
# ---------------------------------------------------------------------------


def apply_spread_cpu(price: float, side: int, spread_points: float, point_size: float) -> float:
    """Add/subtract half-spread to a fill price. Spread is in MT5 *points*.

    For a buy we pay the ask (= mid + spread_points * point_size); for a sell
    we receive the bid (= mid - spread_points * point_size). MT5's strategy
    tester treats the bar close/open as the bid; the ask is bid + spread.
    """
    half = spread_points * point_size
    return price + half if side > 0 else price - half


def commission_cpu(lots: float, commission_per_lot: float) -> float:
    """Round-turn commission per lot. MT5 charges this on entry typically;
    we charge once per closed trade for simplicity (matches MT5 'per deal')."""
    return abs(lots) * commission_per_lot


def lot_for_combo_cpu(
    balance: float,
    cfg: np.ndarray,
    *,
    last_pl: float = 0.0,
    consecutive_losses: int = 0,
    risk_distance: float = 0.0,
) -> float:
    """Compute lot size for the next trade according to the configured mode."""
    mode = int(cfg[EXEC_POSITION_MODE])
    max_lot = cfg[EXEC_POS_MAX_LOT]
    if mode == 0:  # fixed_lot
        lots = cfg[EXEC_POS_LOT]
    elif mode == 1:  # percent_risk
        risk_money = balance * cfg[EXEC_POS_RISK_PCT]
        if risk_distance <= 0.0:
            lots = cfg[EXEC_POS_LOT]
        else:
            # risk_money = lots * contract_size * risk_distance
            lots = risk_money / (cfg[EXEC_CONTRACT_SIZE] * risk_distance)
    else:  # martingale
        lots = cfg[EXEC_POS_LOT] * (cfg[EXEC_POS_MARTINGALE_MULT] ** consecutive_losses)
    if lots > max_lot:
        lots = max_lot
    if lots < 0.01:
        lots = 0.01
    return lots


def is_swap_day_cpu(epoch_seconds: float, prev_epoch_seconds: float) -> tuple[int, bool]:
    """Detect whether a position rolled over a session boundary.

    Returns ``(weekday_of_close, crossed_midnight)``. We define "rolled over"
    as the UTC date changing between two consecutive bars.
    """
    secs_per_day = 86400
    day_now = int(epoch_seconds // secs_per_day)
    day_prev = int(prev_epoch_seconds // secs_per_day)
    crossed = day_now != day_prev
    # 1970-01-01 was a Thursday. With 0=Sunday convention Thursday is 4,
    # so weekday(day) = (day + 4) % 7.
    weekday = (day_now + 4) % 7  # 0=Sunday … 6=Saturday
    return weekday, crossed


def swap_for_bar_cpu(
    side: int,
    lots: float,
    epoch_seconds: float,
    prev_epoch_seconds: float,
    cfg: np.ndarray,
) -> float:
    """Per-bar swap accrual. Positions held over UTC midnight pay swap;
    Wednesday close-of-day applies triple if configured."""
    weekday, crossed = is_swap_day_cpu(epoch_seconds, prev_epoch_seconds)
    if not crossed:
        return 0.0
    rate = cfg[EXEC_SWAP_LONG] if side > 0 else cfg[EXEC_SWAP_SHORT]
    multiplier = 3.0 if (weekday == 3 and cfg[EXEC_TRIPLE_SWAP_WED] > 0.5) else 1.0
    return rate * lots * multiplier


def fx_pnl_cpu(
    side: int, open_price: float, close_price: float, lots: float, contract_size: float
) -> float:
    """Profit in account currency, ignoring FX cross-rate (assume USD-quoted).

    For EURUSD the formula is: pnl = side * (close - open) * lots * contract_size.
    """
    return side * (close_price - open_price) * lots * contract_size


# ---------------------------------------------------------------------------
# GPU device functions
# ---------------------------------------------------------------------------


if _HAVE_CUDA:  # pragma: no cover - GPU-only branch

    @cuda.jit(device=True, inline=True)
    def apply_spread_device(price, side, spread_points, point_size):
        half = spread_points * point_size
        if side > 0:
            return price + half
        return price - half

    @cuda.jit(device=True, inline=True)
    def commission_device(lots, commission_per_lot):
        if lots < 0.0:
            lots = -lots
        return lots * commission_per_lot

    @cuda.jit(device=True, inline=True)
    def fx_pnl_device(side, open_price, close_price, lots, contract_size):
        return side * (close_price - open_price) * lots * contract_size

    @cuda.jit(device=True, inline=True)
    def lot_for_combo_device(
        balance,
        cfg,
        consecutive_losses,
        risk_distance,
    ):
        mode = cfg[EXEC_POSITION_MODE]
        max_lot = cfg[EXEC_POS_MAX_LOT]
        lots = cfg[EXEC_POS_LOT]
        if mode > 0.5 and mode < 1.5:  # percent_risk
            risk_money = balance * cfg[EXEC_POS_RISK_PCT]
            if risk_distance > 0.0:
                lots = risk_money / (cfg[EXEC_CONTRACT_SIZE] * risk_distance)
        elif mode > 1.5:  # martingale
            mult = 1.0
            for _ in range(consecutive_losses):
                mult *= cfg[EXEC_POS_MARTINGALE_MULT]
            lots = cfg[EXEC_POS_LOT] * mult
        if lots > max_lot:
            lots = max_lot
        if lots < 0.01:
            lots = 0.01
        return lots

    @cuda.jit(device=True, inline=True)
    def swap_for_bar_device(side, lots, epoch_seconds, prev_epoch_seconds, cfg):
        secs_per_day = 86400.0
        day_now = math.floor(epoch_seconds / secs_per_day)
        day_prev = math.floor(prev_epoch_seconds / secs_per_day)
        if day_now == day_prev:
            return 0.0
        weekday = int((day_now + 4) % 7)
        rate = cfg[EXEC_SWAP_LONG] if side > 0 else cfg[EXEC_SWAP_SHORT]
        mult = 3.0 if (weekday == 3 and cfg[EXEC_TRIPLE_SWAP_WED] > 0.5) else 1.0
        return rate * lots * mult

else:  # pragma: no cover
    apply_spread_device = None
    commission_device = None
    fx_pnl_device = None
    lot_for_combo_device = None
    swap_for_bar_device = None


__all__ = [
    "EXEC_CFG_SIZE",
    "EXEC_STARTING_BALANCE",
    "EXEC_LEVERAGE",
    "EXEC_COMMISSION_PER_LOT",
    "EXEC_SLIPPAGE_POINTS",
    "EXEC_SLIPPAGE_MODEL",
    "EXEC_SPREAD_MODE",
    "EXEC_STOP_OUT_PCT",
    "EXEC_TRIPLE_SWAP_WED",
    "EXEC_SWAP_LONG",
    "EXEC_SWAP_SHORT",
    "EXEC_POINT_SIZE",
    "EXEC_CONTRACT_SIZE",
    "EXEC_POSITION_MODE",
    "EXEC_POS_LOT",
    "EXEC_POS_RISK_PCT",
    "EXEC_POS_MARTINGALE_MULT",
    "EXEC_POS_MAX_LOT",
    "EXEC_MAX_TRADES",
    "EXEC_SEED",
    "pack_exec_cfg",
    "apply_spread_cpu",
    "commission_cpu",
    "lot_for_combo_cpu",
    "is_swap_day_cpu",
    "swap_for_bar_cpu",
    "fx_pnl_cpu",
    "apply_spread_device",
    "commission_device",
    "fx_pnl_device",
    "lot_for_combo_device",
    "swap_for_bar_device",
]

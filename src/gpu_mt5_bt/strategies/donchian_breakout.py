"""Donchian channel breakout with ATR stop.

Signal:
* Go long when bar's high breaks above the prior ``channel_period``-bar high.
* Go short when bar's low breaks below the prior ``channel_period``-bar low.
* Exit when price closes against an opposite ``exit_period`` channel.
* Hard stop at ``stop_atr_mult * ATR(atr_period)`` from entry.

Parameters (in order):
    0: channel_period   (int)
    1: exit_period      (int)
    2: atr_period       (int)
    3: stop_atr_mult    (float)
"""

from __future__ import annotations

import math

import numpy as np

from gpu_mt5_bt.data.schema import COL_CLOSE, COL_HIGH, COL_LOW, COL_TIME
from gpu_mt5_bt.execution.costs import (
    EXEC_COMMISSION_PER_LOT,
    EXEC_CONTRACT_SIZE,
    EXEC_POINT_SIZE,
    EXEC_SLIPPAGE_POINTS,
    EXEC_SPREAD_MODE,
    EXEC_STARTING_BALANCE,
    EXEC_STOP_OUT_PCT,
    apply_spread_cpu,
    commission_cpu,
    fx_pnl_cpu,
    lot_for_combo_cpu,
    swap_for_bar_cpu,
)
from gpu_mt5_bt.kernels.indicators import atr_cpu, donchian_cpu
from gpu_mt5_bt.kernels.metrics import (
    M_BARS_PROCESSED, M_CALMAR, M_FINAL_EQUITY, M_GROSS_LOSS, M_GROSS_PROFIT,
    M_LARGEST_LOSS, M_LARGEST_WIN, M_LOSING_TRADES, M_MAX_DRAWDOWN,
    M_MAX_DRAWDOWN_PCT, M_PEAK_EQUITY, M_PROFIT_FACTOR, M_SHARPE, M_SORTINO,
    M_STOPPED_OUT, M_TOTAL_COMMISSION, M_TOTAL_SWAP, M_TOTAL_TRADES,
    M_TRADES_OVERFLOW, M_WINNING_TRADES, METRICS_SIZE,
)
from gpu_mt5_bt.kernels.runtime import (
    REASON_SIGNAL, REASON_SL, REASON_STOP_OUT,
    T_CLOSE_BAR, T_CLOSE_PRICE, T_CLOSE_TIME, T_COMMISSION, T_LOTS,
    T_OPEN_BAR, T_OPEN_PRICE, T_OPEN_TIME, T_PROFIT, T_REASON, T_SIDE, T_SWAP,
    TRADE_FIELDS, empty_trade_buffer,
)
from gpu_mt5_bt.strategies.base import Strategy, register_strategy

try:
    from numba import cuda

    _HAVE_CUDA = True
except Exception:  # pragma: no cover
    cuda = None  # type: ignore[assignment]
    _HAVE_CUDA = False


_PARAM_NAMES = ("channel_period", "exit_period", "atr_period", "stop_atr_mult")


def _spread_pts(spread_mode: float, bar_spread: float) -> float:
    return bar_spread if spread_mode < -0.5 else spread_mode


def _record(trades, slot, *, ot, ct, side, op, cp, lots, pnl, comm, swap, ob, cb, reason) -> int:
    if slot >= trades.shape[0]:
        return slot
    trades[slot, T_OPEN_TIME] = ot
    trades[slot, T_CLOSE_TIME] = ct
    trades[slot, T_SIDE] = side
    trades[slot, T_OPEN_PRICE] = op
    trades[slot, T_CLOSE_PRICE] = cp
    trades[slot, T_LOTS] = lots
    trades[slot, T_PROFIT] = pnl
    trades[slot, T_COMMISSION] = comm
    trades[slot, T_SWAP] = swap
    trades[slot, T_OPEN_BAR] = ob
    trades[slot, T_CLOSE_BAR] = cb
    trades[slot, T_REASON] = reason
    return slot + 1


def _run_one_combo_cpu(
    bars: np.ndarray,
    channel_period: int,
    exit_period: int,
    atr_period: int,
    stop_atr_mult: float,
    exec_cfg: np.ndarray,
    max_trades: int,
):
    n = bars.shape[0]
    upper, lower = donchian_cpu(bars[:, COL_HIGH], bars[:, COL_LOW], channel_period)
    upper_ex, lower_ex = donchian_cpu(bars[:, COL_HIGH], bars[:, COL_LOW], exit_period)
    atr_arr = atr_cpu(bars[:, COL_HIGH], bars[:, COL_LOW], bars[:, COL_CLOSE], atr_period)

    point = exec_cfg[EXEC_POINT_SIZE]
    contract = exec_cfg[EXEC_CONTRACT_SIZE]
    commission_pl = exec_cfg[EXEC_COMMISSION_PER_LOT]
    slip_pts = exec_cfg[EXEC_SLIPPAGE_POINTS]
    spread_mode = exec_cfg[EXEC_SPREAD_MODE]
    stop_out_pct = exec_cfg[EXEC_STOP_OUT_PCT]
    starting_balance = exec_cfg[EXEC_STARTING_BALANCE]

    balance = starting_balance
    peak_equity = balance
    max_dd = 0.0
    max_dd_pct = 0.0
    side = 0
    open_price = 0.0
    open_time = 0.0
    open_bar = 0
    open_lots = 0.0
    open_commission = 0.0
    accrued_swap = 0.0
    consecutive_losses = 0
    last_equity = balance
    bars_returns: list[float] = []
    trades = np.full((max_trades, TRADE_FIELDS), np.nan, dtype=np.float64)
    n_trades = 0
    overflow = 0
    win = 0; loss = 0
    gross_profit = 0.0; gross_loss = 0.0
    largest_win = 0.0; largest_loss = 0.0
    total_commission = 0.0; total_swap = 0.0
    stopped_out = 0.0
    stop_price = 0.0

    start = max(channel_period, exit_period, atr_period + 1, 1)

    for i in range(start, n):
        close = bars[i, COL_CLOSE]
        high = bars[i, COL_HIGH]
        low = bars[i, COL_LOW]
        if side != 0 and i > 0:
            accrued_swap += swap_for_bar_cpu(
                side, open_lots, bars[i, COL_TIME], bars[i - 1, COL_TIME], exec_cfg
            )

        unreal = (
            fx_pnl_cpu(side, open_price, close, open_lots, contract)
            if side != 0 else 0.0
        )
        equity = balance + unreal + accrued_swap

        # Stop-out.
        if side != 0 and equity <= starting_balance * stop_out_pct:
            fill = apply_spread_cpu(close, -side, _spread_pts(spread_mode, bars[i, 6]), point)
            fill += -side * slip_pts * point
            pnl = fx_pnl_cpu(side, open_price, fill, open_lots, contract) - open_commission + accrued_swap
            balance += pnl
            if n_trades < max_trades:
                n_trades = _record(
                    trades, n_trades,
                    ot=open_time, ct=bars[i, COL_TIME], side=side,
                    op=open_price, cp=fill, lots=open_lots, pnl=pnl,
                    comm=open_commission, swap=accrued_swap,
                    ob=open_bar, cb=i, reason=REASON_STOP_OUT,
                )
            else:
                overflow += 1
            if pnl > 0: win += 1; gross_profit += pnl
            elif pnl < 0: loss += 1; gross_loss += -pnl
            total_commission += open_commission; total_swap += accrued_swap
            stopped_out = 1.0
            side = 0; open_lots = 0.0; accrued_swap = 0.0
            break

        # Hard stop hit?
        if side != 0:
            stop_hit = False
            stop_fill = 0.0
            if side > 0 and low <= stop_price:
                stop_hit = True
                stop_fill = stop_price
            elif side < 0 and high >= stop_price:
                stop_hit = True
                stop_fill = stop_price
            if stop_hit:
                fill = apply_spread_cpu(stop_fill, -side, _spread_pts(spread_mode, bars[i, 6]), point)
                fill += -side * slip_pts * point
                pnl = fx_pnl_cpu(side, open_price, fill, open_lots, contract) - open_commission + accrued_swap
                balance += pnl
                if n_trades < max_trades:
                    n_trades = _record(
                        trades, n_trades,
                        ot=open_time, ct=bars[i, COL_TIME], side=side,
                        op=open_price, cp=fill, lots=open_lots, pnl=pnl,
                        comm=open_commission, swap=accrued_swap,
                        ob=open_bar, cb=i, reason=REASON_SL,
                    )
                else:
                    overflow += 1
                if pnl > 0: win += 1; gross_profit += pnl
                elif pnl < 0:
                    loss += 1; gross_loss += -pnl
                    if -pnl > largest_loss: largest_loss = -pnl
                    consecutive_losses += 1
                if pnl > 0:
                    if pnl > largest_win: largest_win = pnl
                    consecutive_losses = 0
                total_commission += open_commission; total_swap += accrued_swap
                side = 0; open_lots = 0.0; accrued_swap = 0.0

        # Opposite-channel exit.
        if side > 0 and math.isfinite(lower_ex[i]) and close < lower_ex[i]:
            fill = apply_spread_cpu(close, -side, _spread_pts(spread_mode, bars[i, 6]), point)
            fill += -side * slip_pts * point
            pnl = fx_pnl_cpu(side, open_price, fill, open_lots, contract) - open_commission + accrued_swap
            balance += pnl
            if n_trades < max_trades:
                n_trades = _record(
                    trades, n_trades,
                    ot=open_time, ct=bars[i, COL_TIME], side=side,
                    op=open_price, cp=fill, lots=open_lots, pnl=pnl,
                    comm=open_commission, swap=accrued_swap,
                    ob=open_bar, cb=i, reason=REASON_SIGNAL,
                )
            else:
                overflow += 1
            if pnl > 0: win += 1; gross_profit += pnl
            elif pnl < 0: loss += 1; gross_loss += -pnl
            total_commission += open_commission; total_swap += accrued_swap
            side = 0; open_lots = 0.0; accrued_swap = 0.0
        elif side < 0 and math.isfinite(upper_ex[i]) and close > upper_ex[i]:
            fill = apply_spread_cpu(close, -side, _spread_pts(spread_mode, bars[i, 6]), point)
            fill += -side * slip_pts * point
            pnl = fx_pnl_cpu(side, open_price, fill, open_lots, contract) - open_commission + accrued_swap
            balance += pnl
            if n_trades < max_trades:
                n_trades = _record(
                    trades, n_trades,
                    ot=open_time, ct=bars[i, COL_TIME], side=side,
                    op=open_price, cp=fill, lots=open_lots, pnl=pnl,
                    comm=open_commission, swap=accrued_swap,
                    ob=open_bar, cb=i, reason=REASON_SIGNAL,
                )
            else:
                overflow += 1
            if pnl > 0: win += 1; gross_profit += pnl
            elif pnl < 0: loss += 1; gross_loss += -pnl
            total_commission += open_commission; total_swap += accrued_swap
            side = 0; open_lots = 0.0; accrued_swap = 0.0

        # Entry.
        if side == 0 and math.isfinite(upper[i]) and math.isfinite(lower[i]):
            atr_v = atr_arr[i]
            if math.isfinite(atr_v):
                desired = 0
                if high > upper[i]:
                    desired = +1
                elif low < lower[i]:
                    desired = -1
                if desired != 0:
                    side = desired
                    open_bar = i
                    open_time = bars[i, COL_TIME]
                    fill = apply_spread_cpu(close, side, _spread_pts(spread_mode, bars[i, 6]), point)
                    fill += side * slip_pts * point
                    open_price = fill
                    stop_distance = stop_atr_mult * atr_v
                    stop_price = fill - side * stop_distance
                    open_lots = lot_for_combo_cpu(
                        balance, exec_cfg,
                        consecutive_losses=consecutive_losses,
                        risk_distance=stop_distance,
                    )
                    open_commission = commission_cpu(open_lots, commission_pl)

        unreal2 = (
            fx_pnl_cpu(side, open_price, close, open_lots, contract)
            if side != 0 else 0.0
        )
        equity = balance + unreal2 + accrued_swap
        if last_equity > 0:
            bars_returns.append((equity - last_equity) / last_equity)
        else:
            bars_returns.append(0.0)
        last_equity = equity
        if equity > peak_equity:
            peak_equity = equity
        dd = peak_equity - equity
        if dd > max_dd:
            max_dd = dd
        if peak_equity > 0:
            ddp = dd / peak_equity
            if ddp > max_dd_pct:
                max_dd_pct = ddp

    if side != 0 and stopped_out == 0.0:
        close = bars[n - 1, COL_CLOSE]
        fill = apply_spread_cpu(close, -side, _spread_pts(spread_mode, bars[n - 1, 6]), point)
        fill += -side * slip_pts * point
        pnl = fx_pnl_cpu(side, open_price, fill, open_lots, contract) - open_commission + accrued_swap
        balance += pnl
        if n_trades < max_trades:
            n_trades = _record(
                trades, n_trades,
                ot=open_time, ct=bars[n - 1, COL_TIME], side=side,
                op=open_price, cp=fill, lots=open_lots, pnl=pnl,
                comm=open_commission, swap=accrued_swap,
                ob=open_bar, cb=n - 1, reason=REASON_SIGNAL,
            )
        else:
            overflow += 1
        if pnl > 0: win += 1; gross_profit += pnl
        elif pnl < 0: loss += 1; gross_loss += -pnl
        total_commission += open_commission; total_swap += accrued_swap

    metrics = np.zeros(METRICS_SIZE, dtype=np.float64)
    metrics[M_FINAL_EQUITY] = balance
    metrics[M_PEAK_EQUITY] = peak_equity
    metrics[M_MAX_DRAWDOWN] = max_dd
    metrics[M_MAX_DRAWDOWN_PCT] = max_dd_pct
    metrics[M_TOTAL_TRADES] = n_trades + overflow
    metrics[M_WINNING_TRADES] = win
    metrics[M_LOSING_TRADES] = loss
    metrics[M_GROSS_PROFIT] = gross_profit
    metrics[M_GROSS_LOSS] = gross_loss
    metrics[M_LARGEST_WIN] = largest_win
    metrics[M_LARGEST_LOSS] = largest_loss
    metrics[M_TOTAL_COMMISSION] = total_commission
    metrics[M_TOTAL_SWAP] = total_swap
    if bars_returns:
        rets = np.asarray(bars_returns, dtype=np.float64)
        if rets.size > 1:
            std = float(rets.std(ddof=1))
            if std > 0:
                metrics[M_SHARPE] = float(rets.mean() / std * math.sqrt(24 * 252))
            neg = rets[rets < 0]
            if neg.size > 1:
                ds = float(neg.std(ddof=1))
                if ds > 0:
                    metrics[M_SORTINO] = float(rets.mean() / ds * math.sqrt(24 * 252))
    if gross_loss > 0:
        metrics[M_PROFIT_FACTOR] = gross_profit / gross_loss
    elif gross_profit > 0:
        metrics[M_PROFIT_FACTOR] = float("inf")
    if max_dd_pct > 0 and starting_balance > 0:
        years = max(1, (n - start)) / (24 * 252)
        if years > 0:
            ratio = balance / starting_balance
            if ratio > 0:
                ann = ratio ** (1 / years) - 1
                metrics[M_CALMAR] = ann / max_dd_pct
    metrics[M_STOPPED_OUT] = stopped_out
    metrics[M_BARS_PROCESSED] = max(0, n - start)
    metrics[M_TRADES_OVERFLOW] = overflow
    return metrics, trades


def _build_kernel():  # pragma: no cover - GPU-only branch
    if not _HAVE_CUDA:
        raise RuntimeError("Numba CUDA is not available on this system")

    from gpu_mt5_bt.execution.costs import (
        apply_spread_device, commission_device, fx_pnl_device,
        lot_for_combo_device, swap_for_bar_device,
    )
    from gpu_mt5_bt.kernels.indicators import atr_at_device, donchian_at_device
    from gpu_mt5_bt.kernels.runtime import record_trade_device

    @cuda.jit
    def donchian_kernel(bars, params, exec_cfg, out_metrics, out_trades, n_bars):
        combo = cuda.grid(1)
        if combo >= params.shape[0]:
            return
        channel_period = int(params[combo, 0])
        exit_period = int(params[combo, 1])
        atr_period = int(params[combo, 2])
        stop_atr_mult = params[combo, 3]
        max_trades = out_trades.shape[1]

        point = exec_cfg[EXEC_POINT_SIZE]
        contract = exec_cfg[EXEC_CONTRACT_SIZE]
        commission_pl = exec_cfg[EXEC_COMMISSION_PER_LOT]
        slip_pts = exec_cfg[EXEC_SLIPPAGE_POINTS]
        spread_mode = exec_cfg[EXEC_SPREAD_MODE]
        stop_out_pct = exec_cfg[EXEC_STOP_OUT_PCT]
        starting_balance = exec_cfg[EXEC_STARTING_BALANCE]

        balance = starting_balance
        peak_equity = balance
        max_dd = 0.0; max_dd_pct = 0.0
        side = 0
        open_price = 0.0; open_time = 0.0; open_bar = 0
        open_lots = 0.0; open_commission = 0.0
        accrued_swap = 0.0; consecutive_losses = 0
        n_trades = 0; overflow = 0
        last_equity = balance
        ret_sum = 0.0; ret_sumsq = 0.0
        neg_sum = 0.0; neg_sumsq = 0.0
        n_returns = 0; n_neg = 0
        win = 0; loss = 0
        gross_profit = 0.0; gross_loss = 0.0
        largest_win = 0.0; largest_loss = 0.0
        total_commission = 0.0; total_swap = 0.0
        stopped_out = 0.0
        stop_price = 0.0

        start = channel_period
        if exit_period > start:
            start = exit_period
        if atr_period + 1 > start:
            start = atr_period + 1
        if start < 1:
            start = 1

        i = start
        while i < n_bars:
            close = bars[i, COL_CLOSE]
            high = bars[i, COL_HIGH]
            low = bars[i, COL_LOW]
            if side != 0 and i > 0:
                accrued_swap += swap_for_bar_device(
                    side, open_lots, bars[i, COL_TIME], bars[i - 1, COL_TIME], exec_cfg
                )
            unreal = 0.0
            if side != 0:
                unreal = fx_pnl_device(side, open_price, close, open_lots, contract)
            equity = balance + unreal + accrued_swap

            if side != 0 and equity <= starting_balance * stop_out_pct:
                fill = apply_spread_device(close, -side,
                    bars[i, 6] if spread_mode < -0.5 else spread_mode, point)
                fill += -side * slip_pts * point
                pnl = fx_pnl_device(side, open_price, fill, open_lots, contract) - open_commission + accrued_swap
                balance += pnl
                if n_trades < max_trades:
                    n_trades = record_trade_device(
                        out_trades, combo, n_trades,
                        open_time, bars[i, COL_TIME], side,
                        open_price, fill, open_lots, pnl, open_commission, accrued_swap,
                        open_bar, i, REASON_STOP_OUT,
                    )
                else:
                    overflow += 1
                if pnl > 0.0: win += 1; gross_profit += pnl
                elif pnl < 0.0: loss += 1; gross_loss += -pnl
                total_commission += open_commission; total_swap += accrued_swap
                stopped_out = 1.0
                side = 0; open_lots = 0.0; accrued_swap = 0.0
                break

            if side != 0:
                stop_hit = False
                if side > 0 and low <= stop_price:
                    stop_hit = True
                elif side < 0 and high >= stop_price:
                    stop_hit = True
                if stop_hit:
                    fill = apply_spread_device(stop_price, -side,
                        bars[i, 6] if spread_mode < -0.5 else spread_mode, point)
                    fill += -side * slip_pts * point
                    pnl = fx_pnl_device(side, open_price, fill, open_lots, contract) - open_commission + accrued_swap
                    balance += pnl
                    if n_trades < max_trades:
                        n_trades = record_trade_device(
                            out_trades, combo, n_trades,
                            open_time, bars[i, COL_TIME], side,
                            open_price, fill, open_lots, pnl, open_commission, accrued_swap,
                            open_bar, i, REASON_SL,
                        )
                    else:
                        overflow += 1
                    if pnl > 0.0:
                        win += 1; gross_profit += pnl
                        if pnl > largest_win: largest_win = pnl
                        consecutive_losses = 0
                    elif pnl < 0.0:
                        loss += 1; gross_loss += -pnl
                        if -pnl > largest_loss: largest_loss = -pnl
                        consecutive_losses += 1
                    total_commission += open_commission; total_swap += accrued_swap
                    side = 0; open_lots = 0.0; accrued_swap = 0.0

            # Channel exit.
            if side > 0:
                u_ex, l_ex = donchian_at_device(bars, i, exit_period, COL_HIGH, COL_LOW)
                if (l_ex == l_ex) and close < l_ex:
                    fill = apply_spread_device(close, -side,
                        bars[i, 6] if spread_mode < -0.5 else spread_mode, point)
                    fill += -side * slip_pts * point
                    pnl = fx_pnl_device(side, open_price, fill, open_lots, contract) - open_commission + accrued_swap
                    balance += pnl
                    if n_trades < max_trades:
                        n_trades = record_trade_device(
                            out_trades, combo, n_trades,
                            open_time, bars[i, COL_TIME], side,
                            open_price, fill, open_lots, pnl, open_commission, accrued_swap,
                            open_bar, i, REASON_SIGNAL,
                        )
                    else:
                        overflow += 1
                    if pnl > 0.0: win += 1; gross_profit += pnl
                    elif pnl < 0.0: loss += 1; gross_loss += -pnl
                    total_commission += open_commission; total_swap += accrued_swap
                    side = 0; open_lots = 0.0; accrued_swap = 0.0
            elif side < 0:
                u_ex, l_ex = donchian_at_device(bars, i, exit_period, COL_HIGH, COL_LOW)
                if (u_ex == u_ex) and close > u_ex:
                    fill = apply_spread_device(close, -side,
                        bars[i, 6] if spread_mode < -0.5 else spread_mode, point)
                    fill += -side * slip_pts * point
                    pnl = fx_pnl_device(side, open_price, fill, open_lots, contract) - open_commission + accrued_swap
                    balance += pnl
                    if n_trades < max_trades:
                        n_trades = record_trade_device(
                            out_trades, combo, n_trades,
                            open_time, bars[i, COL_TIME], side,
                            open_price, fill, open_lots, pnl, open_commission, accrued_swap,
                            open_bar, i, REASON_SIGNAL,
                        )
                    else:
                        overflow += 1
                    if pnl > 0.0: win += 1; gross_profit += pnl
                    elif pnl < 0.0: loss += 1; gross_loss += -pnl
                    total_commission += open_commission; total_swap += accrued_swap
                    side = 0; open_lots = 0.0; accrued_swap = 0.0

            # Entry.
            if side == 0:
                u, l = donchian_at_device(bars, i, channel_period, COL_HIGH, COL_LOW)
                atr_v = atr_at_device(bars, i, atr_period, COL_HIGH, COL_LOW, COL_CLOSE)
                if (u == u) and (l == l) and (atr_v == atr_v):
                    desired = 0
                    if high > u:
                        desired = 1
                    elif low < l:
                        desired = -1
                    if desired != 0:
                        side = desired
                        open_bar = i
                        open_time = bars[i, COL_TIME]
                        fill = apply_spread_device(close, side,
                            bars[i, 6] if spread_mode < -0.5 else spread_mode, point)
                        fill += side * slip_pts * point
                        open_price = fill
                        stop_distance = stop_atr_mult * atr_v
                        stop_price = fill - side * stop_distance
                        open_lots = lot_for_combo_device(balance, exec_cfg, consecutive_losses, stop_distance)
                        open_commission = commission_device(open_lots, commission_pl)

            unreal2 = 0.0
            if side != 0:
                unreal2 = fx_pnl_device(side, open_price, close, open_lots, contract)
            equity = balance + unreal2 + accrued_swap
            if last_equity > 0.0:
                r = (equity - last_equity) / last_equity
                ret_sum += r
                ret_sumsq += r * r
                n_returns += 1
                if r < 0.0:
                    neg_sum += r
                    neg_sumsq += r * r
                    n_neg += 1
            last_equity = equity
            if equity > peak_equity:
                peak_equity = equity
            dd = peak_equity - equity
            if dd > max_dd:
                max_dd = dd
            if peak_equity > 0.0:
                ddp = dd / peak_equity
                if ddp > max_dd_pct:
                    max_dd_pct = ddp
            i += 1

        if side != 0 and stopped_out < 0.5:
            close = bars[n_bars - 1, COL_CLOSE]
            fill = apply_spread_device(close, -side,
                bars[n_bars - 1, 6] if spread_mode < -0.5 else spread_mode, point)
            fill += -side * slip_pts * point
            pnl = fx_pnl_device(side, open_price, fill, open_lots, contract) - open_commission + accrued_swap
            balance += pnl
            if n_trades < max_trades:
                n_trades = record_trade_device(
                    out_trades, combo, n_trades,
                    open_time, bars[n_bars - 1, COL_TIME], side,
                    open_price, fill, open_lots, pnl, open_commission, accrued_swap,
                    open_bar, n_bars - 1, REASON_SIGNAL,
                )
            else:
                overflow += 1
            if pnl > 0.0: win += 1; gross_profit += pnl
            elif pnl < 0.0: loss += 1; gross_loss += -pnl
            total_commission += open_commission; total_swap += accrued_swap

        out_metrics[combo, M_FINAL_EQUITY] = balance
        out_metrics[combo, M_PEAK_EQUITY] = peak_equity
        out_metrics[combo, M_MAX_DRAWDOWN] = max_dd
        out_metrics[combo, M_MAX_DRAWDOWN_PCT] = max_dd_pct
        out_metrics[combo, M_TOTAL_TRADES] = n_trades + overflow
        out_metrics[combo, M_WINNING_TRADES] = win
        out_metrics[combo, M_LOSING_TRADES] = loss
        out_metrics[combo, M_GROSS_PROFIT] = gross_profit
        out_metrics[combo, M_GROSS_LOSS] = gross_loss
        out_metrics[combo, M_LARGEST_WIN] = largest_win
        out_metrics[combo, M_LARGEST_LOSS] = largest_loss
        out_metrics[combo, M_TOTAL_COMMISSION] = total_commission
        out_metrics[combo, M_TOTAL_SWAP] = total_swap
        sharpe = 0.0
        if n_returns > 1:
            mean_r = ret_sum / n_returns
            var_r = (ret_sumsq - n_returns * mean_r * mean_r) / (n_returns - 1)
            if var_r > 0.0:
                sharpe = mean_r / math.sqrt(var_r) * math.sqrt(24.0 * 252.0)
        out_metrics[combo, M_SHARPE] = sharpe
        sortino = 0.0
        if n_neg > 1 and n_returns > 0:
            mean_r = ret_sum / n_returns
            mean_neg = neg_sum / n_neg
            var_neg = (neg_sumsq - n_neg * mean_neg * mean_neg) / (n_neg - 1)
            if var_neg > 0.0:
                sortino = mean_r / math.sqrt(var_neg) * math.sqrt(24.0 * 252.0)
        out_metrics[combo, M_SORTINO] = sortino
        pf = 0.0
        if gross_loss > 0.0:
            pf = gross_profit / gross_loss
        elif gross_profit > 0.0:
            pf = 1e30
        out_metrics[combo, M_PROFIT_FACTOR] = pf
        cal = 0.0
        if max_dd_pct > 0.0 and starting_balance > 0.0 and n_returns > 0:
            years = n_returns / (24.0 * 252.0)
            ratio = balance / starting_balance
            if ratio > 0.0 and years > 0.0:
                ann = math.pow(ratio, 1.0 / years) - 1.0
                cal = ann / max_dd_pct
        out_metrics[combo, M_CALMAR] = cal
        out_metrics[combo, M_STOPPED_OUT] = stopped_out
        out_metrics[combo, M_BARS_PROCESSED] = n_returns
        out_metrics[combo, M_TRADES_OVERFLOW] = overflow

    return donchian_kernel


class DonchianBreakoutStrategy(Strategy):
    name = "donchian_breakout"
    param_names = _PARAM_NAMES
    default_params = {
        "channel_period": 20,
        "exit_period": 10,
        "atr_period": 14,
        "stop_atr_mult": 2.0,
    }

    def build_kernel(self):
        return _build_kernel()

    def run_cpu(
        self,
        bars: np.ndarray,
        params: np.ndarray,
        exec_cfg: np.ndarray,
        *,
        max_trades: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_combos = params.shape[0]
        out_metrics = np.zeros((n_combos, METRICS_SIZE), dtype=np.float64)
        out_trades = empty_trade_buffer(n_combos, max_trades)
        for c in range(n_combos):
            mrow, trades = _run_one_combo_cpu(
                bars,
                int(params[c, 0]),
                int(params[c, 1]),
                int(params[c, 2]),
                float(params[c, 3]),
                exec_cfg,
                max_trades,
            )
            out_metrics[c] = mrow
            out_trades[c] = trades
        return out_metrics, out_trades


register_strategy(DonchianBreakoutStrategy())

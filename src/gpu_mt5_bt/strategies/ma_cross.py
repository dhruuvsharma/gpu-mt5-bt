"""Moving-average crossover with optional ATR trailing stop.

Signal: go long when the fast SMA crosses **above** the slow SMA, go short
when it crosses below. Position is reversed on the opposite cross. An ATR
trailing stop closes the trade early if drawdown from peak reaches
``trailing_stop_atr * ATR(14)``.

Parameters (in order, indexed by the kernel):

    0: fast_period         (int)
    1: slow_period         (int)
    2: trailing_stop_atr   (float; 0 disables trailing stop)
"""

from __future__ import annotations

import math

import numpy as np

from gpu_mt5_bt.data.schema import (
    COL_CLOSE,
    COL_HIGH,
    COL_LOW,
    COL_TIME,
)
from gpu_mt5_bt.execution.costs import (
    EXEC_COMMISSION_PER_LOT,
    EXEC_CONTRACT_SIZE,
    EXEC_POINT_SIZE,
    EXEC_SLIPPAGE_MODEL,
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
from gpu_mt5_bt.kernels.indicators import atr_cpu, sma_cpu
from gpu_mt5_bt.kernels.metrics import (
    M_BARS_PROCESSED,
    M_CALMAR,
    M_FINAL_EQUITY,
    M_GROSS_LOSS,
    M_GROSS_PROFIT,
    M_LARGEST_LOSS,
    M_LARGEST_WIN,
    M_LOSING_TRADES,
    M_MAX_DRAWDOWN,
    M_MAX_DRAWDOWN_PCT,
    M_PEAK_EQUITY,
    M_PROFIT_FACTOR,
    M_SHARPE,
    M_SORTINO,
    M_STOPPED_OUT,
    M_TOTAL_COMMISSION,
    M_TOTAL_SWAP,
    M_TOTAL_TRADES,
    M_TRADES_OVERFLOW,
    M_WINNING_TRADES,
    METRICS_SIZE,
)
from gpu_mt5_bt.kernels.runtime import (
    REASON_SIGNAL,
    REASON_STOP_OUT,
    REASON_TRAIL,
    T_CLOSE_BAR,
    T_CLOSE_PRICE,
    T_CLOSE_TIME,
    T_COMMISSION,
    T_LOTS,
    T_OPEN_BAR,
    T_OPEN_PRICE,
    T_OPEN_TIME,
    T_PROFIT,
    T_REASON,
    T_SIDE,
    T_SWAP,
    TRADE_FIELDS,
    empty_trade_buffer,
)
from gpu_mt5_bt.strategies.base import Strategy, register_strategy

try:
    from numba import cuda
    from numba.cuda.random import create_xoroshiro128p_states

    _HAVE_CUDA = True
except Exception:  # pragma: no cover
    cuda = None  # type: ignore[assignment]
    create_xoroshiro128p_states = None  # type: ignore[assignment]
    _HAVE_CUDA = False


_PARAM_NAMES = ("fast_period", "slow_period", "trailing_stop_atr")
_ATR_PERIOD = 14


def _run_one_combo_cpu(
    bars: np.ndarray,
    fast_period: int,
    slow_period: int,
    trailing_atr_mult: float,
    exec_cfg: np.ndarray,
    max_trades: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Run a single backtest on the CPU. Returns (metrics_row, trades, n_trades).

    This is the ground-truth implementation that the GPU kernel must match.
    """
    n = bars.shape[0]
    fast_arr = sma_cpu(bars[:, COL_CLOSE], fast_period)
    slow_arr = sma_cpu(bars[:, COL_CLOSE], slow_period)
    atr_arr = atr_cpu(bars[:, COL_HIGH], bars[:, COL_LOW], bars[:, COL_CLOSE], _ATR_PERIOD)

    point = exec_cfg[EXEC_POINT_SIZE]
    contract = exec_cfg[EXEC_CONTRACT_SIZE]
    commission_pl = exec_cfg[EXEC_COMMISSION_PER_LOT]
    slip_pts = exec_cfg[EXEC_SLIPPAGE_POINTS]
    spread_mode = exec_cfg[EXEC_SPREAD_MODE]
    stop_out_pct = exec_cfg[EXEC_STOP_OUT_PCT]
    starting_balance = exec_cfg[EXEC_STARTING_BALANCE]

    balance = starting_balance
    equity = balance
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
    peak_excursion_for_trail = 0.0
    consecutive_losses = 0
    bars_returns: list[float] = []
    trade_pnls: list[float] = []
    trades = np.full((max_trades, TRADE_FIELDS), np.nan, dtype=np.float64)
    n_trades = 0
    overflow = 0
    stopped_out = 0.0
    last_equity = balance
    largest_win = 0.0
    largest_loss = 0.0
    total_commission = 0.0
    total_swap = 0.0
    gross_profit = 0.0
    gross_loss = 0.0

    start = max(slow_period, _ATR_PERIOD + 1, 1)

    for i in range(start, n):
        close = bars[i, COL_CLOSE]
        # Per-bar swap accrual on any open position.
        if side != 0 and i > 0:
            sw = swap_for_bar_cpu(
                side, open_lots, bars[i, COL_TIME], bars[i - 1, COL_TIME], exec_cfg
            )
            accrued_swap += sw

        # Mark-to-market equity.
        unreal = (
            fx_pnl_cpu(side, open_price, close, open_lots, contract)
            if side != 0 else 0.0
        )
        equity = balance + unreal + accrued_swap

        # Stop-out check.
        if equity <= starting_balance * stop_out_pct and side != 0:
            close_spread_adj = apply_spread_cpu(
                close, -side, _spread_pts(spread_mode, bars[i, 6]), point
            )
            close_spread_adj += -side * slip_pts * point
            pnl = fx_pnl_cpu(side, open_price, close_spread_adj, open_lots, contract)
            comm = open_commission
            net = pnl - comm + accrued_swap
            balance += net
            equity = balance
            _record_trade(
                trades, n_trades, open_time, bars[i, COL_TIME], side,
                open_price, close_spread_adj, open_lots, net, comm, accrued_swap,
                open_bar, i, REASON_STOP_OUT,
            )
            if n_trades < max_trades:
                n_trades += 1
            else:
                overflow += 1
            trade_pnls.append(net)
            _update_trade_stats(net, locals())
            stopped_out = 1.0
            side = 0
            open_lots = 0.0
            accrued_swap = 0.0
            consecutive_losses = consecutive_losses + 1 if net < 0 else 0
            # After stop-out, do not trade further.
            for j in range(i + 1, n):
                bars_returns.append(0.0)
            break

        # Trailing stop.
        if side != 0 and trailing_atr_mult > 0.0:
            if math.isfinite(atr_arr[i]):
                threshold = trailing_atr_mult * atr_arr[i]
                if side > 0:
                    if close > peak_excursion_for_trail:
                        peak_excursion_for_trail = close
                    if peak_excursion_for_trail - close > threshold:
                        equity, balance, accrued_swap, n_trades, overflow, gp, gl, lw, ll, tc, ts = _close_position(
                            trades, n_trades, max_trades, side, open_price, close,
                            open_lots, open_time, open_bar, i, exec_cfg,
                            spread_mode, bars, accrued_swap, open_commission,
                            balance, REASON_TRAIL, trade_pnls, gross_profit, gross_loss,
                            largest_win, largest_loss, total_commission, total_swap,
                        )
                        gross_profit, gross_loss, largest_win, largest_loss = gp, gl, lw, ll
                        total_commission, total_swap = tc, ts
                        consecutive_losses = consecutive_losses + 1 if trade_pnls[-1] < 0 else 0
                        side = 0
                        open_lots = 0.0
                        accrued_swap = 0.0
                else:
                    if close < peak_excursion_for_trail or peak_excursion_for_trail == 0.0:
                        peak_excursion_for_trail = close
                    if close - peak_excursion_for_trail > threshold:
                        equity, balance, accrued_swap, n_trades, overflow, gp, gl, lw, ll, tc, ts = _close_position(
                            trades, n_trades, max_trades, side, open_price, close,
                            open_lots, open_time, open_bar, i, exec_cfg,
                            spread_mode, bars, accrued_swap, open_commission,
                            balance, REASON_TRAIL, trade_pnls, gross_profit, gross_loss,
                            largest_win, largest_loss, total_commission, total_swap,
                        )
                        gross_profit, gross_loss, largest_win, largest_loss = gp, gl, lw, ll
                        total_commission, total_swap = tc, ts
                        consecutive_losses = consecutive_losses + 1 if trade_pnls[-1] < 0 else 0
                        side = 0
                        open_lots = 0.0
                        accrued_swap = 0.0

        # Crossover signal.
        if i >= slow_period:
            f0, s0 = fast_arr[i], slow_arr[i]
            f1, s1 = fast_arr[i - 1], slow_arr[i - 1]
            if math.isfinite(f0) and math.isfinite(s0) and math.isfinite(f1) and math.isfinite(s1):
                desired = 0
                if f1 <= s1 and f0 > s0:
                    desired = +1
                elif f1 >= s1 and f0 < s0:
                    desired = -1

                if desired != 0 and desired != side:
                    # Close any existing position first.
                    if side != 0:
                        equity, balance, accrued_swap, n_trades, overflow, gp, gl, lw, ll, tc, ts = _close_position(
                            trades, n_trades, max_trades, side, open_price, close,
                            open_lots, open_time, open_bar, i, exec_cfg,
                            spread_mode, bars, accrued_swap, open_commission,
                            balance, REASON_SIGNAL, trade_pnls, gross_profit, gross_loss,
                            largest_win, largest_loss, total_commission, total_swap,
                        )
                        gross_profit, gross_loss, largest_win, largest_loss = gp, gl, lw, ll
                        total_commission, total_swap = tc, ts
                        consecutive_losses = consecutive_losses + 1 if trade_pnls[-1] < 0 else 0
                        side = 0
                        open_lots = 0.0
                        accrued_swap = 0.0
                    # Open the new one.
                    side = desired
                    open_bar = i
                    open_time = bars[i, COL_TIME]
                    fill_price = apply_spread_cpu(
                        close, side, _spread_pts(spread_mode, bars[i, 6]), point
                    )
                    fill_price += side * slip_pts * point
                    open_price = fill_price
                    open_lots = lot_for_combo_cpu(
                        balance, exec_cfg,
                        consecutive_losses=consecutive_losses,
                        risk_distance=(trailing_atr_mult * atr_arr[i] if trailing_atr_mult > 0 and math.isfinite(atr_arr[i]) else 0.0),
                    )
                    open_commission = commission_cpu(open_lots, commission_pl)
                    peak_excursion_for_trail = close

        # Sample equity for return series.
        if last_equity > 0:
            r = (equity - last_equity) / last_equity
            bars_returns.append(r)
        else:
            bars_returns.append(0.0)
        last_equity = equity

        if equity > peak_equity:
            peak_equity = equity
        dd = peak_equity - equity
        if dd > max_dd:
            max_dd = dd
        if peak_equity > 0:
            dd_pct = dd / peak_equity
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct

    # Close any open position at end-of-data.
    if side != 0 and stopped_out == 0.0:
        last_close = bars[n - 1, COL_CLOSE]
        equity, balance, accrued_swap, n_trades, overflow, gp, gl, lw, ll, tc, ts = _close_position(
            trades, n_trades, max_trades, side, open_price, last_close,
            open_lots, open_time, open_bar, n - 1, exec_cfg,
            spread_mode, bars, accrued_swap, open_commission,
            balance, REASON_SIGNAL, trade_pnls, gross_profit, gross_loss,
            largest_win, largest_loss, total_commission, total_swap,
        )
        gross_profit, gross_loss, largest_win, largest_loss = gp, gl, lw, ll
        total_commission, total_swap = tc, ts

    # Finalise metrics.
    metrics = np.zeros(METRICS_SIZE, dtype=np.float64)
    metrics[M_FINAL_EQUITY] = balance
    metrics[M_PEAK_EQUITY] = peak_equity
    metrics[M_MAX_DRAWDOWN] = max_dd
    metrics[M_MAX_DRAWDOWN_PCT] = max_dd_pct
    metrics[M_TOTAL_TRADES] = n_trades + overflow
    win = sum(1 for p in trade_pnls if p > 0)
    loss = sum(1 for p in trade_pnls if p < 0)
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
        std = float(rets.std(ddof=1)) if rets.size > 1 else 0.0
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
        years = (n - start) / (24 * 252)
        if years > 0:
            ret = balance / starting_balance
            ann = ret ** (1.0 / years) - 1.0 if ret > 0 else -1.0
            metrics[M_CALMAR] = ann / max_dd_pct
    metrics[M_STOPPED_OUT] = stopped_out
    metrics[M_BARS_PROCESSED] = n - start
    metrics[M_TRADES_OVERFLOW] = overflow
    return metrics, trades, n_trades


def _spread_pts(spread_mode: float, bar_spread: float) -> float:
    return bar_spread if spread_mode < -0.5 else spread_mode


def _record_trade(
    trades, slot, ot, ct, side, op, cp, lots, pnl, comm, swap, ob, cb, reason
) -> None:
    if slot >= trades.shape[0]:
        return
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


def _update_trade_stats(net: float, scope: dict) -> None:
    """Helper to keep _close_position parameter list short. Modifies caller scope."""
    # Unused in current design — _close_position now returns updated values.
    return


def _close_position(
    trades, n_trades, max_trades, side, open_price, raw_close,
    open_lots, open_time, open_bar, close_bar, exec_cfg,
    spread_mode, bars, accrued_swap, open_commission,
    balance, reason, trade_pnls, gross_profit, gross_loss,
    largest_win, largest_loss, total_commission, total_swap,
):
    point = exec_cfg[EXEC_POINT_SIZE]
    contract = exec_cfg[EXEC_CONTRACT_SIZE]
    slip_pts = exec_cfg[EXEC_SLIPPAGE_POINTS]
    fill_price = apply_spread_cpu(raw_close, -side, _spread_pts(spread_mode, bars[close_bar, 6]), point)
    fill_price += -side * slip_pts * point
    pnl = fx_pnl_cpu(side, open_price, fill_price, open_lots, contract)
    net = pnl - open_commission + accrued_swap
    balance_new = balance + net
    overflow_inc = 0
    if n_trades < max_trades:
        _record_trade(
            trades, n_trades, open_time, bars[close_bar, COL_TIME], side,
            open_price, fill_price, open_lots, net, open_commission, accrued_swap,
            open_bar, close_bar, reason,
        )
        n_trades_new = n_trades + 1
    else:
        n_trades_new = n_trades
        overflow_inc = 1
    trade_pnls.append(net)
    if net > 0:
        gross_profit += net
        if net > largest_win:
            largest_win = net
    elif net < 0:
        gross_loss += -net
        if -net > largest_loss:
            largest_loss = -net
    total_commission += open_commission
    total_swap += accrued_swap
    return (
        balance_new,  # equity placeholder (caller will recompute)
        balance_new,
        0.0,  # accrued_swap reset
        n_trades_new,
        overflow_inc,
        gross_profit,
        gross_loss,
        largest_win,
        largest_loss,
        total_commission,
        total_swap,
    )


# ---------------------------------------------------------------------------
# GPU kernel
# ---------------------------------------------------------------------------


def _build_kernel():  # pragma: no cover - GPU-only branch
    if not _HAVE_CUDA:
        raise RuntimeError("Numba CUDA is not available on this system")

    from gpu_mt5_bt.execution.costs import (
        apply_spread_device,
        commission_device,
        fx_pnl_device,
        lot_for_combo_device,
        swap_for_bar_device,
    )
    from gpu_mt5_bt.kernels.indicators import atr_at_device, sma_at_device
    from gpu_mt5_bt.kernels.runtime import record_trade_device

    @cuda.jit
    def ma_cross_kernel(bars, params, exec_cfg, out_metrics, out_trades, n_bars):
        combo = cuda.grid(1)
        if combo >= params.shape[0]:
            return
        fast = int(params[combo, 0])
        slow = int(params[combo, 1])
        trail_mult = params[combo, 2]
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
        max_dd = 0.0
        max_dd_pct = 0.0
        side = 0
        open_price = 0.0
        open_time = 0.0
        open_bar = 0
        open_lots = 0.0
        open_commission = 0.0
        accrued_swap = 0.0
        peak_excursion = 0.0
        consecutive_losses = 0
        n_trades = 0
        overflow = 0
        stopped_out = 0.0
        last_equity = balance
        ret_sum = 0.0
        ret_sumsq = 0.0
        neg_sum = 0.0
        neg_sumsq = 0.0
        n_returns = 0
        n_neg = 0
        win = 0
        loss = 0
        gross_profit = 0.0
        gross_loss = 0.0
        largest_win = 0.0
        largest_loss = 0.0
        total_commission = 0.0
        total_swap = 0.0

        atr_period = 14
        start = slow if slow > atr_period + 1 else atr_period + 1
        if start < 1:
            start = 1

        i = start
        while i < n_bars:
            close = bars[i, COL_CLOSE]
            # Per-bar swap.
            if side != 0 and i > 0:
                accrued_swap += swap_for_bar_device(
                    side, open_lots, bars[i, COL_TIME], bars[i - 1, COL_TIME], exec_cfg
                )

            unreal = 0.0
            if side != 0:
                unreal = fx_pnl_device(side, open_price, close, open_lots, contract)
            equity = balance + unreal + accrued_swap

            # Stop-out.
            if side != 0 and equity <= starting_balance * stop_out_pct:
                fill = apply_spread_device(
                    close, -side,
                    bars[i, 6] if spread_mode < -0.5 else spread_mode,
                    point,
                )
                fill += -side * slip_pts * point
                pnl = fx_pnl_device(side, open_price, fill, open_lots, contract)
                net = pnl - open_commission + accrued_swap
                balance += net
                if n_trades < max_trades:
                    n_trades = record_trade_device(
                        out_trades, combo, n_trades,
                        open_time, bars[i, COL_TIME], side,
                        open_price, fill, open_lots, net, open_commission, accrued_swap,
                        open_bar, i, REASON_STOP_OUT,
                    )
                else:
                    overflow += 1
                if net > 0.0:
                    win += 1
                    gross_profit += net
                    if net > largest_win:
                        largest_win = net
                    consecutive_losses = 0
                elif net < 0.0:
                    loss += 1
                    gross_loss += -net
                    if -net > largest_loss:
                        largest_loss = -net
                    consecutive_losses += 1
                total_commission += open_commission
                total_swap += accrued_swap
                stopped_out = 1.0
                side = 0
                open_lots = 0.0
                accrued_swap = 0.0
                # Skip remaining bars.
                break

            # Trailing stop.
            if side != 0 and trail_mult > 0.0:
                atr_v = atr_at_device(bars, i, atr_period, COL_HIGH, COL_LOW, COL_CLOSE)
                if atr_v == atr_v:  # not nan
                    threshold = trail_mult * atr_v
                    triggered = False
                    if side > 0:
                        if close > peak_excursion:
                            peak_excursion = close
                        if peak_excursion - close > threshold:
                            triggered = True
                    else:
                        if peak_excursion == 0.0 or close < peak_excursion:
                            peak_excursion = close
                        if close - peak_excursion > threshold:
                            triggered = True
                    if triggered:
                        fill = apply_spread_device(
                            close, -side,
                            bars[i, 6] if spread_mode < -0.5 else spread_mode,
                            point,
                        )
                        fill += -side * slip_pts * point
                        pnl = fx_pnl_device(side, open_price, fill, open_lots, contract)
                        net = pnl - open_commission + accrued_swap
                        balance += net
                        if n_trades < max_trades:
                            n_trades = record_trade_device(
                                out_trades, combo, n_trades,
                                open_time, bars[i, COL_TIME], side,
                                open_price, fill, open_lots, net, open_commission, accrued_swap,
                                open_bar, i, REASON_TRAIL,
                            )
                        else:
                            overflow += 1
                        if net > 0.0:
                            win += 1
                            gross_profit += net
                            if net > largest_win:
                                largest_win = net
                            consecutive_losses = 0
                        elif net < 0.0:
                            loss += 1
                            gross_loss += -net
                            if -net > largest_loss:
                                largest_loss = -net
                            consecutive_losses += 1
                        total_commission += open_commission
                        total_swap += accrued_swap
                        side = 0
                        open_lots = 0.0
                        accrued_swap = 0.0

            # Crossover.
            if i >= slow:
                f0 = sma_at_device(bars, i, fast, COL_CLOSE)
                s0 = sma_at_device(bars, i, slow, COL_CLOSE)
                f1 = sma_at_device(bars, i - 1, fast, COL_CLOSE)
                s1 = sma_at_device(bars, i - 1, slow, COL_CLOSE)
                if (f0 == f0) and (s0 == s0) and (f1 == f1) and (s1 == s1):
                    desired = 0
                    if f1 <= s1 and f0 > s0:
                        desired = 1
                    elif f1 >= s1 and f0 < s0:
                        desired = -1
                    if desired != 0 and desired != side:
                        # Close existing.
                        if side != 0:
                            fill = apply_spread_device(
                                close, -side,
                                bars[i, 6] if spread_mode < -0.5 else spread_mode,
                                point,
                            )
                            fill += -side * slip_pts * point
                            pnl = fx_pnl_device(side, open_price, fill, open_lots, contract)
                            net = pnl - open_commission + accrued_swap
                            balance += net
                            if n_trades < max_trades:
                                n_trades = record_trade_device(
                                    out_trades, combo, n_trades,
                                    open_time, bars[i, COL_TIME], side,
                                    open_price, fill, open_lots, net, open_commission, accrued_swap,
                                    open_bar, i, REASON_SIGNAL,
                                )
                            else:
                                overflow += 1
                            if net > 0.0:
                                win += 1
                                gross_profit += net
                                if net > largest_win:
                                    largest_win = net
                                consecutive_losses = 0
                            elif net < 0.0:
                                loss += 1
                                gross_loss += -net
                                if -net > largest_loss:
                                    largest_loss = -net
                                consecutive_losses += 1
                            total_commission += open_commission
                            total_swap += accrued_swap
                            side = 0
                            open_lots = 0.0
                            accrued_swap = 0.0
                        # Open new.
                        side = desired
                        open_bar = i
                        open_time = bars[i, COL_TIME]
                        fill = apply_spread_device(
                            close, side,
                            bars[i, 6] if spread_mode < -0.5 else spread_mode,
                            point,
                        )
                        fill += side * slip_pts * point
                        open_price = fill
                        rd = 0.0
                        if trail_mult > 0.0:
                            atr_v2 = atr_at_device(bars, i, atr_period, COL_HIGH, COL_LOW, COL_CLOSE)
                            if atr_v2 == atr_v2:
                                rd = trail_mult * atr_v2
                        open_lots = lot_for_combo_device(balance, exec_cfg, consecutive_losses, rd)
                        open_commission = commission_device(open_lots, commission_pl)
                        peak_excursion = close

            # Update equity and DD.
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

        # Close at end-of-data.
        if side != 0 and stopped_out < 0.5:
            close = bars[n_bars - 1, COL_CLOSE]
            fill = apply_spread_device(
                close, -side,
                bars[n_bars - 1, 6] if spread_mode < -0.5 else spread_mode,
                point,
            )
            fill += -side * slip_pts * point
            pnl = fx_pnl_device(side, open_price, fill, open_lots, contract)
            net = pnl - open_commission + accrued_swap
            balance += net
            if n_trades < max_trades:
                n_trades = record_trade_device(
                    out_trades, combo, n_trades,
                    open_time, bars[n_bars - 1, COL_TIME], side,
                    open_price, fill, open_lots, net, open_commission, accrued_swap,
                    open_bar, n_bars - 1, REASON_SIGNAL,
                )
            else:
                overflow += 1
            if net > 0.0:
                win += 1
                gross_profit += net
                if net > largest_win:
                    largest_win = net
            elif net < 0.0:
                loss += 1
                gross_loss += -net
                if -net > largest_loss:
                    largest_loss = -net
            total_commission += open_commission
            total_swap += accrued_swap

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
                std_r = math.sqrt(var_r)
                sharpe = mean_r / std_r * math.sqrt(24.0 * 252.0)
        out_metrics[combo, M_SHARPE] = sharpe
        sortino = 0.0
        if n_neg > 1 and n_returns > 0:
            mean_r = ret_sum / n_returns
            mean_neg = neg_sum / n_neg
            var_neg = (neg_sumsq - n_neg * mean_neg * mean_neg) / (n_neg - 1)
            if var_neg > 0.0:
                std_neg = math.sqrt(var_neg)
                sortino = mean_r / std_neg * math.sqrt(24.0 * 252.0)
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

    return ma_cross_kernel


# ---------------------------------------------------------------------------
# Strategy class
# ---------------------------------------------------------------------------


class MaCrossStrategy(Strategy):
    name = "ma_cross"
    param_names = _PARAM_NAMES
    default_params = {"fast_period": 10, "slow_period": 30, "trailing_stop_atr": 0.0}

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
            mrow, trades, _ = _run_one_combo_cpu(
                bars,
                int(params[c, 0]),
                int(params[c, 1]),
                float(params[c, 2]),
                exec_cfg,
                max_trades,
            )
            out_metrics[c] = mrow
            out_trades[c] = trades
        return out_metrics, out_trades


register_strategy(MaCrossStrategy())

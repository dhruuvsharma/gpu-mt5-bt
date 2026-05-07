"""Execution-cost CPU references."""

from __future__ import annotations

import math

import numpy as np
import pytest

from gpu_mt5_bt.config import ExecutionConfig, PositionSizingConfig
from gpu_mt5_bt.execution.costs import (
    EXEC_POS_LOT,
    apply_spread_cpu,
    commission_cpu,
    fx_pnl_cpu,
    is_swap_day_cpu,
    lot_for_combo_cpu,
    pack_exec_cfg,
    swap_for_bar_cpu,
)
from gpu_mt5_bt.execution.slippage import slippage_cpu


def test_apply_spread_buy_pays_more() -> None:
    p = apply_spread_cpu(1.10000, side=+1, spread_points=2, point_size=0.0001)
    assert math.isclose(p, 1.10020, rel_tol=1e-9)


def test_apply_spread_sell_receives_less() -> None:
    p = apply_spread_cpu(1.10000, side=-1, spread_points=2, point_size=0.0001)
    assert math.isclose(p, 1.09980, rel_tol=1e-9)


def test_commission_proportional_to_lots() -> None:
    assert commission_cpu(0.1, 7.0) == pytest.approx(0.7)
    assert commission_cpu(2.0, 7.0) == pytest.approx(14.0)


def test_pack_exec_cfg_roundtrip() -> None:
    ex = ExecutionConfig(starting_balance=20_000, commission_per_lot=4.5)
    sz = PositionSizingConfig(mode="fixed_lot", lot=0.25)
    arr = pack_exec_cfg(ex, sz, max_trades=512, seed=42)
    assert arr[0] == 20_000.0
    assert arr[2] == 4.5
    assert arr[EXEC_POS_LOT] == 0.25


def test_lot_for_combo_fixed() -> None:
    ex = ExecutionConfig()
    sz = PositionSizingConfig(mode="fixed_lot", lot=0.3)
    arr = pack_exec_cfg(ex, sz, max_trades=128, seed=1)
    assert lot_for_combo_cpu(10_000.0, arr) == pytest.approx(0.3)


def test_lot_for_combo_percent_risk() -> None:
    ex = ExecutionConfig(point_size=0.0001, contract_size=100_000)
    sz = PositionSizingConfig(mode="percent_risk", risk_pct=0.01, lot=0.1)
    arr = pack_exec_cfg(ex, sz, max_trades=128, seed=1)
    # risk_money = 10000*0.01 = 100; risk_distance = 0.0010 (10 pips)
    # lots = 100 / (100000 * 0.0010) = 1.0
    lots = lot_for_combo_cpu(10_000.0, arr, risk_distance=0.0010)
    assert lots == pytest.approx(1.0)


def test_lot_for_combo_martingale_doubles_after_loss() -> None:
    ex = ExecutionConfig()
    sz = PositionSizingConfig(mode="martingale", lot=0.1, martingale_multiplier=2.0)
    arr = pack_exec_cfg(ex, sz, max_trades=128, seed=1)
    assert lot_for_combo_cpu(10_000, arr, consecutive_losses=0) == pytest.approx(0.1)
    assert lot_for_combo_cpu(10_000, arr, consecutive_losses=1) == pytest.approx(0.2)
    assert lot_for_combo_cpu(10_000, arr, consecutive_losses=3) == pytest.approx(0.8)


def test_fx_pnl_long_profit() -> None:
    # Long 0.1 lot EURUSD from 1.10 to 1.11 (100 pips) → 0.1 * 100000 * 0.01 = 100
    pnl = fx_pnl_cpu(side=+1, open_price=1.10, close_price=1.11, lots=0.1, contract_size=100_000)
    assert pnl == pytest.approx(100.0)


def test_swap_only_charged_across_midnight() -> None:
    ex = ExecutionConfig(swap_long_per_lot=-2.0, triple_swap_wednesday=False)
    sz = PositionSizingConfig(lot=1.0)
    arr = pack_exec_cfg(ex, sz, max_trades=64, seed=1)
    # Same UTC day → no swap.
    sw = swap_for_bar_cpu(side=+1, lots=1.0,
                          epoch_seconds=1_700_000_000.0, prev_epoch_seconds=1_699_990_000.0,
                          cfg=arr)
    assert sw == 0.0
    # Crosses midnight → one swap charged.
    sw2 = swap_for_bar_cpu(side=+1, lots=1.0,
                           epoch_seconds=1_700_086_400.0,  # next day
                           prev_epoch_seconds=1_700_000_000.0,
                           cfg=arr)
    assert sw2 == pytest.approx(-2.0)


def test_triple_swap_on_wednesday_close() -> None:
    ex = ExecutionConfig(swap_long_per_lot=-3.0, triple_swap_wednesday=True)
    sz = PositionSizingConfig(lot=1.0)
    arr = pack_exec_cfg(ex, sz, max_trades=64, seed=1)
    # 1970-01-01 was a Thursday (weekday=3 in our 0=Sun convention). Choose a
    # day that lands on Wednesday: 1970-01-07 epoch = 6*86400 = 518400.
    weekday, crossed = is_swap_day_cpu(518_400.0, 432_000.0)
    assert weekday == 3  # Wednesday in our convention
    assert crossed
    sw = swap_for_bar_cpu(side=+1, lots=1.0,
                          epoch_seconds=518_400.0, prev_epoch_seconds=432_000.0, cfg=arr)
    assert sw == pytest.approx(-9.0)  # triple


def test_slippage_fixed_is_deterministic() -> None:
    s1 = slippage_cpu(side=+1, slippage_points=2.0, point_size=0.0001, model="fixed")
    s2 = slippage_cpu(side=+1, slippage_points=2.0, point_size=0.0001, model="fixed")
    assert s1 == s2 == pytest.approx(0.0002)


def test_slippage_normal_seeded_repeatable() -> None:
    rng = np.random.default_rng(42)
    s1 = slippage_cpu(side=+1, slippage_points=2.0, point_size=0.0001, model="normal", rng=rng)
    rng2 = np.random.default_rng(42)
    s2 = slippage_cpu(side=+1, slippage_points=2.0, point_size=0.0001, model="normal", rng=rng2)
    assert s1 == s2
    assert s1 >= 0.0

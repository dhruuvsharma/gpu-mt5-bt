"""Strategy registry + CPU/GPU agreement for ma_cross."""

from __future__ import annotations

import numpy as np
import pytest

from gpu_mt5_bt.config import ExecutionConfig, PositionSizingConfig
from gpu_mt5_bt.execution.costs import pack_exec_cfg
from gpu_mt5_bt.kernels.metrics import M_FINAL_EQUITY, M_TOTAL_TRADES
from gpu_mt5_bt.runner import gpu_available, run_shard
from gpu_mt5_bt.strategies import get_strategy, list_strategies


def test_registry_contains_ma_cross() -> None:
    assert "ma_cross" in list_strategies()


def test_get_strategy_unknown_raises() -> None:
    with pytest.raises(KeyError, match="Unknown strategy"):
        get_strategy("nonexistent")


def test_ma_cross_cpu_runs_to_completion(synth_bars) -> None:
    bars = synth_bars.to_array()
    ex = ExecutionConfig(commission_per_lot=0.0, slippage_points=0.0, spread_mode=0.0)
    sz = PositionSizingConfig(mode="fixed_lot", lot=0.1)
    cfg = pack_exec_cfg(ex, sz, max_trades=512, seed=1)
    strategy = get_strategy("ma_cross")
    params = np.array([[10, 30, 0.0]], dtype=np.float64)
    result = run_shard(strategy, bars, params, cfg, max_trades=512, device="cpu")
    assert result.metrics.shape == (1, 20)
    # We must have seen *some* trades (3000+ bar sweep with fast/slow MAs).
    assert result.metrics[0, M_TOTAL_TRADES] > 0
    assert result.metrics[0, M_FINAL_EQUITY] > 0


def test_ma_cross_metrics_change_with_params(synth_bars) -> None:
    bars = synth_bars.to_array()
    ex = ExecutionConfig(commission_per_lot=0.0, slippage_points=0.0, spread_mode=0.0)
    sz = PositionSizingConfig(mode="fixed_lot", lot=0.1)
    cfg = pack_exec_cfg(ex, sz, max_trades=512, seed=1)
    strategy = get_strategy("ma_cross")
    params = np.array(
        [
            [5, 20, 0.0],
            [10, 50, 0.0],
            [20, 100, 0.0],
        ],
        dtype=np.float64,
    )
    result = run_shard(strategy, bars, params, cfg, max_trades=512, device="cpu")
    finals = result.metrics[:, M_FINAL_EQUITY]
    # Three runs should not all be identical.
    assert len(np.unique(np.round(finals, 6))) > 1


def test_rsi_meanrev_cpu_runs(synth_bars) -> None:
    bars = synth_bars.to_array()
    ex = ExecutionConfig(commission_per_lot=0.0, slippage_points=0.0, spread_mode=0.0)
    sz = PositionSizingConfig(mode="fixed_lot", lot=0.1)
    cfg = pack_exec_cfg(ex, sz, max_trades=512, seed=1)
    strategy = get_strategy("rsi_meanrev")
    params = np.array([
        [14, 30.0, 70.0, 50.0],
        [21, 25.0, 75.0, 50.0],
    ], dtype=np.float64)
    result = run_shard(strategy, bars, params, cfg, max_trades=512, device="cpu")
    assert result.metrics.shape == (2, 20)
    assert result.metrics[0, M_FINAL_EQUITY] > 0
    # Two different parameter sets should produce different results.
    assert result.metrics[0, M_FINAL_EQUITY] != result.metrics[1, M_FINAL_EQUITY]


def test_donchian_breakout_cpu_runs(synth_bars) -> None:
    bars = synth_bars.to_array()
    ex = ExecutionConfig(commission_per_lot=0.0, slippage_points=0.0, spread_mode=0.0)
    sz = PositionSizingConfig(mode="percent_risk", risk_pct=0.01)
    cfg = pack_exec_cfg(ex, sz, max_trades=512, seed=1)
    strategy = get_strategy("donchian_breakout")
    params = np.array([
        [20, 10, 14, 2.0],
        [40, 15, 14, 3.0],
    ], dtype=np.float64)
    result = run_shard(strategy, bars, params, cfg, max_trades=512, device="cpu")
    assert result.metrics.shape == (2, 20)
    assert result.metrics[0, M_FINAL_EQUITY] > 0


@pytest.mark.gpu
def test_rsi_meanrev_gpu_matches_cpu(synth_bars) -> None:
    if not gpu_available():
        pytest.skip("CUDA unavailable")
    bars = synth_bars.to_array()
    ex = ExecutionConfig(commission_per_lot=0.0, slippage_points=0.0, spread_mode=0.0)
    sz = PositionSizingConfig(mode="fixed_lot", lot=0.1)
    cfg = pack_exec_cfg(ex, sz, max_trades=512, seed=1)
    strategy = get_strategy("rsi_meanrev")
    params = np.array([
        [14, 30.0, 70.0, 50.0],
        [21, 25.0, 75.0, 55.0],
    ], dtype=np.float64)
    cpu = run_shard(strategy, bars, params, cfg, max_trades=512, device="cpu")
    gpu = run_shard(strategy, bars, params, cfg, max_trades=512, device="gpu")
    np.testing.assert_allclose(
        gpu.metrics[:, M_FINAL_EQUITY],
        cpu.metrics[:, M_FINAL_EQUITY],
        rtol=1e-6, atol=1e-3,
    )


@pytest.mark.gpu
def test_donchian_gpu_matches_cpu(synth_bars) -> None:
    if not gpu_available():
        pytest.skip("CUDA unavailable")
    bars = synth_bars.to_array()
    ex = ExecutionConfig(commission_per_lot=0.0, slippage_points=0.0, spread_mode=0.0)
    sz = PositionSizingConfig(mode="percent_risk", risk_pct=0.01)
    cfg = pack_exec_cfg(ex, sz, max_trades=512, seed=1)
    strategy = get_strategy("donchian_breakout")
    params = np.array([
        [20, 10, 14, 2.0],
        [40, 15, 14, 3.0],
    ], dtype=np.float64)
    cpu = run_shard(strategy, bars, params, cfg, max_trades=512, device="cpu")
    gpu = run_shard(strategy, bars, params, cfg, max_trades=512, device="gpu")
    np.testing.assert_allclose(
        gpu.metrics[:, M_FINAL_EQUITY],
        cpu.metrics[:, M_FINAL_EQUITY],
        rtol=1e-6, atol=1e-3,
    )


@pytest.mark.gpu
def test_ma_cross_gpu_matches_cpu(synth_bars) -> None:
    if not gpu_available():
        pytest.skip("CUDA unavailable")
    bars = synth_bars.to_array()
    ex = ExecutionConfig(commission_per_lot=0.0, slippage_points=0.0, spread_mode=0.0)
    sz = PositionSizingConfig(mode="fixed_lot", lot=0.1)
    cfg = pack_exec_cfg(ex, sz, max_trades=512, seed=1)
    strategy = get_strategy("ma_cross")
    params = np.array(
        [
            [5, 20, 0.0],
            [10, 30, 0.0],
            [10, 30, 2.0],   # with trailing
            [20, 100, 1.5],
        ],
        dtype=np.float64,
    )
    cpu = run_shard(strategy, bars, params, cfg, max_trades=512, device="cpu")
    gpu = run_shard(strategy, bars, params, cfg, max_trades=512, device="gpu")
    np.testing.assert_allclose(
        gpu.metrics[:, M_FINAL_EQUITY],
        cpu.metrics[:, M_FINAL_EQUITY],
        rtol=1e-7,
        atol=1e-3,
    )
    np.testing.assert_allclose(
        gpu.metrics[:, M_TOTAL_TRADES],
        cpu.metrics[:, M_TOTAL_TRADES],
    )

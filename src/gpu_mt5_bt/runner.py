"""Run one shard of parameter combinations on a single device.

This is the lowest-level driver: given a strategy, a bar array, an exec
config and a 2D ``(n_combos, n_params)`` parameter matrix, return the
per-combo metrics and trades. The same function is used by the CPU fallback
path and (after copying inputs to device memory) by the Ray GPU worker.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gpu_mt5_bt.config import BacktestConfig
from gpu_mt5_bt.execution.costs import pack_exec_cfg
from gpu_mt5_bt.kernels.metrics import METRICS_SIZE
from gpu_mt5_bt.kernels.runtime import TRADE_FIELDS, empty_trade_buffer
from gpu_mt5_bt.strategies.base import Strategy

try:
    from numba import cuda

    _HAVE_CUDA = True
except Exception:  # pragma: no cover
    cuda = None  # type: ignore[assignment]
    _HAVE_CUDA = False


@dataclass
class ShardResult:
    metrics: np.ndarray  # (n_combos, METRICS_SIZE)
    trades: np.ndarray   # (n_combos, max_trades, TRADE_FIELDS)


def gpu_available() -> bool:
    if not _HAVE_CUDA:
        return False
    try:
        return bool(cuda.is_available())
    except Exception:  # pragma: no cover
        return False


def run_shard(
    strategy: Strategy,
    bars: np.ndarray,
    params: np.ndarray,
    exec_cfg: np.ndarray,
    *,
    max_trades: int,
    device: str | None = None,
) -> ShardResult:
    """Run ``params.shape[0]`` backtests in parallel.

    ``device`` is one of ``"gpu"``, ``"cpu"``, or ``None`` (auto). If GPU is
    requested but unavailable, falls back to CPU with a warning-level log.
    """
    if device == "gpu" and not gpu_available():
        raise RuntimeError("GPU requested but no CUDA device is available")

    use_gpu = device == "gpu" or (device is None and gpu_available())
    n_combos = params.shape[0]
    if n_combos == 0:
        return ShardResult(
            metrics=np.zeros((0, METRICS_SIZE), dtype=np.float64),
            trades=np.zeros((0, max_trades, TRADE_FIELDS), dtype=np.float64),
        )

    if not use_gpu:
        metrics, trades = strategy.run_cpu(bars, params, exec_cfg, max_trades=max_trades)
        return ShardResult(metrics=metrics, trades=trades)

    # GPU path.  # pragma: no cover - GPU-only branch
    kernel = strategy.build_kernel()
    out_metrics = np.zeros((n_combos, METRICS_SIZE), dtype=np.float64)
    out_trades = empty_trade_buffer(n_combos, max_trades)

    d_bars = cuda.to_device(np.ascontiguousarray(bars, dtype=np.float64))
    d_params = cuda.to_device(np.ascontiguousarray(params, dtype=np.float64))
    d_exec = cuda.to_device(np.ascontiguousarray(exec_cfg, dtype=np.float64))
    d_metrics = cuda.to_device(out_metrics)
    d_trades = cuda.to_device(out_trades)

    threads_per_block = 128
    blocks = (n_combos + threads_per_block - 1) // threads_per_block
    kernel[blocks, threads_per_block](
        d_bars, d_params, d_exec, d_metrics, d_trades, np.int64(bars.shape[0])
    )
    cuda.synchronize()
    out_metrics = d_metrics.copy_to_host()
    out_trades = d_trades.copy_to_host()
    return ShardResult(metrics=out_metrics, trades=out_trades)


def build_param_matrix(config: BacktestConfig) -> tuple[list[str], np.ndarray]:
    """Return ordered param names and the full (n_combos, n_params) grid."""
    names, combos = config.param_grid()
    if not combos:
        return names, np.zeros((0, len(names)), dtype=np.float64)
    return names, np.asarray(combos, dtype=np.float64)


def build_exec_cfg(config: BacktestConfig) -> np.ndarray:
    return pack_exec_cfg(
        config.execution,
        config.position_sizing,
        max_trades=config.output.max_trades_per_combo,
        seed=config.seed,
    )


__all__ = [
    "ShardResult",
    "gpu_available",
    "run_shard",
    "build_param_matrix",
    "build_exec_cfg",
]

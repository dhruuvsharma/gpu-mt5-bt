"""Ray actor that runs one shard on one GPU.

The actor caches the bar array, exec config, and compiled kernel between
shards so subsequent shards on the same actor avoid re-uploading. Bars and
exec config are passed once at construction time via Ray's object store.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import ray

    _HAVE_RAY = True
except Exception:  # pragma: no cover
    ray = None  # type: ignore[assignment]
    _HAVE_RAY = False

from gpu_mt5_bt.runner import ShardResult, run_shard
from gpu_mt5_bt.strategies.base import get_strategy


class _BaseShardWorker:
    """Plain-Python implementation; the Ray actor below subclasses this."""

    def __init__(
        self,
        strategy_name: str,
        bars: np.ndarray,
        exec_cfg: np.ndarray,
        max_trades: int,
        device: str | None = None,
    ) -> None:
        self.strategy = get_strategy(strategy_name)
        self.bars = np.ascontiguousarray(bars, dtype=np.float64)
        self.exec_cfg = np.ascontiguousarray(exec_cfg, dtype=np.float64)
        self.max_trades = max_trades
        self.device = device

    def run(self, params: np.ndarray) -> ShardResult:
        return run_shard(
            self.strategy,
            self.bars,
            np.asarray(params, dtype=np.float64),
            self.exec_cfg,
            max_trades=self.max_trades,
            device=self.device,
        )

    def info(self) -> dict[str, Any]:
        from gpu_mt5_bt.runner import gpu_available

        return {"gpu_available": gpu_available(), "n_bars": int(self.bars.shape[0])}


def make_worker_class(num_gpus: float, num_cpus: float):  # pragma: no cover - relies on Ray
    """Return a Ray remote actor class with the given resource requests.

    We build it on demand so tests can construct workers without Ray.
    """
    if not _HAVE_RAY:
        raise RuntimeError("Ray is not installed")

    @ray.remote(num_gpus=num_gpus, num_cpus=num_cpus)
    class ShardWorker(_BaseShardWorker):
        pass

    return ShardWorker


__all__ = ["_BaseShardWorker", "make_worker_class"]

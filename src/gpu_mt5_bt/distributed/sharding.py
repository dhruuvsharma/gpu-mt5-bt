"""Parameter-grid sharding strategies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class Shard:
    """One parameter-grid chunk dispatched to a single worker."""

    shard_id: int
    start: int   # inclusive index into the full param matrix
    stop: int    # exclusive
    params: np.ndarray  # (stop-start, n_params) float64


def split_params(params: np.ndarray, chunk_size: int) -> list[Shard]:
    """Split ``params`` into shards of at most ``chunk_size`` rows each."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    n = params.shape[0]
    out: list[Shard] = []
    for i, start in enumerate(range(0, n, chunk_size)):
        stop = min(start + chunk_size, n)
        out.append(
            Shard(
                shard_id=i,
                start=start,
                stop=stop,
                params=np.ascontiguousarray(params[start:stop]),
            )
        )
    return out


def remaining_shards(all_shards: list[Shard], completed_ids: set[int]) -> list[Shard]:
    """Return only shards whose id is not in ``completed_ids``."""
    return [s for s in all_shards if s.shard_id not in completed_ids]


def iter_shard_indices(shard: Shard) -> Iterator[int]:
    return iter(range(shard.start, shard.stop))


__all__ = ["Shard", "split_params", "remaining_shards", "iter_shard_indices"]

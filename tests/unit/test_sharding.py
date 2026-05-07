"""Sharding splits the param matrix into chunks and supports resume."""

from __future__ import annotations

import numpy as np

from gpu_mt5_bt.distributed.sharding import remaining_shards, split_params


def test_split_params_full_chunks() -> None:
    params = np.arange(40).reshape(20, 2).astype(np.float64)
    shards = split_params(params, chunk_size=7)
    assert len(shards) == 3  # 7 + 7 + 6
    assert shards[0].shard_id == 0
    assert shards[0].start == 0
    assert shards[0].stop == 7
    assert shards[-1].stop == 20
    # Concatenating shard params reproduces the input.
    rebuilt = np.concatenate([s.params for s in shards], axis=0)
    np.testing.assert_array_equal(rebuilt, params)


def test_split_params_single_chunk() -> None:
    params = np.zeros((5, 3))
    shards = split_params(params, chunk_size=10)
    assert len(shards) == 1
    assert shards[0].stop == 5


def test_remaining_skips_completed() -> None:
    params = np.zeros((30, 2))
    shards = split_params(params, chunk_size=10)
    pending = remaining_shards(shards, {0, 2})
    assert [s.shard_id for s in pending] == [1]

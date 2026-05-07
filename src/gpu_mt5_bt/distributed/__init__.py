"""Ray-based distributed execution.

* :mod:`sharding` splits the parameter grid into shards.
* :mod:`worker` is the per-GPU Ray actor that runs one shard.
* :mod:`coordinator` is the driver: shards the grid, dispatches to actors,
  streams per-shard results to ``results.parquet``, and supports resume.
"""

from gpu_mt5_bt.distributed import coordinator, sharding, worker  # noqa: F401

__all__ = ["coordinator", "sharding", "worker"]

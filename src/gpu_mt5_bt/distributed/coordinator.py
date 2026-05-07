"""Coordinator: load data, build grid, dispatch shards, stream results.

Single-machine and multi-machine paths share this code. ``ray_address`` from
the config selects the runtime:

* ``"local"`` — bypass Ray entirely, run shards in-process. Useful for unit
  tests and CPU-only fallback.
* ``"auto"`` — start a local Ray cluster (or attach to one if already up).
* ``"ray://host:port"`` — attach to an existing remote cluster.

Each completed shard is appended to ``runs/<name>/results.parquet`` and the
shard id is recorded in ``runs/<name>/_shards_done.txt`` for resume support.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np
import polars as pl
import yaml

from gpu_mt5_bt.config import BacktestConfig, load_config
from gpu_mt5_bt.data.csv_loader import load_csv
from gpu_mt5_bt.data.schema import Bars
from gpu_mt5_bt.distributed.sharding import Shard, remaining_shards, split_params
from gpu_mt5_bt.distributed.worker import _BaseShardWorker, make_worker_class
from gpu_mt5_bt.kernels.metrics import METRIC_NAMES, METRICS_SIZE
from gpu_mt5_bt.kernels.runtime import (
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
)
from gpu_mt5_bt.runner import ShardResult, build_exec_cfg, build_param_matrix

LOG = logging.getLogger(__name__)


@dataclass
class RunArtifacts:
    """Filesystem layout for one run."""

    run_dir: Path
    config_copy: Path
    results_parquet: Path
    trades_parquet: Path
    shards_done: Path
    log_file: Path
    metadata_json: Path

    @classmethod
    def for_config(cls, config: BacktestConfig, *, resume: bool) -> "RunArtifacts":
        base = config.output.output_dir
        if resume and config.name:
            # When resuming, find the most recent matching directory.
            matches = sorted(base.glob(f"*_{config.name}"), reverse=True)
            if matches:
                run_dir = matches[0]
            else:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                run_dir = base / f"{stamp}_{config.name or 'run'}"
        else:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            run_dir = base / f"{stamp}_{config.name or 'run'}"
        (run_dir / "logs").mkdir(parents=True, exist_ok=True)
        return cls(
            run_dir=run_dir,
            config_copy=run_dir / "config.yaml",
            results_parquet=run_dir / "results.parquet",
            trades_parquet=run_dir / "trades_top.parquet",
            shards_done=run_dir / "_shards_done.txt",
            log_file=run_dir / "logs" / "run.log",
            metadata_json=run_dir / "metadata.json",
        )


@dataclass
class CoordinatorState:
    config: BacktestConfig
    artifacts: RunArtifacts
    bars: Bars
    param_names: list[str]
    param_matrix: np.ndarray
    exec_cfg: np.ndarray
    shards: list[Shard]
    completed_shards: set[int] = field(default_factory=set)
    start_time: float = field(default_factory=time.monotonic)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def prepare_run(
    config: BacktestConfig,
    *,
    resume: bool = False,
    bars_override: Optional[Bars] = None,
) -> CoordinatorState:
    """Validate config, load bars, build the param matrix, and freeze artifacts."""
    artifacts = RunArtifacts.for_config(config, resume=resume)
    if bars_override is not None:
        bars = bars_override
    else:
        bars = _load_bars(config)
    names, matrix = build_param_matrix(config)
    if matrix.shape[0] == 0:
        raise ValueError(
            "Parameter grid is empty. Did you forget to add any 'optimization' entries?"
        )
    exec_cfg = build_exec_cfg(config)
    shards = split_params(matrix, config.distributed.chunk_size)

    completed: set[int] = set()
    if resume and artifacts.shards_done.exists():
        completed = _read_shards_done(artifacts.shards_done)
        LOG.info("Resuming run with %d shards already complete", len(completed))

    if not resume or not artifacts.config_copy.exists():
        _freeze_config(config, artifacts.config_copy)
        _write_metadata(config, artifacts, names, matrix, bars)

    return CoordinatorState(
        config=config,
        artifacts=artifacts,
        bars=bars,
        param_names=names,
        param_matrix=matrix,
        exec_cfg=exec_cfg,
        shards=shards,
        completed_shards=completed,
    )


def run_local(
    state: CoordinatorState,
    *,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    device: str | None = None,
) -> Path:
    """Run shards sequentially in-process. Used for tests and CPU fallback."""
    worker = _BaseShardWorker(
        state.config.strategy,
        state.bars.to_array(),
        state.exec_cfg,
        max_trades=state.config.output.max_trades_per_combo,
        device=device,
    )
    pending = remaining_shards(state.shards, state.completed_shards)
    total = len(state.shards)
    done_now = 0
    for shard in pending:
        result = worker.run(shard.params)
        _append_shard_results(state, shard, result)
        state.completed_shards.add(shard.shard_id)
        _record_shard_done(state.artifacts.shards_done, shard.shard_id)
        done_now += 1
        if progress_cb:
            progress_cb(len(state.completed_shards), total)
    LOG.info("Local run complete (%d shards executed this session)", done_now)
    return state.artifacts.results_parquet


def run_distributed(
    state: CoordinatorState,
    *,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Dispatch shards across a Ray cluster, streaming results as they finish."""
    try:
        import ray
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("ray is not installed; cannot run distributed") from e

    address = state.config.distributed.ray_address
    if address == "local":
        return run_local(state, progress_cb=progress_cb)
    if not ray.is_initialized():
        if address == "auto":
            ray.init(ignore_reinit_error=True, log_to_driver=False)
        else:
            ray.init(address=address, ignore_reinit_error=True, log_to_driver=False)

    bars_arr = state.bars.to_array()
    bars_ref = ray.put(bars_arr)
    exec_ref = ray.put(state.exec_cfg)

    n_workers = max(1, int(_count_available_workers(state.config.distributed.num_gpus_per_worker)))
    LOG.info("Launching %d worker actor(s) on Ray cluster", n_workers)
    WorkerCls = make_worker_class(
        num_gpus=state.config.distributed.num_gpus_per_worker,
        num_cpus=state.config.distributed.num_cpus_per_worker,
    )
    actors = [
        WorkerCls.remote(
            state.config.strategy,
            bars_ref,
            exec_ref,
            state.config.output.max_trades_per_combo,
        )
        for _ in range(n_workers)
    ]

    pending_shards = remaining_shards(state.shards, state.completed_shards)
    total = len(state.shards)
    in_flight: dict[Any, tuple[int, Shard]] = {}
    next_idx = 0

    # Prime the actors.
    for actor_idx, actor in enumerate(actors):
        if next_idx >= len(pending_shards):
            break
        shard = pending_shards[next_idx]
        in_flight[actor.run.remote(shard.params)] = (actor_idx, shard)
        next_idx += 1

    while in_flight:
        ready, _ = ray.wait(list(in_flight.keys()), num_returns=1)
        ref = ready[0]
        actor_idx, shard = in_flight.pop(ref)
        result: ShardResult = ray.get(ref)
        _append_shard_results(state, shard, result)
        state.completed_shards.add(shard.shard_id)
        _record_shard_done(state.artifacts.shards_done, shard.shard_id)
        if progress_cb:
            progress_cb(len(state.completed_shards), total)
        # Re-prime this actor with the next shard.
        if next_idx < len(pending_shards):
            new_shard = pending_shards[next_idx]
            new_ref = actors[actor_idx].run.remote(new_shard.params)
            in_flight[new_ref] = (actor_idx, new_shard)
            next_idx += 1

    LOG.info("Distributed run complete")
    return state.artifacts.results_parquet


def run(
    config_path: str | Path,
    *,
    resume: bool = False,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    bars_override: Optional[Bars] = None,
    force_local: bool = False,
    device: str | None = None,
) -> Path:
    """Top-level entry point used by the CLI."""
    config = load_config(config_path)
    state = prepare_run(config, resume=resume, bars_override=bars_override)
    if force_local or config.distributed.ray_address == "local":
        return run_local(state, progress_cb=progress_cb, device=device)
    return run_distributed(state, progress_cb=progress_cb)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _load_bars(config: BacktestConfig) -> Bars:
    if config.data.source == "csv":
        if config.data.path is None:
            raise ValueError("data.path required for csv source")
        return load_csv(
            config.data.path,
            symbol=config.data.symbol,
            timeframe=config.data.timeframe,
            start=config.data.start,
            end=config.data.end,
            default_spread=config.data.default_spread,
        )
    if config.data.source == "mt5":
        from gpu_mt5_bt.data.mt5_loader import load_mt5

        if config.data.start is None or config.data.end is None:
            raise ValueError("data.start and data.end required for mt5 source")
        return load_mt5(
            symbol=config.data.symbol,
            timeframe=config.data.timeframe,
            start=config.data.start,
            end=config.data.end,
            default_spread=config.data.default_spread,
        )
    raise ValueError(f"Unknown data source: {config.data.source}")


def _freeze_config(config: BacktestConfig, dest: Path) -> None:
    payload = config.model_dump(mode="json")
    dest.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _write_metadata(
    config: BacktestConfig,
    artifacts: RunArtifacts,
    names: list[str],
    matrix: np.ndarray,
    bars: Bars,
) -> None:
    payload = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "strategy": config.strategy,
        "symbol": config.data.symbol,
        "timeframe": config.data.timeframe,
        "n_bars": int(bars.n_bars),
        "n_combos": int(matrix.shape[0]),
        "param_names": names,
        "metric_to_optimize": config.output.metric_to_optimize,
    }
    artifacts.metadata_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _read_shards_done(path: Path) -> set[int]:
    out: set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.add(int(line))
            except ValueError:
                continue
    return out


def _record_shard_done(path: Path, shard_id: int) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"{shard_id}\n")


def _append_shard_results(
    state: CoordinatorState, shard: Shard, result: ShardResult
) -> None:
    metrics_df = _metrics_to_df(state, shard, result.metrics)
    _append_parquet(state.artifacts.results_parquet, metrics_df)

    # Trades: keep only enough so reporting can build a top-N view; we can
    # still pull more from disk later if needed. Here we write all trade rows
    # for the top-K combos *of this shard* by configured optimization metric.
    keep_n = state.config.output.keep_top_n_trades
    if keep_n > 0:
        sort_metric = state.config.output.metric_to_optimize
        metric_idx = _metric_index_for(sort_metric)
        order = np.argsort(-result.metrics[:, metric_idx])
        top_idx = order[: min(keep_n, result.metrics.shape[0])]
        trade_rows = _trades_to_records(state, shard, result.trades, top_idx)
        if trade_rows:
            tdf = pl.DataFrame(trade_rows)
            _append_parquet(state.artifacts.trades_parquet, tdf)


def _metrics_to_df(
    state: CoordinatorState, shard: Shard, metrics: np.ndarray
) -> pl.DataFrame:
    n_combos = metrics.shape[0]
    cols: dict[str, list] = {
        "shard_id": [shard.shard_id] * n_combos,
        "combo_id": list(range(shard.start, shard.stop)),
    }
    for j, name in enumerate(state.param_names):
        cols[f"param_{name}"] = shard.params[:, j].tolist()
    for j in range(METRICS_SIZE):
        cols[METRIC_NAMES[j]] = metrics[:, j].tolist()
    return pl.DataFrame(cols)


def _trades_to_records(
    state: CoordinatorState,
    shard: Shard,
    trades: np.ndarray,
    keep_idx: np.ndarray,
) -> list[dict]:
    out: list[dict] = []
    for local_combo in keep_idx:
        global_id = shard.start + int(local_combo)
        for row in trades[int(local_combo)]:
            if np.isnan(row[T_OPEN_TIME]):
                continue
            out.append(
                {
                    "combo_id": global_id,
                    "shard_id": shard.shard_id,
                    "open_time": float(row[T_OPEN_TIME]),
                    "close_time": float(row[T_CLOSE_TIME]),
                    "side": int(row[T_SIDE]),
                    "open_price": float(row[T_OPEN_PRICE]),
                    "close_price": float(row[T_CLOSE_PRICE]),
                    "lots": float(row[T_LOTS]),
                    "profit": float(row[T_PROFIT]),
                    "commission": float(row[T_COMMISSION]),
                    "swap": float(row[T_SWAP]),
                    "open_bar": int(row[T_OPEN_BAR]),
                    "close_bar": int(row[T_CLOSE_BAR]),
                    "reason": int(row[T_REASON]),
                }
            )
    return out


def _append_parquet(path: Path, df: pl.DataFrame) -> None:
    """Polars has no native append; merge with an existing file if present."""
    if path.exists():
        existing = pl.read_parquet(path)
        # Align columns (in case schema evolved).
        for c in df.columns:
            if c not in existing.columns:
                existing = existing.with_columns(pl.lit(None).alias(c))
        for c in existing.columns:
            if c not in df.columns:
                df = df.with_columns(pl.lit(None).alias(c))
        merged = pl.concat([existing.select(df.columns), df], how="vertical_relaxed")
        merged.write_parquet(path)
    else:
        df.write_parquet(path)


def _metric_index_for(name: str) -> int:
    for idx, m_name in METRIC_NAMES.items():
        if m_name == name:
            return idx
    raise KeyError(f"Unknown metric: {name}")


def _count_available_workers(num_gpus_per_worker: float) -> int:
    """Best-effort: cap workers at min(GPUs available, default 1)."""
    try:
        import ray

        resources = ray.cluster_resources()
        gpus = float(resources.get("GPU", 0.0))
        if num_gpus_per_worker <= 0:
            cpus = float(resources.get("CPU", 1.0))
            return max(1, int(cpus))
        if gpus <= 0:
            return 1  # no GPUs visible — still try with 1 worker; user can override
        return max(1, int(gpus // num_gpus_per_worker))
    except Exception:
        return 1


def iter_pending_shard_ids(state: CoordinatorState) -> Iterable[int]:
    return (s.shard_id for s in state.shards if s.shard_id not in state.completed_shards)


__all__ = [
    "RunArtifacts",
    "CoordinatorState",
    "prepare_run",
    "run",
    "run_local",
    "run_distributed",
]

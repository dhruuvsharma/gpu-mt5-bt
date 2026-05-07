"""End-to-end run with the local coordinator path."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from gpu_mt5_bt.config import load_config
from gpu_mt5_bt.distributed.coordinator import prepare_run, run_local


def _make_config(tmp_path: Path, csv_path: Path) -> Path:
    cfg = {
        "strategy": "ma_cross",
        "name": "smoke",
        "data": {
            "source": "csv",
            "path": str(csv_path),
            "symbol": "SYNTH",
            "timeframe": "H1",
        },
        "execution": {
            "starting_balance": 10000,
            "commission_per_lot": 0.0,
            "slippage_points": 0.0,
            "spread_mode": 0.0,
        },
        "position_sizing": {"mode": "fixed_lot", "lot": 0.1},
        "optimization": {
            "fast_period": {"min": 5, "max": 9, "step": 1},   # 5
            "slow_period": {"min": 20, "max": 40, "step": 5}, # 5
            "trailing_stop_atr": 0.0,
        },
        "distributed": {"ray_address": "local", "chunk_size": 8},
        "output": {
            "metric_to_optimize": "final_equity",
            "keep_top_n_trades": 5,
            "output_dir": str(tmp_path / "runs"),
            "max_trades_per_combo": 256,
        },
    }
    p = tmp_path / "smoke.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_local_run_writes_results_parquet(tmp_path: Path, sample_csv: Path) -> None:
    cfg_path = _make_config(tmp_path, sample_csv)
    config = load_config(cfg_path)
    state = prepare_run(config)
    assert state.param_matrix.shape[0] == 25  # 5 * 5
    assert len(state.shards) == 4  # ceil(25 / 8)

    out = run_local(state, device="cpu")
    assert out.exists()
    df = pl.read_parquet(out)
    assert df.height == 25
    expected_cols = {
        "shard_id", "combo_id",
        "param_fast_period", "param_slow_period", "param_trailing_stop_atr",
        "final_equity", "sharpe", "profit_factor",
    }
    assert expected_cols.issubset(set(df.columns))


def test_resume_skips_completed_shards(tmp_path: Path, sample_csv: Path) -> None:
    cfg_path = _make_config(tmp_path, sample_csv)
    config = load_config(cfg_path)
    state = prepare_run(config)
    # Run only 2 shards, then simulate a crash.
    state.completed_shards = set()
    pending = state.shards[:2]
    from gpu_mt5_bt.distributed.coordinator import (
        _append_shard_results,
        _record_shard_done,
    )
    from gpu_mt5_bt.distributed.worker import _BaseShardWorker

    worker = _BaseShardWorker(
        config.strategy,
        state.bars.to_array(),
        state.exec_cfg,
        max_trades=config.output.max_trades_per_combo,
        device="cpu",
    )
    for shard in pending:
        result = worker.run(shard.params)
        _append_shard_results(state, shard, result)
        state.completed_shards.add(shard.shard_id)
        _record_shard_done(state.artifacts.shards_done, shard.shard_id)
    rows_before = pl.read_parquet(state.artifacts.results_parquet).height

    # Resume — should skip the already-done shards and only run the rest.
    config2 = load_config(cfg_path)
    state2 = prepare_run(config2, resume=True)
    assert state2.completed_shards == {0, 1}
    out = run_local(state2, device="cpu")
    rows_after = pl.read_parquet(out).height
    assert rows_after == 25
    assert rows_after > rows_before

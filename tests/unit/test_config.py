"""Tests for config loading and parameter grid expansion."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from gpu_mt5_bt.config import (
    BacktestConfig,
    ParamRange,
    load_config,
)


def _minimal_cfg(**overrides: object) -> dict:
    base = {
        "strategy": "ma_cross",
        "data": {
            "source": "csv",
            "path": "examples/data/EURUSD_H1.csv",
            "symbol": "EURUSD",
            "timeframe": "H1",
            "start": "2020-01-01",
            "end": "2020-12-31",
        },
        "optimization": {
            "fast_period": {"min": 5, "max": 7, "step": 1},
            "slow_period": {"min": 20, "max": 22, "step": 1},
        },
    }
    base.update(overrides)
    return base


def test_load_minimal_config_defaults_apply() -> None:
    cfg = BacktestConfig.model_validate(_minimal_cfg())
    assert cfg.strategy == "ma_cross"
    assert cfg.execution.starting_balance == 10_000
    assert cfg.distributed.chunk_size == 10_000
    assert cfg.output.metric_to_optimize == "sharpe"


def test_param_range_inclusive_and_step() -> None:
    pr = ParamRange(min=5, max=10, step=1)
    assert pr.values() == [5, 6, 7, 8, 9, 10]
    pr2 = ParamRange(min=1.0, max=2.0, step=0.5)
    assert pr2.values() == [1.0, 1.5, 2.0]


def test_param_range_rejects_inverted() -> None:
    with pytest.raises(ValueError, match=">= min"):
        ParamRange(min=10, max=5, step=1)


def test_grid_size_matches_product() -> None:
    cfg = BacktestConfig.model_validate(_minimal_cfg())
    # fast: [5,6,7] (3) × slow: [20,21,22] (3) = 9
    assert cfg.grid_size() == 9


def test_param_grid_returns_full_cartesian() -> None:
    cfg = BacktestConfig.model_validate(_minimal_cfg())
    names, combos = cfg.param_grid()
    assert names == ["fast_period", "slow_period"]
    assert len(combos) == 9
    # Each combo has the right arity.
    assert all(len(c) == 2 for c in combos)


def test_unknown_top_level_field_rejected() -> None:
    cfg = _minimal_cfg(weird_key="x")
    with pytest.raises(Exception, match="weird_key"):
        BacktestConfig.model_validate(cfg)


def test_csv_source_requires_path() -> None:
    cfg = _minimal_cfg()
    cfg["data"].pop("path")
    with pytest.raises(Exception, match="data.path is required"):
        BacktestConfig.model_validate(cfg)


def test_mt5_source_requires_dates() -> None:
    cfg = _minimal_cfg()
    cfg["data"]["source"] = "mt5"
    cfg["data"].pop("path", None)
    cfg["data"].pop("start", None)
    with pytest.raises(Exception, match="start and data.end are required"):
        BacktestConfig.model_validate(cfg)


def test_spread_mode_can_be_fixed_number() -> None:
    cfg = _minimal_cfg()
    cfg["execution"] = {"spread_mode": "1.5"}
    out = BacktestConfig.model_validate(cfg)
    assert out.execution.spread_mode == 1.5


def test_load_config_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "x.yaml"
    cfg_path.write_text(yaml.safe_dump(_minimal_cfg()))
    cfg = load_config(cfg_path)
    assert cfg.name == "x"
    assert cfg.grid_size() == 9


def test_optimization_can_include_scalar_value() -> None:
    cfg = _minimal_cfg()
    cfg["optimization"]["lot"] = 0.1  # scalar, not a range
    out = BacktestConfig.model_validate(cfg)
    names, combos = out.param_grid()
    assert "lot" in names
    # Adding a scalar shouldn't blow up the grid size.
    assert out.grid_size() == 9

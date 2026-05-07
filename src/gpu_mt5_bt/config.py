"""Typed configuration for a backtest/optimization run.

User-facing YAML is parsed into a :class:`BacktestConfig`. Any error message
should pinpoint the offending field. Defaults match the example in the spec
so the smallest viable config is just ``strategy`` + ``data`` + one optimizer
parameter range.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, Union

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)


# ---------------------------------------------------------------------------
# Parameter ranges
# ---------------------------------------------------------------------------


class ParamRange(BaseModel):
    """A swept parameter: ``[min, max]`` with positive ``step``."""

    model_config = ConfigDict(extra="forbid")

    min: float
    max: float
    step: PositiveFloat = 1.0

    @model_validator(mode="after")
    def _check_bounds(self) -> "ParamRange":
        if self.max < self.min:
            raise ValueError(f"max ({self.max}) must be >= min ({self.min})")
        return self

    def values(self) -> list[float]:
        """Return the inclusive list of swept values, snapped to ``step``."""
        out: list[float] = []
        v = self.min
        # Use an integer counter to avoid float-drift accumulation.
        i = 0
        while True:
            v = self.min + i * self.step
            if v > self.max + 1e-9:
                break
            # Round to step granularity to keep clean values.
            out.append(round(v, 12))
            i += 1
        return out

    def is_integer(self) -> bool:
        return float(self.step).is_integer() and float(self.min).is_integer()


# A concrete value or a swept range. Single values are wrapped into a 1-point range.
ParamSpec = Union[int, float, ParamRange]


# ---------------------------------------------------------------------------
# Top-level sections
# ---------------------------------------------------------------------------


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["csv", "mt5"] = "csv"
    path: Optional[Path] = None
    symbol: str
    timeframe: str
    start: Optional[datetime] = None
    end: Optional[datetime] = None
    default_spread: float = Field(0.0, ge=0.0)

    @field_validator("start", "end", mode="before")
    @classmethod
    def _coerce_date(cls, v: Any) -> Any:
        if isinstance(v, date) and not isinstance(v, datetime):
            return datetime(v.year, v.month, v.day)
        return v

    @model_validator(mode="after")
    def _check_path(self) -> "DataConfig":
        if self.source == "csv" and self.path is None:
            raise ValueError("data.path is required when data.source = 'csv'")
        if self.source == "mt5" and (self.start is None or self.end is None):
            raise ValueError("data.start and data.end are required when data.source = 'mt5'")
        return self


class ExecutionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    starting_balance: PositiveFloat = 10_000.0
    leverage: PositiveInt = 100
    commission_per_lot: float = Field(0.0, ge=0.0)
    slippage_points: float = Field(0.0, ge=0.0)
    slippage_model: Literal["fixed", "normal"] = "fixed"
    spread_mode: Union[Literal["from_bars"], float] = "from_bars"
    stop_out_pct: float = Field(0.5, gt=0.0, le=1.0)
    triple_swap_wednesday: bool = True
    swap_long_per_lot: float = 0.0
    swap_short_per_lot: float = 0.0
    point_size: PositiveFloat = 0.0001  # 1 pip for 5-digit FX
    contract_size: PositiveFloat = 100_000.0  # FX standard lot

    @field_validator("spread_mode", mode="before")
    @classmethod
    def _parse_spread_mode(cls, v: Any) -> Any:
        if isinstance(v, str) and v != "from_bars":
            try:
                return float(v)
            except ValueError:
                raise ValueError("spread_mode must be 'from_bars' or a non-negative number")
        return v


class PositionSizingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["fixed_lot", "percent_risk", "martingale"] = "fixed_lot"
    lot: PositiveFloat = 0.1
    risk_pct: float = Field(0.01, gt=0.0, le=1.0)
    martingale_multiplier: PositiveFloat = 2.0
    max_lot: PositiveFloat = 100.0


class DistributedConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ray_address: str = "auto"
    chunk_size: PositiveInt = 10_000
    num_gpus_per_worker: float = Field(1.0, ge=0.0)
    num_cpus_per_worker: float = Field(1.0, ge=0.0)


class OutputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric_to_optimize: Literal[
        "final_equity", "sharpe", "profit_factor", "calmar", "sortino"
    ] = "sharpe"
    keep_top_n_trades: PositiveInt = 50
    output_dir: Path = Path("runs")
    max_trades_per_combo: PositiveInt = 1024


class BacktestConfig(BaseModel):
    """Resolved configuration for one run."""

    model_config = ConfigDict(extra="forbid")

    strategy: str
    data: DataConfig
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    position_sizing: PositionSizingConfig = Field(default_factory=PositionSizingConfig)
    optimization: dict[str, ParamSpec] = Field(default_factory=dict)
    distributed: DistributedConfig = Field(default_factory=DistributedConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    name: Optional[str] = None
    seed: int = 42

    @field_validator("optimization", mode="before")
    @classmethod
    def _coerce_param_specs(cls, v: Any) -> Any:
        if not isinstance(v, dict):
            return v
        out: dict[str, Any] = {}
        for k, raw in v.items():
            if isinstance(raw, dict):
                out[k] = ParamRange(**raw)
            else:
                out[k] = raw
        return out

    def grid_size(self) -> int:
        n = 1
        for spec in self.optimization.values():
            n *= len(spec.values()) if isinstance(spec, ParamRange) else 1
        return n

    def param_grid(self) -> tuple[list[str], list[list[float]]]:
        """Return ordered parameter names and the cartesian product as a 2D list."""
        names = list(self.optimization.keys())
        per_axis: list[list[float]] = []
        for n in names:
            spec = self.optimization[n]
            if isinstance(spec, ParamRange):
                per_axis.append(spec.values())
            else:
                per_axis.append([float(spec)])
        # Cartesian product without importing itertools at hot path; keeps order stable.
        combos: list[list[float]] = [[]]
        for axis in per_axis:
            combos = [c + [v] for c in combos for v in axis]
        return names, combos


def load_config(path: str | Path) -> BacktestConfig:
    """Load a YAML config file into a :class:`BacktestConfig`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a YAML mapping, got {type(raw).__name__}")
    if raw.get("name") is None:
        raw["name"] = p.stem
    return BacktestConfig.model_validate(raw)


__all__ = [
    "BacktestConfig",
    "DataConfig",
    "DistributedConfig",
    "ExecutionConfig",
    "OutputConfig",
    "ParamRange",
    "ParamSpec",
    "PositionSizingConfig",
    "load_config",
]


# Module-level Annotated alias so other modules can re-export.
ParamSpecField = Annotated[ParamSpec, Field()]

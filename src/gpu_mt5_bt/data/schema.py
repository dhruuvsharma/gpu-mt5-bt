"""Canonical bar schema and conversion to GPU-ready array.

A `Bars` is a Polars DataFrame with a fixed schema. The canonical column order
matches MT5's standard rate fields. For GPU upload we convert to a contiguous
float64 ndarray of shape ``(N, 7)`` whose columns line up with
``BAR_COLUMNS_NUMERIC``. ``time`` is encoded as Unix-epoch seconds (float64) so
the GPU can do simple arithmetic on it (e.g. day-of-week for swap accrual).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

BAR_COLUMNS: tuple[str, ...] = (
    "time",
    "open",
    "high",
    "low",
    "close",
    "tick_volume",
    "spread",
)

BAR_COLUMNS_NUMERIC: tuple[str, ...] = BAR_COLUMNS

CANONICAL_SCHEMA: dict[str, pl.DataType] = {
    "time": pl.Datetime("us"),
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "tick_volume": pl.Float64,
    "spread": pl.Float64,
}

# Stable column index constants — referenced by GPU kernels.
COL_TIME = 0
COL_OPEN = 1
COL_HIGH = 2
COL_LOW = 3
COL_CLOSE = 4
COL_TICK_VOLUME = 5
COL_SPREAD = 6


@dataclass(frozen=True)
class Bars:
    """A validated, canonical bar series for one symbol/timeframe."""

    df: pl.DataFrame
    symbol: str
    timeframe: str

    def __post_init__(self) -> None:
        if list(self.df.columns) != list(BAR_COLUMNS):
            raise ValueError(
                f"Bars must have columns {BAR_COLUMNS}, got {tuple(self.df.columns)}"
            )
        if self.df.is_empty():
            raise ValueError("Bars cannot be empty")

    def __len__(self) -> int:
        return self.df.height

    @property
    def n_bars(self) -> int:
        return self.df.height

    def to_array(self) -> np.ndarray:
        """Return a contiguous (N, 7) float64 array suitable for GPU upload."""
        return bars_to_array(self.df)


def bars_to_array(df: pl.DataFrame) -> np.ndarray:
    """Convert a canonical Bars DataFrame to a contiguous (N, 7) float64 array.

    Columns map 1:1 to ``BAR_COLUMNS``. Time is encoded as Unix-epoch seconds.
    """
    if list(df.columns) != list(BAR_COLUMNS):
        raise ValueError(
            f"DataFrame must have canonical columns {BAR_COLUMNS}; got {tuple(df.columns)}"
        )

    time_seconds = (
        df["time"].cast(pl.Datetime("us")).dt.epoch("s").cast(pl.Float64).to_numpy()
    )
    out = np.empty((df.height, len(BAR_COLUMNS)), dtype=np.float64)
    out[:, COL_TIME] = time_seconds
    out[:, COL_OPEN] = df["open"].cast(pl.Float64).to_numpy()
    out[:, COL_HIGH] = df["high"].cast(pl.Float64).to_numpy()
    out[:, COL_LOW] = df["low"].cast(pl.Float64).to_numpy()
    out[:, COL_CLOSE] = df["close"].cast(pl.Float64).to_numpy()
    out[:, COL_TICK_VOLUME] = df["tick_volume"].cast(pl.Float64).to_numpy()
    out[:, COL_SPREAD] = df["spread"].cast(pl.Float64).to_numpy()
    return np.ascontiguousarray(out)


def coerce_to_canonical(
    df: pl.DataFrame, *, default_spread: float = 0.0
) -> pl.DataFrame:
    """Best-effort coercion of an arbitrary OHLC frame to canonical schema.

    - Renames common variants (``Date``, ``Time``, ``Volume``, ``Vol``, ``Tick volume``).
    - Casts numerics to float64 and time to ``Datetime("us")``.
    - Adds ``spread`` if missing using ``default_spread``.
    - Sorts by time ascending and drops duplicate timestamps (keeps last).
    """
    lowered_cols = {c.lower(): c for c in df.columns}

    # If both <DATE> and <TIME> string columns are present, combine them into
    # a single ``time`` column before any other rename so we don't clobber one.
    if "<date>" in lowered_cols and "<time>" in lowered_cols:
        date_col = lowered_cols["<date>"]
        time_col = lowered_cols["<time>"]
        df = df.with_columns(
            (df[date_col].cast(pl.Utf8) + pl.lit(" ") + df[time_col].cast(pl.Utf8)).alias("time")
        ).drop([date_col, time_col])
        lowered_cols = {c.lower(): c for c in df.columns}

    rename_map: dict[str, str] = {}

    def _try(target: str, *aliases: str) -> None:
        for a in aliases:
            if a in lowered_cols and lowered_cols[a] != target:
                rename_map[lowered_cols[a]] = target
                return

    _try("time", "time", "date", "datetime", "timestamp", "<date>")
    _try("open", "open", "<open>")
    _try("high", "high", "<high>")
    _try("low", "low", "<low>")
    _try("close", "close", "<close>")
    _try("tick_volume", "tick_volume", "tickvol", "<tickvol>", "volume", "<vol>", "vol")
    _try("spread", "spread", "<spread>")

    df = df.rename(rename_map)

    missing = [c for c in ("time", "open", "high", "low", "close") if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}; have {tuple(df.columns)}")

    if "tick_volume" not in df.columns:
        df = df.with_columns(pl.lit(0.0).alias("tick_volume"))
    if "spread" not in df.columns:
        df = df.with_columns(pl.lit(float(default_spread)).alias("spread"))

    if df.schema["time"] != pl.Datetime("us"):
        df = df.with_columns(_parse_time_col(df["time"]).alias("time"))

    df = df.with_columns(
        [
            pl.col("open").cast(pl.Float64),
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("tick_volume").cast(pl.Float64),
            pl.col("spread").cast(pl.Float64),
        ]
    )
    df = df.select(list(BAR_COLUMNS)).sort("time").unique(subset=["time"], keep="last")
    return df


def _parse_time_col(s: pl.Series) -> pl.Series:
    """Parse a time column from heterogeneous inputs into Datetime(us)."""
    if s.dtype == pl.Datetime("us"):
        return s
    if s.dtype.is_temporal():
        return s.cast(pl.Datetime("us"))
    if s.dtype.is_integer() or s.dtype.is_float():
        # Treat as unix seconds.
        return (s.cast(pl.Int64) * 1_000_000).cast(pl.Datetime("us"))
    # String — try common MT5 layouts.
    s = s.cast(pl.Utf8)
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y.%m.%d %H:%M:%S",
        "%Y.%m.%d %H:%M",
        "%Y-%m-%d",
        "%Y.%m.%d",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
    ):
        try:
            return s.str.strptime(pl.Datetime("us"), format=fmt, strict=True)
        except Exception:
            continue
    # Last-ditch: let polars infer.
    return s.str.to_datetime(time_unit="us", strict=False)

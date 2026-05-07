"""Shared pytest fixtures.

Most tests use synthetic in-memory bars. The ``sample_csv`` fixture writes a
small MT5-style TSV to a temp dir for loader-level tests.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from gpu_mt5_bt.data.schema import BAR_COLUMNS, Bars


@pytest.fixture
def synth_bars_df() -> pl.DataFrame:
    """5000-bar deterministic synthetic price series."""
    rng = np.random.default_rng(42)
    n = 5_000
    drift = rng.normal(0, 0.00015, n)
    log_close = np.cumsum(drift) + 0.02 * np.sin(np.linspace(0, 6 * np.pi, n))
    close = 1.10 * np.exp(log_close)
    open_ = np.empty_like(close)
    open_[0] = close[0]
    open_[1:] = close[:-1]
    rng2 = np.abs(rng.normal(0, 0.0006, n)) + 0.0002
    high = np.maximum(open_, close) + rng.uniform(0, 1, n) * rng2
    low = np.minimum(open_, close) - rng.uniform(0, 1, n) * rng2
    tick_volume = rng.integers(50, 500, n).astype(float)
    spread = np.full(n, 2.0)

    start = datetime(2020, 1, 1, 0, 0, tzinfo=timezone.utc)
    times = [start + timedelta(hours=i) for i in range(n)]

    return pl.DataFrame(
        {
            "time": pl.Series("time", times).cast(pl.Datetime("us")),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": tick_volume,
            "spread": spread,
        }
    ).select(list(BAR_COLUMNS))


@pytest.fixture
def synth_bars(synth_bars_df: pl.DataFrame) -> Bars:
    return Bars(df=synth_bars_df, symbol="SYNTH", timeframe="H1")


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    """Write a 250-bar MT5-style TSV with bracketed columns."""
    rng = np.random.default_rng(7)
    n = 250
    close = 1.10 + np.cumsum(rng.normal(0, 0.0005, n))
    open_ = np.r_[close[0], close[:-1]]
    bar = np.abs(rng.normal(0, 0.0006, n)) + 0.0002
    high = np.maximum(open_, close) + rng.uniform(0, 1, n) * bar
    low = np.minimum(open_, close) - rng.uniform(0, 1, n) * bar
    start = datetime(2021, 6, 1, 0, 0)

    p = tmp_path / "EURUSD_H1.csv"
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(
            "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
        )
        for i in range(n):
            t = start + timedelta(hours=i)
            fh.write(
                f"{t.strftime('%Y.%m.%d')}\t{t.strftime('%H:%M:%S')}\t"
                f"{open_[i]:.5f}\t{high[i]:.5f}\t{low[i]:.5f}\t{close[i]:.5f}\t"
                f"{rng.integers(50, 500)}\t0\t2\n"
            )
    return p


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Auto-skip GPU tests when CUDA isn't available."""
    skip_gpu = None
    skip_ray = None
    skip_mt5 = None

    try:
        from numba import cuda  # type: ignore[import-untyped]

        if not cuda.is_available():
            skip_gpu = pytest.mark.skip(reason="CUDA not available")
    except Exception:
        skip_gpu = pytest.mark.skip(reason="numba.cuda unavailable")

    try:
        import ray  # noqa: F401
    except ImportError:
        skip_ray = pytest.mark.skip(reason="ray not installed")

    try:
        import MetaTrader5  # type: ignore[import-untyped]  # noqa: F401
    except Exception:
        skip_mt5 = pytest.mark.skip(reason="MetaTrader5 package not available")

    for item in items:
        if skip_gpu is not None and "gpu" in item.keywords:
            item.add_marker(skip_gpu)
        if skip_ray is not None and "ray" in item.keywords:
            item.add_marker(skip_ray)
        if skip_mt5 is not None and "mt5" in item.keywords:
            item.add_marker(skip_mt5)

"""Tests for CSV loader and canonical schema conversion."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from gpu_mt5_bt.data import load_csv
from gpu_mt5_bt.data.schema import (
    BAR_COLUMNS,
    Bars,
    bars_to_array,
    coerce_to_canonical,
)


def test_csv_loads_canonical_schema(sample_csv: Path) -> None:
    bars = load_csv(sample_csv, symbol="EURUSD", timeframe="H1")
    assert isinstance(bars, Bars)
    assert bars.n_bars == 250
    assert tuple(bars.df.columns) == BAR_COLUMNS
    assert bars.df["high"].to_numpy().min() > 0


def test_csv_filters_by_date(sample_csv: Path) -> None:
    bars = load_csv(
        sample_csv,
        symbol="EURUSD",
        timeframe="H1",
        start=datetime(2021, 6, 5),
        end=datetime(2021, 6, 7),
    )
    assert bars.n_bars > 0
    times = bars.df["time"].to_numpy()
    assert times.min() >= np.datetime64("2021-06-05")
    assert times.max() <= np.datetime64("2021-06-07T23:59:59")


def test_csv_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "nope.csv", symbol="X", timeframe="H1")


def test_csv_filter_to_empty_raises(sample_csv: Path) -> None:
    with pytest.raises(ValueError, match="no rows remained"):
        load_csv(
            sample_csv,
            symbol="EURUSD",
            timeframe="H1",
            start=datetime(2099, 1, 1),
        )


def test_bars_to_array_roundtrip(synth_bars: Bars) -> None:
    arr = synth_bars.to_array()
    assert arr.shape == (synth_bars.n_bars, 7)
    assert arr.dtype == np.float64
    assert arr.flags["C_CONTIGUOUS"]
    # Close column matches the source.
    np.testing.assert_allclose(arr[:, 4], synth_bars.df["close"].to_numpy())


def test_bars_rejects_wrong_columns() -> None:
    bad = pl.DataFrame({"a": [1.0], "b": [2.0]})
    with pytest.raises(ValueError, match="canonical columns"):
        bars_to_array(bad)


def test_bars_rejects_empty_df() -> None:
    empty = pl.DataFrame(
        {c: pl.Series(c, [], dtype=pl.Float64 if c != "time" else pl.Datetime("us"))
         for c in BAR_COLUMNS}
    )
    with pytest.raises(ValueError, match="empty"):
        Bars(df=empty, symbol="X", timeframe="H1")


def test_coerce_renames_mt5_brackets() -> None:
    raw = pl.DataFrame(
        {
            "<DATE>": ["2021.06.01", "2021.06.01"],
            "<TIME>": ["00:00:00", "01:00:00"],
            "<OPEN>": [1.10, 1.11],
            "<HIGH>": [1.12, 1.13],
            "<LOW>": [1.09, 1.10],
            "<CLOSE>": [1.11, 1.12],
            "<TICKVOL>": [100, 110],
            "<SPREAD>": [2, 2],
        }
    )
    out = coerce_to_canonical(raw)
    assert tuple(out.columns) == BAR_COLUMNS
    assert out.height == 2

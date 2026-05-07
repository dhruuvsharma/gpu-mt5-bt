"""CSV loaders for MT5-exported bar data.

MT5's "Save As" from the chart and from the strategy tester both produce CSV
or TSV files with slightly different column names. We auto-detect the
delimiter and best-effort coerce to the canonical schema.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import polars as pl

from gpu_mt5_bt.data.schema import Bars, coerce_to_canonical


def _sniff_delimiter(sample: str) -> str:
    """Cheap delimiter sniffer: pick whichever of ``\\t``, ``,``, ``;`` appears most often."""
    candidates = ["\t", ",", ";"]
    counts = {d: sample.count(d) for d in candidates}
    delim, n = max(counts.items(), key=lambda kv: kv[1])
    if n == 0:
        return ","  # single-column file; pretend it's CSV
    return delim


def load_csv(
    path: str | Path,
    *,
    symbol: str,
    timeframe: str,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    default_spread: float = 0.0,
) -> Bars:
    """Load an MT5-exported CSV/TSV into a canonical :class:`Bars`.

    Auto-detects tab/comma/semicolon delimiter. The file may have either the
    bracketed MT5 column names (``<DATE>``, ``<TIME>``, ``<OPEN>``, …) or
    plain ones (``time``, ``open``, …). ``start``/``end`` filter inclusively.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"CSV file not found: {p}")

    with p.open("r", encoding="utf-8", errors="replace") as fh:
        sample = fh.read(4096)
    delimiter = _sniff_delimiter(sample)

    df = pl.read_csv(
        p,
        separator=delimiter,
        try_parse_dates=False,
        infer_schema_length=1000,
    )

    df = coerce_to_canonical(df, default_spread=default_spread)

    if start is not None:
        df = df.filter(pl.col("time") >= pl.lit(start))
    if end is not None:
        df = df.filter(pl.col("time") <= pl.lit(end))

    if df.is_empty():
        raise ValueError(
            f"After filtering {p} by start={start} end={end} no rows remained"
        )

    return Bars(df=df, symbol=symbol, timeframe=timeframe)

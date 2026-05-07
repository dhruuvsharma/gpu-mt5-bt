"""Generate a synthetic EURUSD H1 CSV for the example configs.

Run this once after ``pip install -e .`` to populate ``examples/data/``.
The output uses MT5's standard tab-separated layout with bracketed columns,
so the CSV loader will round-trip through `coerce_to_canonical`.

Usage:
    python examples/generate_sample_data.py
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).parent / "data" / "EURUSD_H1.csv"


def generate(seed: int = 42, n_bars: int = 24 * 365 * 7) -> None:
    rng = np.random.default_rng(seed)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    # Geometric brownian-ish walk around 1.10 with seasonal drift and noise.
    drift = rng.normal(0, 0.00015, n_bars)
    long_cycle = 0.04 * np.sin(np.linspace(0, 6 * np.pi, n_bars))
    log_close = np.cumsum(drift) + long_cycle
    close = 1.10 * np.exp(log_close)
    open_ = np.empty_like(close)
    open_[0] = close[0]
    open_[1:] = close[:-1]
    bar_range = np.abs(rng.normal(0, 0.0006, n_bars)) + 0.0002
    high = np.maximum(open_, close) + rng.uniform(0, 1, n_bars) * bar_range
    low = np.minimum(open_, close) - rng.uniform(0, 1, n_bars) * bar_range
    tick_volume = rng.integers(50, 500, n_bars).astype(float)
    spread = rng.integers(1, 4, n_bars).astype(float)

    start = datetime(2018, 1, 1, 0, 0, tzinfo=timezone.utc)
    times = [start + timedelta(hours=i) for i in range(n_bars)]
    # Skip weekend bars (Sat 0:00 → Sun 21:00 UTC roughly) to mimic FX hours.
    keep = [t.weekday() < 5 or (t.weekday() == 6 and t.hour >= 22) for t in times]
    times = [t for t, k in zip(times, keep) if k]
    open_ = open_[keep]
    high = high[keep]
    low = low[keep]
    close = close[keep]
    tick_volume = tick_volume[keep]
    spread = spread[keep]

    with OUTPUT.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n")
        for t, o, h, l, c, v, s in zip(times, open_, high, low, close, tick_volume, spread):
            fh.write(
                f"{t.strftime('%Y.%m.%d')}\t{t.strftime('%H:%M:%S')}\t"
                f"{o:.5f}\t{h:.5f}\t{l:.5f}\t{c:.5f}\t{int(v)}\t0\t{int(s)}\n"
            )

    print(f"Wrote {len(times)} bars to {OUTPUT}")


if __name__ == "__main__":
    generate()

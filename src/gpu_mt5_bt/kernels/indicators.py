"""Indicator implementations: CPU references + GPU device functions.

Each indicator has two callables:

* ``<name>_cpu(prices, period, ...)`` — vectorised NumPy implementation that
  returns an array of the same length as the input. Used by tests and the
  CPU fallback path.
* ``<name>_at_device(bars, i, period, col, ...)`` — ``@cuda.jit(device=True)``
  that returns the indicator value **at bar ``i``** on the (N, 7) bar array.
  Strategy kernels call this on the fly so we don't have to materialise full
  indicator arrays per parameter combo.

The two implementations are tested for numerical agreement.
"""

from __future__ import annotations

import math

import numpy as np

try:
    from numba import cuda

    _HAVE_CUDA = True
except Exception:  # pragma: no cover - environments without numba
    cuda = None  # type: ignore[assignment]
    _HAVE_CUDA = False


# ---------------------------------------------------------------------------
# CPU reference implementations
# ---------------------------------------------------------------------------


def sma_cpu(prices: np.ndarray, period: int) -> np.ndarray:
    """Simple moving average. Bars 0..period-2 are NaN (warmup)."""
    if period < 1:
        raise ValueError("period must be >= 1")
    out = np.full(prices.shape, np.nan, dtype=np.float64)
    if prices.shape[0] < period:
        return out
    csum = np.cumsum(prices, dtype=np.float64)
    out[period - 1] = csum[period - 1] / period
    out[period:] = (csum[period:] - csum[:-period]) / period
    return out


def ema_cpu(prices: np.ndarray, period: int) -> np.ndarray:
    """Exponential MA. Seeded from the first ``period`` values' SMA, then
    classic recursion ``ema_t = alpha * x_t + (1 - alpha) * ema_{t-1}``."""
    if period < 1:
        raise ValueError("period must be >= 1")
    out = np.full(prices.shape, np.nan, dtype=np.float64)
    n = prices.shape[0]
    if n < period:
        return out
    alpha = 2.0 / (period + 1.0)
    seed = float(prices[:period].mean())
    out[period - 1] = seed
    prev = seed
    for i in range(period, n):
        prev = alpha * prices[i] + (1.0 - alpha) * prev
        out[i] = prev
    return out


def rsi_cpu(prices: np.ndarray, period: int) -> np.ndarray:
    """Wilder's RSI."""
    if period < 1:
        raise ValueError("period must be >= 1")
    n = prices.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= period:
        return out
    diff = np.diff(prices)
    gains = np.where(diff > 0, diff, 0.0)
    losses = np.where(diff < 0, -diff, 0.0)
    avg_gain = float(gains[:period].mean())
    avg_loss = float(losses[:period].mean())
    if avg_loss == 0.0:
        out[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        out[period] = 100.0 - 100.0 / (1.0 + rs)
    for i in range(period + 1, n):
        g = gains[i - 1]
        l = losses[i - 1]
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
        if avg_loss == 0.0:
            out[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            out[i] = 100.0 - 100.0 / (1.0 + rs)
    return out


def atr_cpu(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """Wilder's Average True Range."""
    if period < 1:
        raise ValueError("period must be >= 1")
    n = high.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= period:
        return out
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        a = high[i] - low[i]
        b = abs(high[i] - close[i - 1])
        c = abs(low[i] - close[i - 1])
        tr[i] = max(a, b, c)
    out[period] = float(tr[1 : period + 1].mean())
    for i in range(period + 1, n):
        out[i] = (out[i - 1] * (period - 1) + tr[i]) / period
    return out


def donchian_cpu(
    high: np.ndarray, low: np.ndarray, period: int
) -> tuple[np.ndarray, np.ndarray]:
    """Donchian channel — rolling max(high) and min(low) over ``period`` bars,
    *excluding* the current bar (i.e., breakout detector)."""
    n = high.shape[0]
    upper = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)
    for i in range(period, n):
        upper[i] = float(high[i - period : i].max())
        lower[i] = float(low[i - period : i].min())
    return upper, lower


# ---------------------------------------------------------------------------
# GPU device functions
# ---------------------------------------------------------------------------

# These run on the GPU and are called from inside strategy kernels. They take
# the canonical 2D bar array and return a single value at index ``i``.

if _HAVE_CUDA:  # pragma: no cover - GPU-only branch

    @cuda.jit(device=True, inline=True)
    def sma_at_device(bars, i, period, col):
        if i < period - 1:
            return math.nan
        s = 0.0
        for k in range(i - period + 1, i + 1):
            s += bars[k, col]
        return s / period

    @cuda.jit(device=True, inline=True)
    def ema_at_device(bars, i, period, col):
        # Recursive EMA from the SMA seed at index period-1. Each call costs
        # O(i) — fine for typical bar counts; if profiling shows it as a
        # bottleneck we can cache previous EMA in a local register.
        if i < period - 1:
            return math.nan
        alpha = 2.0 / (period + 1.0)
        s = 0.0
        for k in range(period):
            s += bars[k, col]
        ema = s / period
        for k in range(period, i + 1):
            ema = alpha * bars[k, col] + (1.0 - alpha) * ema
        return ema

    @cuda.jit(device=True, inline=True)
    def rsi_at_device(bars, i, period, col):
        if i < period:
            return math.nan
        gain = 0.0
        loss = 0.0
        for k in range(1, period + 1):
            d = bars[k, col] - bars[k - 1, col]
            if d > 0.0:
                gain += d
            else:
                loss += -d
        avg_gain = gain / period
        avg_loss = loss / period
        for k in range(period + 1, i + 1):
            d = bars[k, col] - bars[k - 1, col]
            g = d if d > 0.0 else 0.0
            l = -d if d < 0.0 else 0.0
            avg_gain = (avg_gain * (period - 1) + g) / period
            avg_loss = (avg_loss * (period - 1) + l) / period
        if avg_loss == 0.0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - 100.0 / (1.0 + rs)

    @cuda.jit(device=True, inline=True)
    def atr_at_device(bars, i, period, col_high, col_low, col_close):
        if i < period:
            return math.nan
        # Seed: average of TR for bars 1..period
        atr = 0.0
        for k in range(1, period + 1):
            a = bars[k, col_high] - bars[k, col_low]
            b = bars[k, col_high] - bars[k - 1, col_close]
            if b < 0.0:
                b = -b
            c = bars[k, col_low] - bars[k - 1, col_close]
            if c < 0.0:
                c = -c
            tr = a
            if b > tr:
                tr = b
            if c > tr:
                tr = c
            atr += tr
        atr /= period
        for k in range(period + 1, i + 1):
            a = bars[k, col_high] - bars[k, col_low]
            b = bars[k, col_high] - bars[k - 1, col_close]
            if b < 0.0:
                b = -b
            c = bars[k, col_low] - bars[k - 1, col_close]
            if c < 0.0:
                c = -c
            tr = a
            if b > tr:
                tr = b
            if c > tr:
                tr = c
            atr = (atr * (period - 1) + tr) / period
        return atr

    @cuda.jit(device=True, inline=True)
    def donchian_at_device(bars, i, period, col_high, col_low):
        # Rolling max/min over [i-period, i-1]. Returns (upper, lower).
        if i < period:
            return math.nan, math.nan
        u = bars[i - period, col_high]
        l = bars[i - period, col_low]
        for k in range(i - period + 1, i):
            if bars[k, col_high] > u:
                u = bars[k, col_high]
            if bars[k, col_low] < l:
                l = bars[k, col_low]
        return u, l

else:  # pragma: no cover - CPU-only branch
    sma_at_device = None
    ema_at_device = None
    rsi_at_device = None
    atr_at_device = None
    donchian_at_device = None


__all__ = [
    "sma_cpu",
    "ema_cpu",
    "rsi_cpu",
    "atr_cpu",
    "donchian_cpu",
    "sma_at_device",
    "ema_at_device",
    "rsi_at_device",
    "atr_at_device",
    "donchian_at_device",
]

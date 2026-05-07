"""Indicator correctness — CPU references checked against known values, and
when CUDA is available, GPU device functions checked against the CPU refs.
"""

from __future__ import annotations

import numpy as np
import pytest

from gpu_mt5_bt.kernels.indicators import (
    atr_cpu,
    donchian_cpu,
    ema_cpu,
    rsi_cpu,
    sma_cpu,
)


# ---------------------------------------------------------------------------
# CPU reference correctness
# ---------------------------------------------------------------------------


def test_sma_basic() -> None:
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float64)
    out = sma_cpu(x, period=3)
    # First two values are warmup.
    assert np.isnan(out[0])
    assert np.isnan(out[1])
    np.testing.assert_allclose(out[2], 2.0)
    np.testing.assert_allclose(out[3], 3.0)
    np.testing.assert_allclose(out[-1], 9.0)


def test_ema_seeds_with_sma() -> None:
    x = np.array([1, 2, 3, 4, 5], dtype=np.float64)
    out = ema_cpu(x, period=3)
    # Seed at index 2 = mean(1,2,3) = 2.0
    assert out[2] == 2.0
    # Index 3: alpha=0.5, ema = 0.5*4 + 0.5*2 = 3
    np.testing.assert_allclose(out[3], 3.0)


def test_rsi_constant_series_is_nan_or_neutral() -> None:
    x = np.full(100, 1.0, dtype=np.float64)
    out = rsi_cpu(x, period=14)
    # No gains and no losses → MT5 reports 100 (avg_loss == 0); our impl matches.
    finite = out[~np.isnan(out)]
    assert finite.size > 0
    assert np.allclose(finite, 100.0)


def test_rsi_known_value() -> None:
    # Reproduce a textbook RSI(14) value.
    closes = np.array(
        [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08,
         45.89, 46.03, 45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64,
         46.21, 46.25, 45.71, 46.45, 45.78, 45.35, 44.03, 44.18, 44.22, 44.57,
         43.42, 42.66, 43.13],
        dtype=np.float64,
    )
    out = rsi_cpu(closes, period=14)
    # Standard reference value at index 14 is ~70.46 for this canonical series.
    assert 69.0 < out[14] < 72.0
    # Should be monotonically defined for the rest of the series.
    assert np.all(~np.isnan(out[14:]))


def test_atr_positive() -> None:
    rng = np.random.default_rng(0)
    n = 200
    high = 1.10 + np.cumsum(rng.normal(0, 0.0005, n))
    low = high - np.abs(rng.normal(0, 0.0003, n))
    close = (high + low) / 2
    out = atr_cpu(high, low, close, period=14)
    assert np.all(np.isfinite(out[15:]))
    assert np.all(out[15:] > 0)


def test_donchian_excludes_current_bar() -> None:
    high = np.array([10, 11, 12, 9, 10, 13, 8, 14], dtype=np.float64)
    low = np.array([1, 2, 3, 0, 1, 4, -1, 5], dtype=np.float64)
    upper, lower = donchian_cpu(high, low, period=3)
    # At i=3 the channel uses bars 0..2 → max(10,11,12)=12, min(1,2,3)=1.
    np.testing.assert_allclose(upper[3], 12.0)
    np.testing.assert_allclose(lower[3], 1.0)


# ---------------------------------------------------------------------------
# GPU vs CPU agreement
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_gpu_sma_matches_cpu() -> None:
    from numba import cuda

    from gpu_mt5_bt.data.schema import COL_CLOSE
    from gpu_mt5_bt.kernels.indicators import sma_at_device  # type: ignore

    rng = np.random.default_rng(123)
    n = 5_000
    closes = 1.10 + np.cumsum(rng.normal(0, 0.0005, n))
    bars = np.zeros((n, 7), dtype=np.float64)
    bars[:, COL_CLOSE] = closes

    period = 25
    expected = sma_cpu(closes, period)

    @cuda.jit
    def kernel(bars_, out_, period_, n_):
        i = cuda.grid(1)
        if i >= n_:
            return
        out_[i] = sma_at_device(bars_, i, period_, COL_CLOSE)

    out = np.full(n, np.nan, dtype=np.float64)
    d_bars = cuda.to_device(bars)
    d_out = cuda.to_device(out)
    threads = 128
    blocks = (n + threads - 1) // threads
    kernel[blocks, threads](d_bars, d_out, period, n)
    cuda.synchronize()
    out = d_out.copy_to_host()

    mask = ~np.isnan(expected)
    np.testing.assert_allclose(out[mask], expected[mask], rtol=1e-9, atol=1e-12)


@pytest.mark.gpu
def test_gpu_rsi_matches_cpu() -> None:
    from numba import cuda

    from gpu_mt5_bt.data.schema import COL_CLOSE
    from gpu_mt5_bt.kernels.indicators import rsi_at_device  # type: ignore

    rng = np.random.default_rng(7)
    n = 1_000
    closes = 1.10 + np.cumsum(rng.normal(0, 0.0005, n))
    bars = np.zeros((n, 7), dtype=np.float64)
    bars[:, COL_CLOSE] = closes

    period = 14
    expected = rsi_cpu(closes, period)

    @cuda.jit
    def kernel(bars_, out_, period_, n_):
        i = cuda.grid(1)
        if i >= n_:
            return
        out_[i] = rsi_at_device(bars_, i, period_, COL_CLOSE)

    out = np.full(n, np.nan, dtype=np.float64)
    d_bars = cuda.to_device(bars)
    d_out = cuda.to_device(out)
    threads = 128
    blocks = (n + threads - 1) // threads
    kernel[blocks, threads](d_bars, d_out, period, n)
    cuda.synchronize()
    out = d_out.copy_to_host()

    mask = ~np.isnan(expected)
    np.testing.assert_allclose(out[mask], expected[mask], rtol=1e-7, atol=1e-9)

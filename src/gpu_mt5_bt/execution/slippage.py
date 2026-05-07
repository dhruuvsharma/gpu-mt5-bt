"""Slippage models — fixed and normal-distribution.

Slippage is added in MT5 *points* (= ``point_size`` units of price). The
fixed model adversely shifts the fill by ``slippage_points`` every trade.
The normal model draws from ``N(0, slippage_points)`` and adversely applies
the magnitude (so positive draws hurt buyers, negative draws hurt sellers).
"""

from __future__ import annotations

import math

import numpy as np

try:
    from numba import cuda
    from numba.cuda.random import xoroshiro128p_normal_float64

    _HAVE_CUDA = True
except Exception:  # pragma: no cover
    cuda = None  # type: ignore[assignment]
    xoroshiro128p_normal_float64 = None  # type: ignore[assignment]
    _HAVE_CUDA = False


def slippage_cpu(
    side: int,
    slippage_points: float,
    point_size: float,
    *,
    model: str = "fixed",
    rng: np.random.Generator | None = None,
) -> float:
    """Return the **adverse** price adjustment for a fill on the given side.

    Always non-negative; callers add it to a buy price or subtract it from
    a sell price.
    """
    if slippage_points <= 0.0:
        return 0.0
    if model == "fixed":
        magnitude = slippage_points * point_size
    elif model == "normal":
        rng = rng or np.random.default_rng()
        z = float(rng.standard_normal())
        magnitude = abs(z * slippage_points * point_size)
    else:
        raise ValueError(f"Unknown slippage model: {model}")
    return magnitude


if _HAVE_CUDA:  # pragma: no cover - GPU-only branch

    @cuda.jit(device=True, inline=True)
    def slippage_device(slippage_points, point_size, model_flag, rng_states, thread_id):
        """Adverse-magnitude slippage. ``model_flag`` is 0 (fixed) or 1 (normal)."""
        if slippage_points <= 0.0:
            return 0.0
        if model_flag < 0.5:
            return slippage_points * point_size
        z = xoroshiro128p_normal_float64(rng_states, thread_id)
        if z < 0.0:
            z = -z
        return z * slippage_points * point_size

else:  # pragma: no cover
    slippage_device = None


__all__ = ["slippage_cpu", "slippage_device"]

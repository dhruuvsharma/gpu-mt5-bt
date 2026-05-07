"""CUDA kernels and CPU reference implementations.

Every indicator/metric/runtime helper lives here as a pair:
    * a pure NumPy CPU reference (used by tests and CPU fallback)
    * a ``@cuda.jit(device=True)`` GPU function (called from strategy kernels)

The two implementations must produce numerically identical results within
``1e-9`` relative tolerance for fixed-seed inputs — that contract is enforced
by ``tests/unit/test_indicators.py``.
"""

from gpu_mt5_bt.kernels import indicators, metrics, runtime  # noqa: F401

__all__ = ["indicators", "metrics", "runtime"]

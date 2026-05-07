"""Strategy plugin contract and global registry.

A :class:`Strategy` exposes:

* ``name`` — string used to look it up from YAML config
* ``param_names`` — ordered list of parameter names; each YAML
  ``optimization`` key must match one of these (extras are rejected)
* ``default_params`` — fallback values for parameters not under sweep
* ``build_kernel()`` — returns a compiled CUDA kernel (or raises if no GPU)
* ``run_cpu(bars, params, exec_cfg, max_trades)`` — pure-NumPy reference
  implementation used by tests and the CPU fallback path

The two implementations must agree numerically on a fixed input.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np


class Strategy(ABC):
    name: str
    param_names: tuple[str, ...]
    default_params: dict[str, float]

    @abstractmethod
    def build_kernel(self) -> Callable:  # pragma: no cover
        """Return a compiled ``@cuda.jit`` kernel (no signature change). """

    @abstractmethod
    def run_cpu(
        self,
        bars: np.ndarray,
        params: np.ndarray,
        exec_cfg: np.ndarray,
        *,
        max_trades: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(out_metrics, out_trades)`` for ``params`` of shape
        ``(n_combos, len(param_names))``. CPU reference implementation."""

    def resolve_params(self, supplied: dict[str, float]) -> np.ndarray:
        """Build a single-row params vector from a dict, filling defaults."""
        row = np.empty(len(self.param_names), dtype=np.float64)
        for i, n in enumerate(self.param_names):
            if n in supplied:
                row[i] = float(supplied[n])
            elif n in self.default_params:
                row[i] = float(self.default_params[n])
            else:
                raise KeyError(f"Missing parameter '{n}' for strategy '{self.name}'")
        return row


REGISTRY: dict[str, Strategy] = {}


def register_strategy(strategy: Strategy) -> Strategy:
    if not strategy.name:
        raise ValueError("Strategy must define a non-empty .name")
    if strategy.name in REGISTRY:
        # Replacing in place is fine in tests and on hot reload.
        REGISTRY[strategy.name] = strategy
    else:
        REGISTRY[strategy.name] = strategy
    return strategy


def get_strategy(name: str) -> Strategy:
    if name not in REGISTRY:
        available = ", ".join(sorted(REGISTRY)) or "(none)"
        raise KeyError(f"Unknown strategy '{name}'. Available: {available}")
    return REGISTRY[name]


def list_strategies() -> list[str]:
    return sorted(REGISTRY)


__all__ = [
    "Strategy",
    "REGISTRY",
    "register_strategy",
    "get_strategy",
    "list_strategies",
]

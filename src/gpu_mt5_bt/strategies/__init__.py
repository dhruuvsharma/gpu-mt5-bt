"""Strategy plugin registry."""

from gpu_mt5_bt.strategies.base import (
    REGISTRY,
    Strategy,
    get_strategy,
    list_strategies,
    register_strategy,
)

# Import side-effect: registers built-in strategies into the global registry.
from gpu_mt5_bt.strategies import ma_cross  # noqa: F401

# Other strategies are imported lazily on first access so partial builds work.
def _autoregister_optional() -> None:
    for mod_name in ("rsi_meanrev", "donchian_breakout"):
        try:
            __import__(f"gpu_mt5_bt.strategies.{mod_name}")
        except Exception:
            pass


_autoregister_optional()

__all__ = [
    "REGISTRY",
    "Strategy",
    "get_strategy",
    "list_strategies",
    "register_strategy",
]

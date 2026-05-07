"""gpu-mt5-bt: distributed GPU-accelerated MetaTrader 5 strategy backtester."""

from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("gpu-mt5-bt")
except PackageNotFoundError:
    __version__ = "0.0.0+local"

__all__ = ["__version__"]

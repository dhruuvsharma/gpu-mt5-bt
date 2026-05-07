"""Optional MetaTrader5 live loader.

Uses the ``MetaTrader5`` Python package (Windows-only) to pull bar history
directly from a running terminal. If the package isn't installed we raise a
clear error so callers can fall back to CSV.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

import polars as pl

from gpu_mt5_bt.data.schema import Bars, coerce_to_canonical

# Map our timeframe strings to MT5's enum constants. We don't import mt5 at
# module level because it's a Windows-only optional dependency.
_TIMEFRAME_NAMES = (
    "M1", "M2", "M3", "M4", "M5", "M6", "M10", "M12", "M15", "M20", "M30",
    "H1", "H2", "H3", "H4", "H6", "H8", "H12",
    "D1", "W1", "MN1",
)


def _import_mt5() -> Any:
    try:
        import MetaTrader5 as mt5  # type: ignore[import-untyped]
    except ImportError as e:
        raise RuntimeError(
            "The 'MetaTrader5' package is not installed. Install with "
            "`pip install gpu-mt5-bt[mt5]` (Windows only)."
        ) from e
    return mt5


def _resolve_timeframe(mt5: Any, tf: str) -> int:
    tf = tf.upper()
    if tf not in _TIMEFRAME_NAMES:
        raise ValueError(
            f"Unsupported timeframe '{tf}'. Valid: {', '.join(_TIMEFRAME_NAMES)}"
        )
    attr = f"TIMEFRAME_{tf}"
    if not hasattr(mt5, attr):
        raise ValueError(f"MetaTrader5 module does not expose {attr}")
    return getattr(mt5, attr)


def load_mt5(
    *,
    symbol: str,
    timeframe: str,
    start: datetime,
    end: datetime,
    default_spread: float = 0.0,
    login: Optional[int] = None,
    password: Optional[str] = None,
    server: Optional[str] = None,
) -> Bars:
    """Pull bars from a running MT5 terminal between ``start`` and ``end``."""
    mt5 = _import_mt5()
    init_kwargs: dict[str, Any] = {}
    if login is not None:
        init_kwargs["login"] = login
    if password is not None:
        init_kwargs["password"] = password
    if server is not None:
        init_kwargs["server"] = server

    initialized = mt5.initialize(**init_kwargs) if init_kwargs else mt5.initialize()
    if not initialized:
        err = mt5.last_error()
        raise RuntimeError(f"MT5 initialize() failed: {err}")

    try:
        tf_const = _resolve_timeframe(mt5, timeframe)
        rates = mt5.copy_rates_range(symbol, tf_const, start, end)
        if rates is None or len(rates) == 0:
            err = mt5.last_error()
            raise RuntimeError(
                f"MT5 returned no rates for {symbol} {timeframe} {start}..{end}: {err}"
            )
    finally:
        mt5.shutdown()

    # rates is a structured numpy array with fields:
    # time, open, high, low, close, tick_volume, spread, real_volume
    df = pl.DataFrame(
        {
            "time": pl.from_numpy(rates["time"]).to_series().cast(pl.Int64) * 1_000_000,
            "open": rates["open"],
            "high": rates["high"],
            "low": rates["low"],
            "close": rates["close"],
            "tick_volume": rates["tick_volume"],
            "spread": rates["spread"],
        }
    ).with_columns(pl.col("time").cast(pl.Datetime("us")))

    df = coerce_to_canonical(df, default_spread=default_spread)
    return Bars(df=df, symbol=symbol, timeframe=timeframe.upper())

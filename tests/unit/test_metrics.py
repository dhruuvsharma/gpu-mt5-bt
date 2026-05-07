"""Metric reference correctness."""

from __future__ import annotations

import math

import numpy as np

from gpu_mt5_bt.kernels.metrics import (
    annualization_for,
    calmar_cpu,
    max_drawdown_cpu,
    profit_factor_cpu,
    sharpe_cpu,
    sortino_cpu,
)


def test_max_drawdown_simple() -> None:
    eq = np.array([100, 110, 120, 90, 95, 130, 70], dtype=np.float64)
    dd_abs, dd_pct = max_drawdown_cpu(eq)
    # Peak before crash to 70 was 130; abs drawdown = 60, pct = 60/130
    assert math.isclose(dd_abs, 60.0)
    assert math.isclose(dd_pct, 60.0 / 130.0, rel_tol=1e-9)


def test_max_drawdown_empty() -> None:
    eq = np.array([], dtype=np.float64)
    assert max_drawdown_cpu(eq) == (0.0, 0.0)


def test_sharpe_zero_for_constant_returns() -> None:
    rets = np.zeros(100)
    assert sharpe_cpu(rets) == 0.0


def test_sharpe_positive_for_drift() -> None:
    rng = np.random.default_rng(0)
    rets = rng.normal(0.001, 0.005, 1000)
    s = sharpe_cpu(rets, periods_per_year=252)
    assert s > 0.5


def test_sortino_only_uses_downside() -> None:
    # All-positive returns → no downside, sortino = 0 by our convention.
    rets = np.array([0.01, 0.02, 0.005, 0.015])
    assert sortino_cpu(rets) == 0.0


def test_profit_factor_basic() -> None:
    pnls = np.array([100, -50, 80, -20, 30], dtype=np.float64)
    pf = profit_factor_cpu(pnls)
    # gross_profit = 210, gross_loss = 70 → 3.0
    assert math.isclose(pf, 3.0)


def test_profit_factor_no_losses() -> None:
    pnls = np.array([1, 2, 3], dtype=np.float64)
    assert profit_factor_cpu(pnls) == float("inf")


def test_calmar_positive_for_growing_eq() -> None:
    # Smooth growth, tiny drawdown → high calmar.
    eq = 10_000 * (1.0001 ** np.arange(24 * 252 * 2))
    eq[100] = eq[99] * 0.999
    c = calmar_cpu(eq)
    assert c > 0


def test_annualization_lookup() -> None:
    assert annualization_for("H1") == 24 * 252
    assert annualization_for("D1") == 252
    # Unknown timeframe → fall back to H1.
    assert annualization_for("BOGUS") == 24 * 252

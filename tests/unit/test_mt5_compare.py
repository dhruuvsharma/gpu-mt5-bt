"""Parser smoke test for mt5_compare.

Builds a minimal MT5-style HTML and checks the parser extracts the summary
fields and trade list. The end-to-end ``compare_with_mt5_report`` smoke
test runs against a fake report with a known final equity.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
import yaml

from gpu_mt5_bt.config import load_config
from gpu_mt5_bt.distributed.coordinator import prepare_run, run_local
from gpu_mt5_bt.validation.mt5_compare import (
    compare_with_mt5_report,
    parse_mt5_report,
)


_FAKE_HTML = """
<html><body>
<table>
  <tr><th>Initial Deposit:</th><td>10000.00</td></tr>
  <tr><th>Total Net Profit:</th><td>1234.56</td></tr>
  <tr><th>Profit Factor:</th><td>2.34</td></tr>
  <tr><th>Maximal Drawdown:</th><td>456.78</td></tr>
  <tr><th>Total Trades:</th><td>42</td></tr>
</table>
<table>
  <tr><th>Time</th><th>Side</th><th>Profit</th></tr>
  <tr><td>2023.01.01 10:00</td><td>buy</td><td>50.0</td></tr>
  <tr><td>2023.01.02 11:00</td><td>sell</td><td>-25.0</td></tr>
</table>
</body></html>
"""


def test_parse_summary_fields(tmp_path: Path) -> None:
    p = tmp_path / "fake.htm"
    p.write_text(_FAKE_HTML)
    rep = parse_mt5_report(p)
    assert rep.summary["starting_balance"] == pytest.approx(10000.0)
    assert rep.summary["net_profit"] == pytest.approx(1234.56)
    assert rep.summary["profit_factor"] == pytest.approx(2.34)
    assert rep.summary["max_drawdown"] == pytest.approx(456.78)
    assert rep.summary["total_trades"] == pytest.approx(42)
    assert len(rep.trades) == 2


def test_compare_passes_within_tolerance(tmp_path: Path, sample_csv: Path) -> None:
    # Build a real run.
    cfg = {
        "strategy": "ma_cross",
        "name": "validate-smoke",
        "data": {"source": "csv", "path": str(sample_csv),
                 "symbol": "SYNTH", "timeframe": "H1"},
        "execution": {"starting_balance": 10000, "spread_mode": 0.0,
                      "commission_per_lot": 0.0, "slippage_points": 0.0},
        "position_sizing": {"mode": "fixed_lot", "lot": 0.1},
        "optimization": {
            "fast_period": {"min": 5, "max": 7, "step": 1},
            "slow_period": {"min": 20, "max": 25, "step": 5},
            "trailing_stop_atr": 0.0,
        },
        "distributed": {"ray_address": "local", "chunk_size": 16},
        "output": {
            "metric_to_optimize": "final_equity",
            "keep_top_n_trades": 3,
            "output_dir": str(tmp_path / "runs"),
            "max_trades_per_combo": 128,
        },
    }
    cfg_path = tmp_path / "v.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    config = load_config(cfg_path)
    state = prepare_run(config)
    run_local(state, device="cpu")

    # Read GPU best.
    df = pl.read_parquet(state.artifacts.results_parquet)
    best_eq = float(df.sort("final_equity", descending=True).row(0, named=True)["final_equity"])

    # Synthesize an MT5 report whose net_profit recreates that final equity.
    fake_html = f"""
    <html><body>
    <table>
      <tr><th>Initial Deposit:</th><td>10000.00</td></tr>
      <tr><th>Total Net Profit:</th><td>{best_eq - 10000.0:.2f}</td></tr>
      <tr><th>Profit Factor:</th><td>1.5</td></tr>
      <tr><th>Maximal Drawdown:</th><td>100.0</td></tr>
      <tr><th>Total Trades:</th><td>10</td></tr>
    </table>
    <table>
      <tr><th>Time</th><th>Profit</th></tr>
      <tr><td>2023.01.01 10:00</td><td>10.0</td></tr>
    </table>
    </body></html>
    """
    fake = tmp_path / "fake.htm"
    fake.write_text(fake_html)
    diff = compare_with_mt5_report(state.artifacts.run_dir, fake, tolerance_pct=0.1)
    assert diff["passed"]

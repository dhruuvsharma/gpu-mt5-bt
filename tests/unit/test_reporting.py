"""Reporting smoke test — renders an HTML report from a finished run."""

from __future__ import annotations

from pathlib import Path

import yaml

from gpu_mt5_bt.config import load_config
from gpu_mt5_bt.distributed.coordinator import prepare_run, run_local
from gpu_mt5_bt.reporting.html import build_report


def _config(tmp_path: Path, csv_path: Path) -> Path:
    cfg = {
        "strategy": "ma_cross",
        "name": "report-smoke",
        "data": {
            "source": "csv", "path": str(csv_path),
            "symbol": "SYNTH", "timeframe": "H1",
        },
        "execution": {"starting_balance": 10000, "spread_mode": 0.0,
                      "commission_per_lot": 0.0, "slippage_points": 0.0},
        "position_sizing": {"mode": "fixed_lot", "lot": 0.1},
        "optimization": {
            "fast_period": {"min": 5, "max": 9, "step": 1},
            "slow_period": {"min": 20, "max": 35, "step": 5},
            "trailing_stop_atr": 0.0,
        },
        "distributed": {"ray_address": "local", "chunk_size": 16},
        "output": {
            "metric_to_optimize": "final_equity",
            "keep_top_n_trades": 5,
            "output_dir": str(tmp_path / "runs"),
            "max_trades_per_combo": 256,
        },
    }
    p = tmp_path / "report-smoke.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_report_renders_html(tmp_path: Path, sample_csv: Path) -> None:
    cfg_path = _config(tmp_path, sample_csv)
    config = load_config(cfg_path)
    state = prepare_run(config)
    run_local(state, device="cpu")
    out = build_report(state.artifacts.run_dir)
    assert out.exists()
    html = out.read_text(encoding="utf-8")
    # Spec acceptance criteria: sections must exist.
    assert "Best run summary" in html
    assert "Equity & drawdown" in html
    assert "Top " in html
    # Contains at least one Plotly figure div.
    assert 'plotly' in html.lower()

"""Parse an MT5 strategy-tester HTML report and compare against a GPU run.

MT5 saves reports as ``.htm`` files. The structure varies slightly across
builds, but the strategy-tester report always contains:

* A summary table near the top with rows like ``Total Net Profit``,
  ``Profit Factor``, ``Maximal Drawdown``, ``Total Trades``.
* A Deals/Trades table further down, with one row per executed trade.

We extract the summary values plus the trade list and compare them against a
``results.parquet`` row from a finished GPU run. The acceptance criterion is
that final equity agrees within 0.1% on identical inputs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl


@dataclass
class MT5Report:
    summary: dict[str, float]
    trades: list[dict[str, Any]]


_NUMBER_RE = re.compile(r"-?\d[\d ,]*\.?\d*")
_LABELS = {
    "Total Net Profit": "net_profit",
    "Net Profit": "net_profit",
    "Profit Factor": "profit_factor",
    "Recovery Factor": "recovery_factor",
    "Sharpe Ratio": "sharpe",
    "Total Trades": "total_trades",
    "Profit Trades": "winning_trades",
    "Loss Trades": "losing_trades",
    "Maximal Drawdown": "max_drawdown",
    "Maximum Drawdown": "max_drawdown",
    "Equity Drawdown Maximal": "max_drawdown",
    "Initial Deposit": "starting_balance",
    "Total Net Profit:": "net_profit",
}


def _coerce_number(s: str) -> float:
    """Strip currency, percent and thousands separators, return float or NaN."""
    s = s.strip().replace("\xa0", " ")
    # Remove parenthetical context like "100.00 (1.23%)" — keep first number.
    m = _NUMBER_RE.search(s.replace(" ", ""))
    if not m:
        return float("nan")
    return float(m.group(0).replace(",", ""))


def parse_mt5_report(path: str | Path) -> MT5Report:
    """Parse an MT5 strategy-tester HTML/HTM file.

    Uses BeautifulSoup. The parser is intentionally tolerant — MT5 builds
    differ in whitespace, language, and table layout.
    """
    try:
        from bs4 import BeautifulSoup
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "Parsing MT5 reports requires beautifulsoup4. Install with "
            "`pip install gpu-mt5-bt[dev]`."
        ) from e

    p = Path(path)
    raw = p.read_bytes()
    soup = BeautifulSoup(raw, "lxml")

    summary: dict[str, float] = {}
    for cell in soup.find_all(["td", "th"]):
        text = cell.get_text(" ", strip=True)
        for label, key in _LABELS.items():
            if text.startswith(label):
                # Look for the value in the next sibling cell.
                sib = cell.find_next_sibling(["td", "th"])
                if sib is not None:
                    summary[key] = _coerce_number(sib.get_text(" ", strip=True))
                else:
                    # Maybe the label cell contains "Label: value".
                    after = text[len(label):].lstrip(":\t ")
                    if after:
                        summary[key] = _coerce_number(after)
                break

    # Trades table — heuristic: look for the largest table whose header has
    # both "Time" and "Profit" (or localized equivalents that include those).
    candidate_tables = soup.find_all("table")
    trades: list[dict[str, Any]] = []
    for table in candidate_tables:
        header_row = table.find("tr")
        if header_row is None:
            continue
        header_cells = [c.get_text(" ", strip=True).lower() for c in header_row.find_all(["td", "th"])]
        if not any("time" in h for h in header_cells):
            continue
        if not any("profit" in h or "p/l" in h for h in header_cells):
            continue
        for row in table.find_all("tr")[1:]:
            cells = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
            if len(cells) < len(header_cells):
                continue
            row_dict = {h: v for h, v in zip(header_cells, cells)}
            trades.append(row_dict)
        break

    return MT5Report(summary=summary, trades=trades)


def compare_with_mt5_report(
    run_dir: str | Path,
    mt5_report_path: str | Path,
    *,
    tolerance_pct: float = 0.1,
) -> dict[str, Any]:
    """Compare best GPU run vs an MT5 .htm report and return a diff dict.

    Returns a dict with keys ``mt5``, ``gpu``, ``deltas`` and ``passed``.
    ``passed`` is True iff the final-equity delta is within ``tolerance_pct``%.
    """
    run_dir = Path(run_dir)
    parquet = run_dir / "results.parquet"
    if not parquet.exists():
        raise FileNotFoundError(f"results.parquet missing in {run_dir}")
    results = pl.read_parquet(parquet)
    if results.is_empty():
        raise ValueError("GPU results are empty; nothing to compare")
    metric = "final_equity"
    ranked = results.sort(metric, descending=True)
    best = ranked.row(0, named=True)

    report = parse_mt5_report(mt5_report_path)
    starting = report.summary.get("starting_balance", 10_000.0)
    mt5_final = starting + report.summary.get("net_profit", 0.0)
    gpu_final = float(best["final_equity"])
    if mt5_final == 0:
        rel_pct = float("inf")
    else:
        rel_pct = abs(gpu_final - mt5_final) / abs(mt5_final) * 100.0

    out = {
        "mt5": {
            "final_equity": mt5_final,
            "profit_factor": report.summary.get("profit_factor"),
            "max_drawdown": report.summary.get("max_drawdown"),
            "total_trades": report.summary.get("total_trades"),
            "trades_seen": len(report.trades),
        },
        "gpu": {
            "final_equity": gpu_final,
            "profit_factor": float(best.get("profit_factor", 0.0)),
            "max_drawdown": float(best.get("max_drawdown", 0.0)),
            "total_trades": int(best.get("total_trades", 0)),
        },
        "deltas": {
            "final_equity_pct": rel_pct,
        },
        "passed": rel_pct <= tolerance_pct,
        "tolerance_pct": tolerance_pct,
    }
    return out


__all__ = ["MT5Report", "parse_mt5_report", "compare_with_mt5_report"]

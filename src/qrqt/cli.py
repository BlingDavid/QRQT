"""Command-line entrypoints for reproducible QRQT runs."""

from __future__ import annotations

import argparse
import logging

from qrqt.config import load_experiment_config, load_universe_config
from qrqt.data import fetch_or_load_dataset
from qrqt.research import run_full_research_pipeline


def _parse_args(description: str, include_reports: bool = False) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--universe", default="configs/universe.yaml")
    parser.add_argument("--config", default="configs/experiment_default.yaml")
    if include_reports:
        parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--force-refresh", action="store_true")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    return parser.parse_args()


def fetch_data_cli() -> None:
    args = _parse_args("Fetch and cache AI optics market datasets.")
    ds = fetch_or_load_dataset(
        load_universe_config(args.universe),
        load_experiment_config(args.config),
        force_refresh=args.force_refresh,
    )
    print(ds.universe.summary_table(ds.adj_close, ds.dollar_volume, ds.pit_mask).to_string(index=False))


def run_full_pipeline_cli() -> None:
    args = _parse_args(
        "Run end-to-end AI Optics research, backtest ablations, attribution, and charts.",
        include_reports=True,
    )
    res = run_full_research_pipeline(
        universe_cfg=load_universe_config(args.universe),
        exp_cfg=load_experiment_config(args.config),
        reports_dir=args.reports_dir,
        force_refresh=args.force_refresh,
    )
    print("\n=== STRATEGY COMPARISON ===\n" + res["comparison_df"].to_string(index=False))
    print("\n=== PNL ATTRIBUTION WATERFALL (ANNUALIZED %) ===")
    for k, v in res["attribution"]["waterfall"].items():
        print(f"  {k:28s}: {v:+.2f}%")
    print("\n=== REGIME & CATALYST SPLITS ===\n" + res["regime_df"].to_string(index=False))


run_research_cli = run_full_pipeline_cli
run_backtest_cli = run_full_pipeline_cli

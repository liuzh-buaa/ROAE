#!/usr/bin/env python
"""Run training sweep across methods and seeds, then aggregate results.

Usage:
    python scripts/sweep_gridworld.py
    python scripts/sweep_gridworld.py --methods risk_neutral ec_roaa --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import shutil
import sys
from typing import Any, Dict, List

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ec_roaa.config_utils import (  # noqa: E402
    METHODS,
    load_config,
    parse_device,
    save_metrics_csv,
)
from scripts.train_gridworld import main as train_main, _build_run_dir  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Sweep methods x seeds")
    parser.add_argument("--config", default="configs/risk_alias_corridor.yaml")
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--outdir", default=None,
                        help="Output dir (default: from config output.results_dir)")
    parser.add_argument("--device", default="cpu",
                        help="Device: cpu, cuda:0, cuda:1, etc.")
    parser.add_argument("--no-aggregate", action="store_true",
                        help="Skip collecting all_metrics and summary aggregation")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = parse_device(args.device)
    outdir = args.outdir or cfg.get("output", {}).get("results_dir", "results")
    collect = not args.no_aggregate
    all_metrics: List[Dict[str, Any]] = []

    for method in args.methods:
        if method not in METHODS:
            logger.warning("Skipping unknown method: %s", method)
            continue
        for seed in args.seeds:
            run_dir = _build_run_dir(method, seed, cfg, outdir)
            os.makedirs(run_dir, exist_ok=True)

            # Save config
            config_path = os.path.join(run_dir, "config.yaml")
            shutil.copyfile(args.config, config_path)
            logger.info("Saved config to %s", config_path)

            metrics = train_main(method, seed, cfg, run_dir, device)

            # Save per-run CSV
            save_metrics_csv(metrics, os.path.join(run_dir, "metrics.csv"))

            if collect:
                all_metrics.extend(metrics)

    # Aggregate into summary.csv
    if collect and all_metrics:
        summary_path = os.path.join(outdir, "summary.csv")
        os.makedirs(outdir, exist_ok=True)
        keys = list(all_metrics[0].keys())
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(all_metrics)
        logger.info("Saved aggregate summary to %s (%d records)", summary_path, len(all_metrics))

        # Print final summary table
        df = pd.read_csv(summary_path)
        last = df.loc[df.groupby(["method", "seed"])["update"].idxmax()]
        summary = last.groupby("method").agg({
            "mean_return": ["mean", "std"],
            "cvar_0.1_return": ["mean", "std"],
            "catastrophe_rate": ["mean", "std"],
            "unsafe_mask_rate": ["mean", "std"],
            "risk_equivalent_recall": ["mean", "std"],
            "soft_action_space_ratio": ["mean", "std"],
        })
        print("\n=== Final Metrics (mean +/- std across seeds) ===")
        print(summary.to_string())
    elif collect:
        logger.warning("No metrics collected")


if __name__ == "__main__":
    main()
